import os
import sys
import shutil
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .dataset import BinaryDataset
from .model import JTransBERT
from .utils import setup_logger, AssemblyNormalizer, set_seed
from .preprocess import run_full_preprocessing

logger = setup_logger("Train")

torch.autograd.set_detect_anomaly(True)

def calculate_accuracy(logits, labels):
    if logits is None or labels is None: return 0.0
    predictions = torch.argmax(logits, dim=-1)
    mask = labels != -100
    if mask.sum() == 0: return 0.0
    return (predictions[mask] == labels[mask]).float().mean().item()

def check_nan(tensor, name=""):
    """Helper function: Checks Tensor for NaN/Inf.
    Returns: 0 (OK), 1 (NaN), 2 (Inf)"""
    if torch.isnan(tensor).any(): return 1
    if torch.isinf(tensor).any(): return 2
    return 0

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)

def run_training():
    # 1. Pipeline & Tokenizer
    set_seed(Config.SEED)
    run_full_preprocessing()
    
    tokenizer_path = Config.TOKENIZER_PATH 
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "./results/MLM_JTRANS_FINAL_FULL_TEST_DEBUG/tokenizer"
        
    logger.info(f"Loading Tokenizer: {tokenizer_path}")
    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path)
    normalizer = AssemblyNormalizer()
    tokenizer.add_special_tokens({"additional_special_tokens": normalizer.ALL_SPECIAL_TOKENS})
    Config.VOCAB_SIZE = len(tokenizer)

    # 2. Dataset
    logger.info("Loading Datasets...")
    train_ds = BinaryDataset(tokenizer, Config, deterministic=False, mode="train")
    val_ds = BinaryDataset(tokenizer, Config, deterministic=True, mode="val")

    if Config.DEBUG_DATA_RATIO < 1.0:
        logger.info(f"DEBUG: Using {Config.DEBUG_DATA_RATIO*100}% of data")
        train_ds = Subset(train_ds, range(int(len(train_ds) * Config.DEBUG_DATA_RATIO)))
        val_ds = Subset(val_ds, range(int(len(val_ds) * Config.DEBUG_DATA_RATIO)))

    g = torch.Generator()
    g.manual_seed(Config.SEED)

    num_workers = getattr(Config, "NUM_WORKERS", 4)
    train_loader = DataLoader(
        train_ds, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=num_workers, 
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=getattr(Config, "NUM_WORKERS", 4), 
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
        scaler_device = "cuda"
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        scaler_device = "cuda" 
    else:
        device = torch.device("cpu")
        scaler_device = "cpu"

    model = JTransBERT(Config, tokenizer=tokenizer).to(device)
    
    # H100 OPTIMIZATION: 
    import platform
    if int(torch.__version__.split(".")[0]) >= 2 and platform.system() != "Darwin": # Not on Mac
        logger.info("Enabling torch.compile() for H100 Speedup...")
        model = torch.compile(model)
    
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE, eps=1e-6)
    
    total_steps = len(train_loader) * Config.EPOCHS // Config.ACCUMULATION_STEPS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1*total_steps), num_training_steps=total_steps)
    

    
    if Config.USE_AMP and device.type == "cuda":
         scaler = torch.amp.GradScaler('cuda', enabled=True)
    else:
         scaler = None
         if Config.USE_AMP:
             logger.warning(f"AMP enabled in Config but device is {device}. Disabling GradScaler (Safe Mode).")

    log_dir = os.path.join(Config.OUTPUT_DIR, "runs")
    if os.path.exists(log_dir): shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir=log_dir)
    
    optimizer.zero_grad()
    global_step = 0
    
    logger.info(f"Start Training on {device} (AMP={Config.USE_AMP})")

    for epoch in range(Config.EPOCHS):
        logger.info(f"--- Epoch {epoch + 1}/{Config.EPOCHS} ---")
        model.train()
        train_bar = tqdm(train_loader, desc=f"Train Ep {epoch+1}")
        
        total_epoch_loss = 0.0
        total_epoch_mlm = 0.0
        total_epoch_jtp = 0.0

        for step, batch in enumerate(train_bar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_mlm = batch["labels_mlm"].to(device)
            labels_jtp = batch["labels_jtp"].to(device) if Config.USE_JTRANS else None

            if (input_ids >= Config.VOCAB_SIZE).any():
                logger.error(f"FATAL: Input IDs out of bounds! Max Input: {input_ids.max().item()}, Vocab: {Config.VOCAB_SIZE}")
                input_ids = torch.clamp(input_ids, max=Config.VOCAB_SIZE - 1)

            with torch.amp.autocast('cuda', enabled=Config.USE_AMP):
                outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)
                loss = outputs["loss"] / Config.ACCUMULATION_STEPS
                
                loss_val = outputs["loss"].item()
                mlm_val = outputs["mlm_loss"].item() if outputs["mlm_loss"] is not None else 0.0
                jtp_val = outputs["jtp_loss"].item() if outputs["jtp_loss"] is not None else 0.0

            loss_status = check_nan(outputs["loss"])
            if loss_status != 0:
                logger.error(f"FATAL: {'NaN' if loss_status==1 else 'Inf'} in Loss detected at Step {step}!")
                logger.error(f"Values -> Total: {loss_val}, MLM: {mlm_val}, JTP: {jtp_val}")
                loss = torch.tensor(0.0, device=device, requires_grad=True)

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % Config.ACCUMULATION_STEPS == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                
                grad_nan_found = False
                total_epoch_loss += loss_val
                total_epoch_mlm += mlm_val
                total_epoch_jtp += jtp_val

                grad_nan_found = False
                grad_issue_type = "None"
                
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        status = check_nan(param.grad)
                        if status != 0:
                            grad_issue_type = "NaN" if status == 1 else "Inf"
                            logger.warning(f"Gradient Instability: {grad_issue_type} detected at Layer: {name}")
                            grad_nan_found = True
                            break
                
                if grad_nan_found:
                    if scaler is None:
                         logger.error(f"{grad_issue_type} in Gradient detected (No Scaler). Zeroing and Skipping step.")
                         optimizer.zero_grad()
                         continue
                    else:
                         logger.warning(f"{grad_issue_type} in Gradient. Letting GradScaler handle skip and scale reduction.")

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
            
                # --- FULL LOGGING (Stepwise) ---
                if global_step % 10 == 0:
                    writer.add_scalar("Train_Step/Total_Loss", loss_val, global_step)
                    writer.add_scalar("Train_Step/MLM_Loss", mlm_val, global_step)
                    if Config.USE_JTRANS:
                        writer.add_scalar("Train_Step/JTP_Loss", jtp_val, global_step)
                    writer.add_scalar("Train_Step/LR", scheduler.get_last_lr()[0], global_step)

            if Config.USE_JTRANS:
                train_bar.set_postfix({"Loss": f"{loss_val:.4f}", "MLM": f"{mlm_val:.4f}", "JTP": f"{jtp_val:.4f}"})
            else:
                train_bar.set_postfix({"Loss": f"{loss_val:.4f}", "MLM": f"{mlm_val:.4f}"})

        # --- EPOCH LOGGING (Train Averaged) ---
        avg_train_loss = total_epoch_loss / len(train_loader)
        avg_train_mlm = total_epoch_mlm / len(train_loader)

        writer.add_scalar("Train_Epoch/Total_Loss", avg_train_loss, epoch)
        writer.add_scalar("Train_Epoch/MLM_Loss", avg_train_mlm, epoch)
        
        if Config.USE_JTRANS:
            avg_train_jtp = total_epoch_jtp / len(train_loader)
            writer.add_scalar("Train_Epoch/JTP_Loss", avg_train_jtp, epoch)
        else:
            avg_train_jtp = 0.0
        
        print(f"Epoch {epoch+1}/{Config.EPOCHS} | Loss: {avg_train_loss:.4f} | MLM: {avg_train_mlm:.4f} | JTP: {avg_train_jtp:.4f}")

        # --- VALIDATION LOOP ---
        model.eval()
        val_losses = {"total": 0.0, "mlm": 0.0, "jtp": 0.0}
        val_accs = {"mlm": 0.0, "jtp": 0.0}
        jtp_batches = 0
        
        logger.info("Validating...")
        with torch.no_grad():
             for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_mlm = batch["labels_mlm"].to(device)
                labels_jtp = batch["labels_jtp"].to(device) if Config.USE_JTRANS else None

                with torch.amp.autocast('cuda', enabled=Config.USE_AMP):
                    outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)
                
                # Accumulate Losses
                val_losses["total"] += outputs["loss"].item()
                val_losses["mlm"] += outputs["mlm_loss"].item() if outputs["mlm_loss"] else 0.0
                if outputs["jtp_loss"]: val_losses["jtp"] += outputs["jtp_loss"].item()

                # Accumulate Accuracies
                val_accs["mlm"] += calculate_accuracy(outputs["mlm_logits"], labels_mlm)
                
                if Config.USE_JTRANS and labels_jtp is not None:
                     if (labels_jtp != -100).any():
                        val_accs["jtp"] += calculate_accuracy(outputs["jtp_logits"], labels_jtp)
                        jtp_batches += 1

        # Averages
        num_batches = len(val_loader)
        if num_batches == 0:
            avg_loss, avg_mlm, avg_jtp = 0.0, 0.0, 0.0
            acc_mlm, acc_jtp = 0.0, 0.0
        else:
            avg_loss = val_losses["total"] / num_batches
        avg_mlm = val_losses["mlm"] / num_batches
        avg_jtp = val_losses["jtp"] / num_batches
        
        acc_mlm = val_accs["mlm"] / num_batches
        acc_jtp = val_accs["jtp"] / max(jtp_batches, 1)

        logger.info(f"Ep {epoch+1}: Val Loss={avg_loss:.4f} | MLM={avg_mlm:.4f} | JTP={avg_jtp:.4f}")
        logger.info(f"         Acc MLM={acc_mlm:.2%} | Acc JTP={acc_jtp:.2%}")

        # --- FULL LOGGING (Epoch) ---
        writer.add_scalar("Val_Epoch/Total_Loss", avg_loss, epoch)
        writer.add_scalar("Val_Epoch/MLM_Loss", avg_mlm, epoch)
        writer.add_scalar("Val_Epoch/JTP_Loss", avg_jtp, epoch)
        writer.add_scalar("Val_Epoch/MLM_Accuracy", acc_mlm, epoch)
        writer.add_scalar("Val_Epoch/JTP_Accuracy", acc_jtp, epoch)

        # Save
        save_path = f"{Config.MODEL_PATH}_ep{epoch+1}"
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
    
    logger.info("Training Finished.")

if __name__ == "__main__":
    run_training()