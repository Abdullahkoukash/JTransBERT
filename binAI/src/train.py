import os
import shutil
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast  # AMP Imports
from tqdm import tqdm
from transformers import BertTokenizerFast
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .dataset import BinaryDataset
from .model import JTransBERT
from .utils import setup_logger
from .preprocess import run_full_preprocessing

logger = setup_logger("Train")


def calculate_accuracy(logits, labels):
    if logits is None or labels is None:
        return 0.0
    predictions = torch.argmax(logits, dim=-1)
    mask = labels != -100
    correct = (predictions == labels) & mask
    num_total = mask.sum().item()
    if num_total == 0:
        return 0.0
    return correct.sum().item() / num_total


def run_training():
    # 1. Preprocessing (wird nur ausgeführt, wenn nötig)
    run_full_preprocessing()

    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)

    # 2. Datasets
    logger.info("Loading Datasets...")
    train_ds = BinaryDataset(tokenizer, Config, deterministic=False, mode="train")
    val_ds = BinaryDataset(tokenizer, Config, deterministic=True, mode="val")

    # 3. DataLoaders (Optimized)
    train_loader = DataLoader(
        train_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,  # Wichtig für GPU Speed
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device} with AMP={Config.USE_AMP}")

    model = JTransBERT(Config).to(device)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    # --- AMP SCALER ---
    scaler = GradScaler(enabled=Config.USE_AMP)

    # Logging
    log_dir = os.path.join(Config.OUTPUT_DIR, "runs")
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0

    optimizer.zero_grad()

    for epoch in range(Config.EPOCHS):
        logger.info(f"--- Epoch {epoch + 1}/{Config.EPOCHS} ---")
        model.train()

        total_train_loss = 0
        train_bar = tqdm(train_loader, desc=f"Train Ep {epoch + 1}")

        for step, batch in enumerate(train_bar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_mlm = batch["labels_mlm"].to(device)
            labels_jtp = batch["labels_jtp"].to(device) if Config.USE_JTRANS else None

            # --- MIXED PRECISION FORWARD ---
            with autocast(enabled=Config.USE_AMP):
                outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)
                loss = outputs["loss"]
                # Scale Loss for Accumulation
                loss = loss / Config.ACCUMULATION_STEPS

            # --- BACKWARD WITH SCALER ---
            scaler.scale(loss).backward()

            if (step + 1) % Config.ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                global_step += 1

            current_loss = loss.item() * Config.ACCUMULATION_STEPS
            total_train_loss += current_loss
            train_bar.set_postfix(loss=f"{current_loss:.4f}")

            if global_step % 50 == 0:
                writer.add_scalar("Train/Loss", current_loss, global_step)

        # --- VALIDATION ---
        avg_train_loss = total_train_loss / len(train_loader)
        logger.info(f"Train Loss: {avg_train_loss:.4f}")

        model.eval()
        total_mlm_acc = 0
        total_jtp_acc = 0
        jtp_count = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_mlm = batch["labels_mlm"].to(device)
                labels_jtp = (
                    batch["labels_jtp"].to(device) if Config.USE_JTRANS else None
                )

                with autocast(enabled=Config.USE_AMP):
                    outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)

                total_mlm_acc += calculate_accuracy(outputs["mlm_logits"], labels_mlm)

                if Config.USE_JTRANS and labels_jtp is not None:
                    if (labels_jtp != -100).any():
                        total_jtp_acc += calculate_accuracy(
                            outputs["jtp_logits"], labels_jtp
                        )
                        jtp_count += 1

        avg_mlm = total_mlm_acc / len(val_loader)
        avg_jtp = total_jtp_acc / max(jtp_count, 1)

        logger.info(f"Val MLM Acc: {avg_mlm:.2%} | JTP Acc: {avg_jtp:.2%}")
        writer.add_scalar("Val/MLM_Acc", avg_mlm, epoch)
        writer.add_scalar("Val/JTP_Acc", avg_jtp, epoch)

        # Save Model
        save_path = f"{Config.MODEL_PATH}_ep{epoch + 1}"
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)

    writer.close()
    logger.info("Training Done.")
