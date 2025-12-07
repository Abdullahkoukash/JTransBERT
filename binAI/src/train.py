# src/train.py
import os
import glob
import shutil
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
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
    run_full_preprocessing()

    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)

    logger.info("Initialisiere Datasets (Fast-Loading Mode)...")

    train_ds = BinaryDataset(tokenizer, Config, deterministic=False, mode="train")
    val_ds = BinaryDataset(tokenizer, Config, deterministic=True, mode="val")

    logger.info(f"Samples: {len(train_ds)} Train, {len(val_ds)} Val")

    num_workers = min(8, os.cpu_count())

    train_loader = DataLoader(
        train_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info(f"Training on device: {device}")

    model = JTransBERT(Config).to(device)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    # Logging
    log_dir = os.path.join(Config.OUTPUT_DIR, "runs")
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0

    try:
        for epoch in range(Config.EPOCHS):
            logger.info(f"--- Start Epoche {epoch + 1}/{Config.EPOCHS} ---")

            # === TRAINING ===
            model.train()
            total_train_loss = 0
            total_train_mlm = 0
            total_train_jtp = 0

            train_bar = tqdm(train_loader, desc=f"Training Ep {epoch + 1}")

            for batch in train_bar:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_mlm = batch["labels_mlm"].to(device)
                labels_jtp = (
                    batch["labels_jtp"].to(device) if Config.USE_JTRANS else None
                )

                optimizer.zero_grad()
                outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)

                loss = outputs["loss"]
                loss.backward()
                optimizer.step()

                current_loss = loss.item()
                total_train_loss += current_loss

                mlm_part = outputs.get("mlm_loss", 0.0)
                if isinstance(mlm_part, torch.Tensor):
                    mlm_part = mlm_part.item()
                total_train_mlm += mlm_part

                jtp_part = outputs.get("jtp_loss", 0.0)
                if isinstance(jtp_part, torch.Tensor):
                    jtp_part = jtp_part.item()
                total_train_jtp += jtp_part

                if global_step % 50 == 0:
                    writer.add_scalar(
                        "Train_Step/Total_Loss", current_loss, global_step
                    )
                    writer.add_scalar("Train_Step/MLM_Loss", mlm_part, global_step)
                    if Config.USE_JTRANS:
                        writer.add_scalar("Train_Step/JTP_Loss", jtp_part, global_step)

                global_step += 1
                train_bar.set_postfix(loss=f"{current_loss:.4f}")

            # --- EPOCH LOGGING (TRAIN) ---
            avg_train_loss = total_train_loss / len(train_loader)
            avg_train_mlm = total_train_mlm / len(train_loader)
            avg_train_jtp = total_train_jtp / len(train_loader)

            logger.info(
                f"Train Ep {epoch + 1}: Total={avg_train_loss:.4f} | MLM={avg_train_mlm:.4f} | JTP={avg_train_jtp:.4f}"
            )

            writer.add_scalar("Train_Epoch/Total_Loss", avg_train_loss, epoch)
            writer.add_scalar("Train_Epoch/MLM_Loss", avg_train_mlm, epoch)

            # === VALIDATION ===
            model.eval()
            total_val_loss = 0
            total_mlm_acc = 0
            total_jtp_acc = 0
            steps_with_jtp = 0

            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validierung"):
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels_mlm = batch["labels_mlm"].to(device)
                    labels_jtp = (
                        batch["labels_jtp"].to(device) if Config.USE_JTRANS else None
                    )

                    outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)
                    total_val_loss += outputs["loss"].item()

                    total_mlm_acc += calculate_accuracy(
                        outputs["mlm_logits"], labels_mlm
                    )

                    if Config.USE_JTRANS and labels_jtp is not None:
                        if (labels_jtp != -100).any():
                            acc_jtp = calculate_accuracy(
                                outputs["jtp_logits"], labels_jtp
                            )
                            total_jtp_acc += acc_jtp
                            steps_with_jtp += 1

            avg_val_loss = total_val_loss / len(val_loader)
            avg_mlm_acc = total_mlm_acc / len(val_loader)
            avg_jtp_acc = total_jtp_acc / max(steps_with_jtp, 1)

            logger.info(
                f"Val Ep {epoch + 1}: Loss={avg_val_loss:.4f} | MLM Acc={avg_mlm_acc:.2%} | JTP Acc={avg_jtp_acc:.2%}"
            )

            writer.add_scalar("Val_Epoch/Total_Loss", avg_val_loss, epoch)
            writer.add_scalar("Val_Epoch/MLM_Accuracy", avg_mlm_acc, epoch)
            if Config.USE_JTRANS:
                writer.add_scalar("Val_Epoch/JTP_Accuracy", avg_jtp_acc, epoch)

            # Checkpoint Saving
            save_path = f"{Config.MODEL_PATH}_ep{epoch + 1}"
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

    finally:
        writer.close()
        os.makedirs(Config.MODEL_PATH, exist_ok=True)
        model.save_pretrained(Config.MODEL_PATH)
        tokenizer.save_pretrained(Config.MODEL_PATH)
        logger.info("Training beendet.")
