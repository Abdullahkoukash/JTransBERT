import os
import glob
import shutil
import torch
import multiprocessing
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from tokenizers import BertWordPieceTokenizer
from transformers import BertTokenizerFast
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .dataset import BinaryDataset
from .model import JTransBERT
from .utils import setup_logger, AssemblyNormalizer

logger = setup_logger("Train")


def train_tokenizer():
    if os.path.exists(Config.TOKENIZER_PATH):
        logger.warning(f"Lösche alten Tokenizer in {Config.TOKENIZER_PATH}...")
        shutil.rmtree(Config.TOKENIZER_PATH)

    logger.info("Erstelle Trainings-Korpus...")
    files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")[:]

    num_classes = getattr(Config, "NUM_JTP_CLASSES", Config.MAX_LEN)
    normalizer = AssemblyNormalizer(num_jump_classes=num_classes)

    corpus_file = "tokenizer_corpus.tmp"
    with open(corpus_file, "w") as f:
        for file_path in files:
            try:
                with open(file_path, "r") as infile:
                    for line in infile:
                        parts = line.strip().split("\t")
                        if len(parts) >= 3:
                            raw = parts[1] + " " + parts[2]
                            clean = normalizer.normalize_for_tokenizer_training(raw)
                            f.write(clean + "\n")
            except:
                continue

    logger.info("Trainiere WordPiece Tokenizer (Rust Basis)...")

    tokenizer = BertWordPieceTokenizer(clean_text=True, lowercase=True)

    tokenizer.train(
        files=[corpus_file],
        vocab_size=Config.VOCAB_SIZE,
        min_frequency=2,
        special_tokens=normalizer.ALL_SPECIAL_TOKENS,
    )

    logger.info(
        "Konvertiere zu Transformers Tokenizer und registriere Special Tokens..."
    )

    os.makedirs(Config.TOKENIZER_PATH, exist_ok=True)
    tokenizer.save_model(Config.TOKENIZER_PATH)

    fast_tokenizer = BertTokenizerFast(
        vocab_file=os.path.join(Config.TOKENIZER_PATH, "vocab.txt"),
        do_lower_case=True,
        unk_token="[UNK]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        mask_token="[MASK]",
        clean_text=True,
        tokenize_chinese_chars=False,
        strip_accents=None,
    )

    fast_tokenizer.add_special_tokens(
        {"additional_special_tokens": normalizer.ALL_SPECIAL_TOKENS}
    )

    fast_tokenizer.save_pretrained(Config.TOKENIZER_PATH)

    if os.path.exists(corpus_file):
        os.remove(corpus_file)

    logger.info(f"Tokenizer mit Special Tokens gespeichert in {Config.TOKENIZER_PATH}")


def calculate_accuracy(logits, labels):
    if logits is None or labels is None:
        return 0.0

    predictions = torch.argmax(logits, dim=-1)
    mask = labels != -100

    correct = (predictions == labels) & mask
    num_correct = correct.sum().item()
    num_total = mask.sum().item()

    if num_total == 0:
        return 0.0
    return num_correct / num_total


def run_training():
    # 1. Tokenizer
    train_tokenizer()
    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)

    # 2. Datasets & Loader
    train_files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")[:1]
    val_files = glob.glob(f"{Config.VAL_DIR}/*.txt")[:1]

    logger.info(f"Files: {len(train_files)} Train, {len(val_files)} Val")

    # Train = Zufall, Val = Deterministisch
    train_ds = BinaryDataset(train_files, tokenizer, Config, deterministic=False)
    val_ds = BinaryDataset(val_files, tokenizer, Config, deterministic=True)

    num_workers = min(4, os.cpu_count())

    train_loader = DataLoader(
        train_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2,
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"training on device: {device}")

    model = JTransBERT(Config).to(device)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    # 4. Logging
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
                mlm_part = outputs.get("mlm_loss", 0.0)
                if isinstance(mlm_part, torch.Tensor):
                    mlm_part = mlm_part.item()

                jtp_part = outputs.get("jtp_loss", 0.0)
                if isinstance(jtp_part, torch.Tensor):
                    jtp_part = jtp_part.item()

                # Akkum
                total_train_loss += current_loss
                total_train_mlm += mlm_part
                total_train_jtp += jtp_part

                # Step Logging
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
                f"Train Ep {epoch + 1} | Total: {avg_train_loss:.4f} | MLM: {avg_train_mlm:.4f} | JTP: {avg_train_jtp:.4f}"
            )

            writer.add_scalar("Train_Epoch/Total_Loss", avg_train_loss, epoch)
            writer.add_scalar("Train_Epoch/MLM_Loss", avg_train_mlm, epoch)
            if Config.USE_JTRANS:
                writer.add_scalar("Train_Epoch/JTP_Loss", avg_train_jtp, epoch)

            # === VALIDATION ===
            logger.info("Start VALIDATION...")
            model.eval()

            total_val_loss = 0
            total_val_mlm = 0
            total_val_jtp = 0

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

                    # Losses extrahieren
                    total_val_loss += outputs["loss"].item()

                    mlm_part = outputs.get("mlm_loss", 0.0)
                    if isinstance(mlm_part, torch.Tensor):
                        mlm_part = mlm_part.item()
                    total_val_mlm += mlm_part

                    jtp_part = outputs.get("jtp_loss", 0.0)
                    if isinstance(jtp_part, torch.Tensor):
                        jtp_part = jtp_part.item()
                    total_val_jtp += jtp_part

                    # Accuracy berechnen
                    total_mlm_acc += calculate_accuracy(
                        outputs["mlm_logits"], labels_mlm
                    )

                    if Config.USE_JTRANS and labels_jtp is not None:
                        # JTP Acc nur berechnen, wenn Labels im Batch vorhanden waren
                        if (labels_jtp != -100).any():
                            acc_jtp = calculate_accuracy(
                                outputs["jtp_logits"], labels_jtp
                            )
                            total_jtp_acc += acc_jtp
                            steps_with_jtp += 1

            # --- EPOCH LOGGING (VAL) ---
            avg_val_loss = total_val_loss / len(val_loader)
            avg_val_mlm = total_val_mlm / len(val_loader)
            avg_val_jtp = total_val_jtp / len(val_loader)

            avg_mlm_acc = total_mlm_acc / len(val_loader)
            avg_jtp_acc = total_jtp_acc / max(steps_with_jtp, 1)

            logger.info(
                f"Val Ep {epoch + 1}   | Total: {avg_val_loss:.4f} | MLM: {avg_val_mlm:.4f} | JTP: {avg_val_jtp:.4f}"
            )
            logger.info(
                f"                | MLM Acc: {avg_mlm_acc:.2%} | JTP Acc: {avg_jtp_acc:.2%}"
            )

            # TensorBoard Val Logs
            writer.add_scalar("Val_Epoch/Total_Loss", avg_val_loss, epoch)
            writer.add_scalar("Val_Epoch/MLM_Loss", avg_val_mlm, epoch)
            writer.add_scalar("Val_Epoch/MLM_Accuracy", avg_mlm_acc, epoch)

            if Config.USE_JTRANS:
                writer.add_scalar("Val_Epoch/JTP_Loss", avg_val_jtp, epoch)
                writer.add_scalar("Val_Epoch/JTP_Accuracy", avg_jtp_acc, epoch)

            # Save Checkpoint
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
