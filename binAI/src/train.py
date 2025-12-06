# src/train.py
import os
import glob
import torch
import shutil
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
    # 1. Alten Tokenizer löschen, um sauber zu starten
    if os.path.exists(Config.TOKENIZER_PATH):
        logger.warning(f"Lösche alten Tokenizer in {Config.TOKENIZER_PATH}...")
        shutil.rmtree(Config.TOKENIZER_PATH)

    logger.info("Erstelle Trainings-Korpus...")
    files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")[:2000]

    # Normalizer holen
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
                            # Wir nutzen hier die Normalisierung für das Vokabular
                            raw = parts[1] + " " + parts[2]
                            clean = normalizer.normalize_for_tokenizer_training(raw)
                            f.write(clean + "\n")
            except:
                continue

    logger.info("Trainiere WordPiece Tokenizer (Rust Basis)...")

    # Basis-Training mit dem schnellen Rust-Tokenizer
    tokenizer = BertWordPieceTokenizer(clean_text=True, lowercase=True)

    # Wir übergeben die Special Tokens hier für das Vokabular-Training
    tokenizer.train(
        files=[corpus_file],
        vocab_size=Config.VOCAB_SIZE,
        min_frequency=2,
        special_tokens=normalizer.ALL_SPECIAL_TOKENS,
    )

    # --- HIER KOMMT DAS FEEDBACK DEINES FREUNDES ZUM TRAGEN ---
    logger.info(
        "Konvertiere zu Transformers Tokenizer und registriere Special Tokens..."
    )

    # 1. Wir speichern erst das Vokabular temporär
    os.makedirs(Config.TOKENIZER_PATH, exist_ok=True)
    tokenizer.save_model(Config.TOKENIZER_PATH)

    # 2. Wir laden es als "echten" HF Tokenizer
    # Das erlaubt uns, die "split_special_tokens" Logik zu kontrollieren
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

    # 3. DAS IST DER MISSING LINK: Explizites Hinzufügen als Special Tokens
    # Damit wird garantiert, dass sie nicht zerhackt werden.
    # Wir fügen ALLE unsere Tokens (auch JUMP_...) als special tokens hinzu.
    # Dein Freund meinte, JUMP ginge auch als normal, aber als Special ist es sicherer gegen Splitting.
    fast_tokenizer.add_special_tokens(
        {"additional_special_tokens": normalizer.ALL_SPECIAL_TOKENS}
    )

    # 4. Speichern der kompletten Konfiguration (tokenizer.json + special_tokens_map.json)
    fast_tokenizer.save_pretrained(Config.TOKENIZER_PATH)

    if os.path.exists(corpus_file):
        os.remove(corpus_file)

    logger.info(
        f"Tokenizer mit registrierten Special Tokens gespeichert in {Config.TOKENIZER_PATH}"
    )


def run_training():
    # ... (Code von oben kopieren oder lassen, nur train_tokenizer wurde geändert)
    # Hier kurz der Anfang, damit der Kontext klar ist:
    train_tokenizer()
    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)

    # ... Rest identisch zu deiner Datei ...
    train_files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
    val_files = glob.glob(f"{Config.VAL_DIR}/*.txt")[:500]

    logger.info(f"Files: {len(train_files)} Train, {len(val_files)} Val")

    train_ds = BinaryDataset(train_files, tokenizer, Config)
    val_ds = BinaryDataset(val_files, tokenizer, Config)

    train_loader = DataLoader(
        train_ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info(f"Hardware: {device} | JTrans: {Config.USE_JTRANS}")

    model = JTransBERT(Config).to(device)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    log_dir = os.path.join(Config.OUTPUT_DIR, "runs")
    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0

    try:
        for epoch in range(Config.EPOCHS):
            logger.info(f"--- Start Epoche {epoch + 1}/{Config.EPOCHS} ---")
            model.train()
            total_train_loss = 0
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

                if global_step % 50 == 0:
                    writer.add_scalar("Train/Step_Loss", current_loss, global_step)

                global_step += 1
                train_bar.set_postfix(loss=f"{current_loss:.4f}")

            avg_train_loss = total_train_loss / len(train_loader)
            logger.info(f"Train Loss: {avg_train_loss:.4f}")
            writer.add_scalar("Train/Epoch_Loss", avg_train_loss, epoch)

            # Validation und Save Code hier... (wie in deiner Datei)
            save_path = f"{Config.MODEL_PATH}_ep{epoch + 1}"
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

    finally:
        writer.close()
        os.makedirs(Config.MODEL_PATH, exist_ok=True)
        model.save_pretrained(Config.MODEL_PATH)
        tokenizer.save_pretrained(Config.MODEL_PATH)
