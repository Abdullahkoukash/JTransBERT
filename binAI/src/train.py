# src/train.py
import os
import glob
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from tokenizers import BertWordPieceTokenizer
from transformers import BertTokenizerFast
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .dataset import BinaryDataset
from .model import JTransBERT
from .utils import setup_logger



logger = setup_logger("Train")

def train_tokenizer():
    if os.path.exists(Config.TOKENIZER_PATH):
        logger.info(f"Tokenizer existiert bereits in {Config.TOKENIZER_PATH}")
        return

    logger.info("Erstelle Trainings-Korpus für Tokenizer...")
    files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")[:2000] 
    
    if not files:
        logger.error(f"Keine Trainingsdaten in {Config.TRAIN_DIR} gefunden!")
        return

    corpus_file = "tokenizer_corpus.tmp"
    with open(corpus_file, "w") as f:
        for file_path in files:
            try:
                with open(file_path, "r") as infile:
                    for line in infile:
                        parts = line.strip().split('\t')
                        if len(parts) >= 3:
                            text = f"{parts[1]} {parts[2]}"
                            # WICHTIG: Normalisierung vor Tokenizer Training
                            text = text.lower().replace(',', ' ').replace('[', ' ').replace(']', ' ')
                            # Hex und Zahlen entfernen, damit Vocab sauber bleibt
                            import re
                            text = re.sub(r'-?0x[0-9a-fA-F]+', 'const', text)
                            text = re.sub(r'\b\d+\b', 'const', text)
                            f.write(text + "\n")
            except Exception:
                continue

    logger.info("Trainiere WordPiece Tokenizer...")
    tokenizer = BertWordPieceTokenizer(clean_text=True, lowercase=True)
    
    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[LOC]", "CONST"]
    
    tokenizer.train(
        files=[corpus_file],
        vocab_size=Config.VOCAB_SIZE,
        min_frequency=2,
        show_progress=True,
        special_tokens=special_tokens,
        wordpieces_prefix="##"
    )
    
    os.makedirs(Config.TOKENIZER_PATH, exist_ok=True)
    tokenizer.save_model(Config.TOKENIZER_PATH)
    if os.path.exists(corpus_file):
        os.remove(corpus_file)
        
    logger.info(f"Tokenizer fertig und gespeichert.")

def run_training():
    # 1. Setup
    train_tokenizer()
    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)

    train_files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
    val_files = glob.glob(f"{Config.VAL_DIR}/*.txt")
    val_files = val_files[:500] # Limitierung für Val Speed

    logger.info(f"Files: {len(train_files)} Train, {len(val_files)} Val")
    
    train_ds = BinaryDataset(train_files, tokenizer, Config)
    val_ds = BinaryDataset(val_files, tokenizer, Config)
    
    # Mac Optimierung: num_workers=0 für Stabilität
    train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    logger.info(f"Hardware: {device} | JTrans: {Config.USE_JTRANS}")

    model = JTransBERT(Config).to(device)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    # TensorBoard
    log_dir = os.path.join(Config.OUTPUT_DIR, "runs")
    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0

    try:
        for epoch in range(Config.EPOCHS):
            logger.info(f"--- Start Epoche {epoch + 1}/{Config.EPOCHS} ---")
            
            # === TRAINING LOOP ===
            model.train() # Wichtig: Dropout an, Gradients an
            total_train_loss = 0
            
            train_bar = tqdm(train_loader, desc=f"Training Ep {epoch+1}")
            
            for batch in train_bar:
                # Daten auf Device
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels_mlm = batch['labels_mlm'].to(device)
                
                labels_jtp = None
                if Config.USE_JTRANS:
                    labels_jtp = batch['labels_jtp'].to(device)

                optimizer.zero_grad()
                
                outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)
                loss = outputs['loss']
                
                loss.backward()
                optimizer.step()
                
                current_loss = loss.item()
                total_train_loss += current_loss
                
                # Logging alle 50 Steps
                if global_step % 50 == 0:
                    writer.add_scalar("Train/Step_Loss", current_loss, global_step)
                    if Config.USE_JTRANS:
                        writer.add_scalar("Train/Step_MLM_Loss", outputs['mlm_loss'].item(), global_step)
                        writer.add_scalar("Train/Step_JTP_Loss", outputs['jtp_loss'].item(), global_step)
                
                global_step += 1
                train_bar.set_postfix(loss=f"{current_loss:.4f}")

            avg_train_loss = total_train_loss / len(train_loader)
            logger.info(f"Train Loss Epoche {epoch+1}: {avg_train_loss:.4f}")
            writer.add_scalar("Train/Epoch_Loss", avg_train_loss, epoch)

            # === VALIDATION LOOP (NEU!) ===
            logger.info("Starte Validierung...")
            model.eval() # Wichtig: Dropout aus, keine Gradients
            total_val_loss = 0
            
            # torch.no_grad() spart massiv Speicher und Zeit bei Val
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validierung"):
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels_mlm = batch['labels_mlm'].to(device)
                    
                    labels_jtp = None
                    if Config.USE_JTRANS:
                        labels_jtp = batch['labels_jtp'].to(device)
                    
                    outputs = model(input_ids, attention_mask, labels_mlm, labels_jtp)
                    total_val_loss += outputs['loss'].item()

            avg_val_loss = total_val_loss / len(val_loader)
            logger.info(f"Validation Loss Epoche {epoch+1}: {avg_val_loss:.4f}")
            
            # In TensorBoard schreiben: Das ist die wichtigste Kurve!
            writer.add_scalar("Val/Epoch_Loss", avg_val_loss, epoch)

            # === CHECKPOINTING ===
            save_path = f"{Config.MODEL_PATH}_ep{epoch+1}"
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            logger.info(f"Checkpoint gespeichert: {save_path}")

    finally:
        writer.close()
        # Final Save
        os.makedirs(Config.MODEL_PATH, exist_ok=True)
        model.save_pretrained(Config.MODEL_PATH)
        tokenizer.save_pretrained(Config.MODEL_PATH)
        logger.info("Training beendet.")




#region x
# # src/train.py
# import os
# import glob
# import torch
# from torch.utils.data import DataLoader
# from torch.optim import AdamW
# from tqdm import tqdm
# from tokenizers import BertWordPieceTokenizer
# from transformers import BertTokenizerFast
# import re

# # NEU: TensorBoard Import
# from torch.utils.tensorboard import SummaryWriter




# # Lokale Imports
# from .config import Config
# from .dataset import BinaryDataset
# from .model import JTransBERT
# from .utils import setup_logger

# logger = setup_logger("Train")


# def train_tokenizer():
#     if os.path.exists(Config.TOKENIZER_PATH):
#         logger.info(f"Tokenizer existiert bereits in {Config.TOKENIZER_PATH}")
#         return

#     logger.info("Erstelle Trainings-Korpus für Tokenizer...")

#     files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")[:2000]

#     if not files:
#         logger.error(f"Keine Trainingsdaten in {Config.TRAIN_DIR} gefunden!")
#         return

#     corpus_file = "tokenizer_corpus.tmp"
#     with open(corpus_file, "w") as f:
#         for file_path in files:
#             try:
#                 with open(file_path, "r") as infile:
#                     for line in infile:
#                         parts = line.strip().split("\t")
#                         if len(parts) >= 3:
#                             # Mnemonic + Operanden
#                             text = f"{parts[1]} {parts[2]}"

#                             # --- WICHTIGER FIX: Normalisierung VOR dem Vokabular-Lernen ---
#                             text = text.lower()
#                             text = (
#                                 text.replace(",", " ")
#                                 .replace("[", " ")
#                                 .replace("]", " ")
#                             )

#                             # Hex-Zahlen (0x...) und normale Zahlen durch 'const' ersetzen
#                             # Das verhindert, dass 0x7e4fb8 im Vocab landet!
#                             text = re.sub(r"-?0x[0-9a-fA-F]+", "const", text)
#                             text = re.sub(r"\b\d+\b", "const", text)

#                             # Whitespace bereinigen
#                             text = " ".join(text.split())

#                             f.write(text + "\n")
#             except Exception:
#                 continue

#     logger.info("Trainiere WordPiece Tokenizer (auf normalisierten Daten)...")
#     tokenizer = BertWordPieceTokenizer(clean_text=True, lowercase=True)

#     special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[LOC]", "CONST"]

#     tokenizer.train(
#         files=[corpus_file],
#         vocab_size=Config.VOCAB_SIZE,
#         min_frequency=2,
#         show_progress=True,
#         special_tokens=special_tokens,
#         wordpieces_prefix="##",
#     )

#     os.makedirs(Config.TOKENIZER_PATH, exist_ok=True)
#     tokenizer.save_model(Config.TOKENIZER_PATH)

#     if os.path.exists(corpus_file):
#         os.remove(corpus_file)

#     logger.info(f"Tokenizer fertig und gespeichert.")


# # def train_tokenizer():
# #     """
# #     Trainiert einen WordPiece Tokenizer auf den Assembly-Daten,
# #     falls noch keiner existiert.
# #     """
# #     if os.path.exists(Config.TOKENIZER_PATH):
# #         logger.info(f"Tokenizer existiert bereits in {Config.TOKENIZER_PATH}")
# #         return

# #     logger.info("Erstelle Trainings-Korpus für Tokenizer...")

# #     # Wir nehmen nur eine Teilmenge der Dateien, um Zeit zu sparen (z.B. 2000)
# #     files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")[:2000]

# #     if not files:
# #         logger.error(f"Keine Trainingsdaten in {Config.TRAIN_DIR} gefunden!")
# #         return

# #     # Temporäre Datei schreiben
# #     corpus_file = "tokenizer_corpus.tmp"
# #     with open(corpus_file, "w") as f:
# #         for file_path in files:
# #             try:
# #                 with open(file_path, "r") as infile:
# #                     for line in infile:
# #                         parts = line.strip().split("\t")
# #                         if len(parts) >= 3:
# #                             text = f"{parts[1]} {parts[2]}"
# #                             text = (
# #                                 text.lower()
# #                                 .replace(",", " ")
# #                                 .replace("[", " ")
# #                                 .replace("]", " ")
# #                             )
# #                             f.write(text + "\n")
# #             except Exception:
# #                 continue

# #     logger.info("Trainiere WordPiece Tokenizer...")
# #     tokenizer = BertWordPieceTokenizer(clean_text=True, lowercase=True)

# #     special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[LOC]", "CONST"]

# #     tokenizer.train(
# #         files=[corpus_file],
# #         vocab_size=Config.VOCAB_SIZE,
# #         min_frequency=2,
# #         show_progress=True,
# #         special_tokens=special_tokens,
# #         wordpieces_prefix="##",
# #     )

# #     os.makedirs(Config.TOKENIZER_PATH, exist_ok=True)
# #     tokenizer.save_model(Config.TOKENIZER_PATH)

# #     if os.path.exists(corpus_file):
# #         os.remove(corpus_file)

# #     logger.info(f"Tokenizer fertig und gespeichert.")


# def run_training():
#     """
#     Der Haupt-Trainings-Loop mit TensorBoard Support.
#     """
#     # 1. Tokenizer vorbereiten
#     train_tokenizer()
#     tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)

#     # 2. Datasets laden
#     train_files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
#     val_files = glob.glob(f"{Config.VAL_DIR}/*.txt")
#     val_files = val_files[:500]  # Limit für Validation

#     logger.info(f"Gefundene Dateien - Train: {len(train_files)}, Val: {len(val_files)}")

#     train_dataset = BinaryDataset(train_files, tokenizer, Config)
#     val_dataset = BinaryDataset(val_files, tokenizer, Config)

#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=Config.BATCH_SIZE,
#         shuffle=True,
#         num_workers=0,
#         pin_memory=True,
#     )

#     # 3. Modell & Hardware
#     if torch.cuda.is_available():
#         device = torch.device("cuda")
#     elif torch.backends.mps.is_available():
#         device = torch.device("mps")
#     else:
#         device = torch.device("cpu")

#     logger.info(f"Nutze Hardware: {device}")
#     logger.info(f"JTrans Modus aktiv: {Config.USE_JTRANS}")

#     model = JTransBERT(Config).to(device)
#     optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

#     # --- NEU: TensorBoard Writer initialisieren ---
#     # Logs werden in ./output/runs/ gespeichert
#     log_dir = os.path.join(Config.OUTPUT_DIR, "runs")
#     writer = SummaryWriter(log_dir=log_dir)
#     logger.info(f"TensorBoard Logs werden gespeichert in: {log_dir}")

#     global_step = 0  # Zähler für die Gesamt-Schritte über alle Epochen

#     # 4. Training Loop
#     model.train()

#     for epoch in range(Config.EPOCHS):
#         logger.info(f"Starte Epoche {epoch + 1}/{Config.EPOCHS}")

#         total_loss = 0
#         progress_bar = tqdm(train_loader, desc=f"Training Ep {epoch + 1}")

#         for batch in progress_bar:
#             input_ids = batch["input_ids"].to(device)
#             attention_mask = batch["attention_mask"].to(device)
#             labels_mlm = batch["labels_mlm"].to(device)

#             labels_jtp = None
#             if Config.USE_JTRANS:
#                 labels_jtp = batch["labels_jtp"].to(device)

#             optimizer.zero_grad()

#             outputs = model(
#                 input_ids=input_ids,
#                 attention_mask=attention_mask,
#                 labels_mlm=labels_mlm,
#                 labels_jtp=labels_jtp,
#             )

#             loss = outputs["loss"]
#             loss.backward()
#             optimizer.step()

#             current_loss = loss.item()
#             total_loss += current_loss

#             # --- NEU: Logging in TensorBoard (alle 50 Steps) ---
#             if global_step % 50 == 0:
#                 writer.add_scalar("Train/Total_Loss", current_loss, global_step)

#                 # Detaillierte Losses loggen, falls verfügbar
#                 if outputs.get("mlm_loss") is not None:
#                     writer.add_scalar(
#                         "Train/MLM_Loss", outputs["mlm_loss"].item(), global_step
#                     )

#                 if Config.USE_JTRANS and outputs.get("jtp_loss") is not None:
#                     writer.add_scalar(
#                         "Train/JTP_Loss", outputs["jtp_loss"].item(), global_step
#                     )

#                 # Lernrate loggen (optional)
#                 writer.add_scalar(
#                     "Train/Learning_Rate", optimizer.param_groups[0]["lr"], global_step
#                 )

#             global_step += 1

#             # Progress Bar Update
#             logs = {"loss": f"{current_loss:.4f}"}
#             if Config.USE_JTRANS:
#                 logs["mlm"] = f"{outputs['mlm_loss'].item():.3f}"
#                 logs["jtp"] = f"{outputs['jtp_loss'].item():.3f}"
#             progress_bar.set_postfix(logs)

#         avg_loss = total_loss / len(train_loader)
#         logger.info(f"Epoche {epoch + 1} beendet. Avg Loss: {avg_loss:.4f}")

#         # Epochen-Loss auch in Tensorboard
#         writer.add_scalar("Train/Epoch_Avg_Loss", avg_loss, epoch)

#         # Checkpoint speichern
#         save_path = f"{Config.MODEL_PATH}_ep{epoch + 1}"
#         os.makedirs(save_path, exist_ok=True)
#         model.save_pretrained(save_path)
#         tokenizer.save_pretrained(save_path)
#         logger.info(f"Checkpoint gespeichert: {save_path}")

#     # Finales Speichern & Writer schließen
#     os.makedirs(Config.MODEL_PATH, exist_ok=True)
#     model.save_pretrained(Config.MODEL_PATH)
#     tokenizer.save_pretrained(Config.MODEL_PATH)

#     writer.close()  # WICHTIG: Writer schließen
#     logger.info(f"Training abgeschlossen. Modell gespeichert in {Config.MODEL_PATH}")

#endregion