# src/config.py
class Config:
    USE_JTRANS = False

    DATA_DIR = "../data/new_raw_data/"
    TRAIN_DIR = f"{DATA_DIR}/train"
    VAL_DIR = f"{DATA_DIR}/val"
    OUTPUT_DIR = "../JTP2"
    TOKENIZER_PATH = f"{OUTPUT_DIR}/tokenizer"
    MODEL_PATH = f"{OUTPUT_DIR}/bert_model"

    VOCAB_SIZE = 10_000  # Etwas höher für die JUMP Tokens
    MAX_LEN = 512
    HIDDEN_SIZE = 768
    NUM_LAYERS = 6
    NUM_HEADS = 12

    BATCH_SIZE = 4
    EPOCHS = 1
    LEARNING_RATE = 5e-5

    # --- ÄNDERUNG FÜR PAPER LOGIK ---
    # Das Modell sagt nun den Index vorher (0 bis 511).
    # Da MAX_LEN = 512, gibt es maximal 512 mögliche Ziele.
    NUM_JTP_CLASSES = MAX_LEN

    # Optional: Wahrscheinlichkeit für Maskierung
    JTP_PROB = 0.3
