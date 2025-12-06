# src/config.py
class Config:
    USE_JTRANS = False

    DATA_DIR = "../data/new_raw_data/"
    TRAIN_DIR = f"{DATA_DIR}/train"
    VAL_DIR = f"{DATA_DIR}/val"
    OUTPUT_DIR = "../test_output"
    TOKENIZER_PATH = f"{OUTPUT_DIR}/tokenizer"
    MODEL_PATH = f"{OUTPUT_DIR}/bert_model"

    VOCAB_SIZE = 10_000
    MAX_LEN = 512
    HIDDEN_SIZE = 768
    NUM_LAYERS = 6
    NUM_HEADS = 12

    BATCH_SIZE = 4
    EPOCHS = 5
    LEARNING_RATE = 5e-5

    NUM_JTP_CLASSES = MAX_LEN

    JTP_PROB = 0.15
