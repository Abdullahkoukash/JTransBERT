# src/config.py


class Config:
    USE_JTRANS = True  # Default: Nur MLM. Wird via run_pipeline.py überschrieben.

    DATA_DIR = "../data/function_data_x64/"
    TRAIN_DIR = f"{DATA_DIR}/train"
    VAL_DIR = f"{DATA_DIR}/val"
    OUTPUT_DIR = "../JTP_fb_1"
    TOKENIZER_PATH = f"{OUTPUT_DIR}/tokenizer"
    MODEL_PATH = f"{OUTPUT_DIR}/bert_model"

    VOCAB_SIZE = 10_000
    MAX_LEN = 512
    HIDDEN_SIZE = 768
    NUM_LAYERS = 6
    NUM_HEADS = 12

    BATCH_SIZE = 8
    EPOCHS = 50
    LEARNING_RATE = 5e-5

    JUMP_RANGE = 32
    NUM_JTP_CLASSES = (JUMP_RANGE * 2) + 2
