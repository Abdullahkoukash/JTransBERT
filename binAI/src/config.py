class Config:
    USE_JTRANS = False

    DATA_DIR = "../data/new_raw_data/"
    TRAIN_DIR = f"{DATA_DIR}/train"
    VAL_DIR = f"{DATA_DIR}/val"
    OUTPUT_DIR = "../MLM_0"
    TOKENIZER_PATH = f"{OUTPUT_DIR}/tokenizer"
    MODEL_PATH = f"{OUTPUT_DIR}/bert_model"

    VOCAB_SIZE = 10_000
    MAX_LEN = 512
    HIDDEN_SIZE = 768
    NUM_LAYERS = 6
    NUM_HEADS = 12

    BATCH_SIZE = 16
    EPOCHS = 50
    LEARNING_RATE = 5e-5

    NUM_JTP_CLASSES = MAX_LEN

    JTP_PROB = 0.15
