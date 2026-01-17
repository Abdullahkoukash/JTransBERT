class Config:
    USE_JTRANS = True 
    ENABLE_MLM = True
    SEED = 42
    
    LOSS_WEIGHT_MLM = 1.0
    LOSS_WEIGHT_JTP = 1.0

    DATA_DIR = "../data/new_raw_data"

    TRAIN_DIR = f"{DATA_DIR}/train"
    VAL_DIR = f"{DATA_DIR}/val"
    TEST_DIR = f"{DATA_DIR}/test"
        
    OUTPUT_DIR = "../results/JTP_01"
    PROCESSED_DAT_DIR = f"{OUTPUT_DIR}/processed"
    TOKENIZER_PATH = f"{OUTPUT_DIR}/tokenizer"
    MODEL_PATH = f"{OUTPUT_DIR}/bert_model"

    VOCAB_SIZE = 10_000

    MAX_LEN = 256

    HIDDEN_SIZE = 768
    NUM_LAYERS = 6
    NUM_HEADS = 12
    
    BATCH_SIZE = 256
    ACCUMULATION_STEPS = 1
    USE_AMP = True
    NUM_WORKERS = 16

    EPOCHS = 50 
    LEARNING_RATE = 5e-6
    ADAM_EPSILON = 1e-6
    MIN_FUNC_TOKENS = 16

    DEBUG_DATA_RATIO = 1.0

    NUM_JTP_CLASSES = MAX_LEN 

    JTP_PROB = 0.35