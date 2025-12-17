class Config:
    USE_JTRANS = True 

    DATA_DIR = "../data/TEST_DATASET/"
    TRAIN_DIR = f"{DATA_DIR}/train"
    VAL_DIR = f"{DATA_DIR}/val"
    TEST_DIR = f"{DATA_DIR}/test"
        
    OUTPUT_DIR = "../results/MLM_01_TEST"
    TOKENIZER_PATH = f"{OUTPUT_DIR}/tokenizer"
    MODEL_PATH = f"{OUTPUT_DIR}/bert_model"

    VOCAB_SIZE = 10_000
    MAX_LEN = 512
    HIDDEN_SIZE = 768
    NUM_LAYERS = 6
    NUM_HEADS = 12
    
    BATCH_SIZE = 4
    ACCUMULATION_STEPS = 16
    USE_AMP = False

    EPOCHS = 50 
    LEARNING_RATE = 1e-5
    ADAM_EPSILON = 1e-6

    
    
    MIN_FUNC_TOKENS = 5


    DEBUG_DATA_RATIO = 1.0 

    NUM_JTP_CLASSES = MAX_LEN 
    JTP_PROB = 0.5