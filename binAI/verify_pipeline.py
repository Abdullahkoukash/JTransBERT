import torch
import os
import shutil
import glob
from transformers import BertTokenizerFast
from src.config import Config
from src.utils import AssemblyNormalizer, setup_logger
from src.preprocess import _process_file_list
from src.model import JTransBERT
from src.dataset import BinaryDataset 

MY_TOKENIZER_PATH = f"./results/MLM_01_TEST/tokenizer"
Config.TRAIN_DIR = f"./data/new_raw_data/val"

MANUAL_FILE_PATH = "./data/new_raw_data/val/x64-clang-3.5-O0_ncat.asm.txt" 

TARGET_FUNC_NAME = "pcap_set_datalink" # "pcap_set_datalink" or None for random selection 

logger = setup_logger("VerifyRealData")
TEST_DIR = "test_real_verification"
if os.path.exists(TEST_DIR): shutil.rmtree(TEST_DIR)
os.makedirs(TEST_DIR, exist_ok=True)

def get_real_file():
    if MANUAL_FILE_PATH and os.path.exists(MANUAL_FILE_PATH):
        return MANUAL_FILE_PATH
    files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
    if files: return files[0] 
    raise FileNotFoundError(f"No .txt files found in {Config.TRAIN_DIR}!")

def extract_specific_function(file_path, func_name):
    print(f"-> Searching for function '{func_name}' in {os.path.basename(file_path)}...")
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    filtered_lines = []
    in_func = False
    found = False
    for line in lines:
        if line.strip().startswith("### FUNC:"):
            if func_name in line:
                in_func = True
                found = True
                filtered_lines.append(line)
        elif line.startswith("### ENDFUNC"):
            if in_func:
                filtered_lines.append(line)
                in_func = False
                break 
        elif in_func:
            filtered_lines.append(line)
    if not found:
        print(f"WARNING: Function '{func_name}' not found! Processing entire file.")
        return file_path
    temp_path = f"{TEST_DIR}/single_func_target.txt"
    with open(temp_path, 'w') as f:
        f.writelines(filtered_lines)
    print(f"-> Function isolated in {temp_path}")
    return temp_path

def load_custom_tokenizer(path):
    print(f"-> Loading Tokenizer: {path}")
    try:
        tokenizer = BertTokenizerFast.from_pretrained(path)
    except Exception as e:
        print(f"ERROR: Could not load Tokenizer.\n{e}")
        exit(1)
    normalizer = AssemblyNormalizer()
    tokenizer.add_special_tokens({"additional_special_tokens": normalizer.ALL_SPECIAL_TOKENS})
    return tokenizer

def run_real_check():
    print(f"\n{'='*60}")
    print("STEP 0: Setup & Filter")
    print(f"{'='*60}")
    
    Config.OUTPUT_DIR = TEST_DIR
    Config.PROCESSED_DAT_DIR = f"{TEST_DIR}/processed"
    Config.MIN_FUNC_TOKENS = 0 
    
    try:
        real_file = get_real_file()
        if TARGET_FUNC_NAME:
            target_file = extract_specific_function(real_file, TARGET_FUNC_NAME)
        else:
            target_file = real_file
    except Exception as e:
        print(e)
        return

    tokenizer = load_custom_tokenizer(MY_TOKENIZER_PATH)
    normalizer = AssemblyNormalizer()
    Config.VOCAB_SIZE = len(tokenizer)

    print(f"\n{'='*60}")
    print("CHECK 1: Processing & Masking")
    print(f"{'='*60}")
    
    _process_file_list([target_file], tokenizer, normalizer, "train")

    # Extract function names for mapping
    func_names = []
    with open(target_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("### FUNC:"):
                func_names.append(line.strip().replace("### FUNC:", "").strip())
    
    chunk_path = f"{Config.OUTPUT_DIR}/processed/train/chunk_0.pt"
    if not os.path.exists(chunk_path):
        print("No data generated.")
        return

    ds = BinaryDataset(tokenizer, Config, mode="train", deterministic=True)
    target_item = ds[0]
    display_name_from_idx = None
    
    if not TARGET_FUNC_NAME:
        candidates = []
        for i in range(len(ds)):
            item = ds[i]
            if (item["labels_jtp"] != -100).any():
                candidates.append((i, item))
        
        if candidates:
            import random
            selected_idx, target_item = random.choice(candidates)
            print(f"-> Randomly selected function from {len(candidates)} candidates with Jumps.")
            
            # Try to map index to name
            if selected_idx < len(func_names):
                display_name_from_idx = func_names[selected_idx]
        else:
            print("No function with jumps found in this file.")
            return

    input_ids = target_item["input_ids"]
    labels_mlm = target_item["labels_mlm"]
    labels_jtp = target_item["labels_jtp"]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    
    display_name = TARGET_FUNC_NAME if TARGET_FUNC_NAME else (display_name_from_idx if display_name_from_idx else "Auto-Selected Function")
    print(f"\n>>> VISUALIZATION: {display_name} <<<")
    print(f"Length: {len(tokens)} Tokens")
    print("-" * 105)
    print(f"{'IDX':<5} | {'INPUT':<20} | {'MLM TARGET':<20} | {'JTP TARGET':<20}")
    print("-" * 105)

    jump_found = False
    jump_target_idx = -1

    for idx, (in_tok, mlm_id, jtp_id) in enumerate(zip(tokens, labels_mlm, labels_jtp)):
        if in_tok == "[PAD]": break 
        
        mlm_str = tokenizer.decode([mlm_id]) if mlm_id != -100 else ""
        jtp_str = f"Idx: {jtp_id.item()}" if jtp_id != -100 else ""
        
        marker = ""
        if in_tok == "[LOC]": 
            marker = "<-- JTP MASKED"
            jump_found = True
            # In verification (deterministic=True), the first valid jump we find is consistent
            if jump_target_idx == -1:
                jump_target_idx = jtp_id.item()
        elif in_tok == "[MASK]":
            marker = "<-- MLM MASKED"
        elif idx == jump_target_idx:
            marker = "<-- JUMP TARGET"

        print(f"{idx:<5} | {in_tok:<20} | {mlm_str:<20} | {jtp_str:<20} {marker}")

    print(f"\n{'='*60}")
    print("CHECK 2: Model Embedding Tying (GRADIENT CHECK)")
    print(f"{'='*60}")
    
    if jump_found:
        model = JTransBERT(Config, tokenizer)
        embeddings = model.bert_mlm.bert.embeddings
        
        model.train()
        model.zero_grad()
        
        # We test if the Jump Token 'jump_target_idx' (e.g., [JUMP_50]) correctly
        # acts as the position embedding for position 'jump_target_idx'.
        
        jump_token_str = f"[JUMP_{jump_target_idx}]"
        
        if jump_token_str in tokenizer.get_vocab():
            jump_token_id = tokenizer.convert_tokens_to_ids(jump_token_str)
            test_input = torch.tensor([[jump_token_id]]) # [1, 1]
            
            print(f"-> Verifying Weight Tying for Position {jump_target_idx}")
            print(f"-> This position should use the embedding of token {jump_token_str} (ID {jump_token_id})")
            
            # Create dummy input up to that length
            seq_len = jump_target_idx + 5
            if seq_len > Config.MAX_LEN: seq_len = Config.MAX_LEN
            
            dummy_input = torch.randint(0, Config.VOCAB_SIZE, (1, seq_len))
            # IMPORTANT: We must ensure the model knows that at 'jump_target_idx', the Jump Token is 'jump_token_id'.
            # In the real model, this is done via 'pos_to_jie_map'.
            # JTransBERT init creates this map.
            
            output = model.bert_mlm.bert(input_ids=dummy_input).last_hidden_state
            
            loss = output.sum()
            print("-> Running Backpropagation...")
            loss.backward()
            
            # 1. Check Standard Position Embedding Gradient (Should be 0 for this position!)
            pos_embed_grad = embeddings.position_embeddings.weight.grad
            target_pos_grad = pos_embed_grad[jump_target_idx]
            pos_grad_sum = torch.sum(torch.abs(target_pos_grad)).item()
            
            # 2. Check Word Embedding Gradient for the Jump Token (Should be > 0!)
            word_embed_grad = embeddings.word_embeddings.weight.grad
            jump_token_grad = word_embed_grad[jump_token_id]
            word_grad_sum = torch.sum(torch.abs(jump_token_grad)).item()
            
            print(f"\nRESULTS:")
            print(f"1. Gradient on Standard Position Embedding [{jump_target_idx}]: {pos_grad_sum:.8f}")
            print(f"   (EXPECTED: 0.0, because it should be completely replaced)")
            
            print(f"2. Gradient on Word Embedding for {jump_token_str}: {word_grad_sum:.8f}")
            print(f"   (EXPECTED: > 0.0, because this token's embedding IS the position encoding)")
            
            if pos_grad_sum == 0.0 and word_grad_sum > 0.0:
                print(f"\n[SUCCESS] Weight Tying is ACTIVE and working correctly!")
                print("          The model physically ignores the standard position vector")
                print(f"          and uses the '{jump_token_str}' word vector instead.")
            else:
                print("\n[FAIL] Something is wrong.")
                print("       - Maybe JTrans is disabled?")
                print("       - Maybe the mapping is incorrect?")
            
        else:
            print(f"[WARN] {jump_token_str} not in Tokenizer.")
    else:
        print("No jump found in this function.")

if __name__ == "__main__":
    run_real_check()