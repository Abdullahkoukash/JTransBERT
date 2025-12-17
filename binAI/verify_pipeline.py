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

# ==========================================
# KONFIGURATION
# ==========================================
MY_TOKENIZER_PATH = f"./results/MLM_JTRANS_FINAL_FULL_TEST_DEBUG/tokenizer"
Config.TRAIN_DIR = f"./data/new_raw_data/val"

# Optional: Spezifische Datei
MANUAL_FILE_PATH = "./data/new_raw_data/val/x64-clang-9-O2_curl.asm.txt" 

# Optional: Spezifische Funktion
TARGET_FUNC_NAME = "encoder_7bit_read" 
# ==========================================

logger = setup_logger("VerifyRealData")
TEST_DIR = "test_real_verification"
if os.path.exists(TEST_DIR): shutil.rmtree(TEST_DIR)
os.makedirs(TEST_DIR, exist_ok=True)

def get_real_file():
    if MANUAL_FILE_PATH and os.path.exists(MANUAL_FILE_PATH):
        return MANUAL_FILE_PATH
    files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
    if files: return files[0] 
    raise FileNotFoundError(f"Keine .txt Dateien in {Config.TRAIN_DIR} gefunden!")

def extract_specific_function(file_path, func_name):
    print(f"-> Suche nach Funktion '{func_name}' in {os.path.basename(file_path)}...")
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
        print(f"WARNUNG: Funktion '{func_name}' nicht gefunden! Verarbeite ganze Datei.")
        return file_path
    temp_path = f"{TEST_DIR}/single_func_target.txt"
    with open(temp_path, 'w') as f:
        f.writelines(filtered_lines)
    print(f"-> Funktion isoliert in {temp_path}")
    return temp_path

def load_custom_tokenizer(path):
    print(f"-> Lade Tokenizer: {path}")
    try:
        tokenizer = BertTokenizerFast.from_pretrained(path)
    except Exception as e:
        print(f"FEHLER: Tokenizer nicht ladbar.\n{e}")
        exit(1)
    normalizer = AssemblyNormalizer()
    tokenizer.add_special_tokens({"additional_special_tokens": normalizer.ALL_SPECIAL_TOKENS})
    return tokenizer

def run_real_check():
    print(f"\n{'='*60}")
    print("SCHRITT 0: Setup & Filter")
    print(f"{'='*60}")
    
    Config.OUTPUT_DIR = TEST_DIR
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
    
    chunk_path = f"{Config.OUTPUT_DIR}/processed/train/chunk_0.pt"
    if not os.path.exists(chunk_path):
        print("Keine Daten generiert.")
        return

    ds = BinaryDataset(tokenizer, Config, mode="train", deterministic=True)
    if len(ds) == 0:
        print("Dataset leer.")
        return
        
    target_item = ds[0]
    if not TARGET_FUNC_NAME:
        for i in range(len(ds)):
            item = ds[i]
            if (item["labels_jtp"] != -100).any():
                target_item = item
                break

    input_ids = target_item["input_ids"]
    labels_mlm = target_item["labels_mlm"]
    labels_jtp = target_item["labels_jtp"]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    
    display_name = TARGET_FUNC_NAME if TARGET_FUNC_NAME else "Auto-Selected Function"
    print(f"\n>>> VISUALISIERUNG: {display_name} <<<")
    print(f"Länge: {len(tokens)} Tokens")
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
            jump_target_idx = jtp_id.item()
        elif in_tok == "[MASK]":
            marker = "<-- MLM MASKED"
        elif idx == jump_target_idx:
            marker = "<-- JUMP ZIEL"

        print(f"{idx:<5} | {in_tok:<20} | {mlm_str:<20} | {jtp_str:<20} {marker}")

    print(f"\n{'='*60}")
    print("CHECK 2: Model Embedding Tying (GRADIENT CHECK)")
    print(f"{'='*60}")
    
    if jump_found:
        model = JTransBERT(Config, tokenizer)
        embeddings = model.bert_mlm.bert.embeddings
        
        # Wichtig: Training Mode aktivieren, damit Gradienten fließen
        model.train()
        model.zero_grad()
        
        # Test Token erstellen
        jump_token_str = f"[JUMP_{jump_target_idx}]"
        
        if jump_token_str in tokenizer.get_vocab():
            jump_token_id = tokenizer.convert_tokens_to_ids(jump_token_str)
            test_input = torch.tensor([[jump_token_id]]) # [1, 1]
            
            # Forward Pass nur durch die Embeddings
            print(f"-> Schicke {jump_token_str} durch die Embeddings...")
            output = embeddings(input_ids=test_input)
            
            # Dummy Loss berechnen (Summe aller Outputs)
            loss = output.sum()
            
            # Backward Pass (Berechne Gradienten)
            print("-> Führe Backpropagation aus...")
            loss.backward()
            
            # HIER IST DER BEWEIS:
            # Wir schauen uns die Gradienten der Position-Embeddings an.
            # Wenn Embedding-Tying funktioniert, muss der Gradient für Position 'jump_target_idx' != 0 sein.
            
            pos_embed_grad = embeddings.position_embeddings.weight.grad
            target_grad = pos_embed_grad[jump_target_idx]
            grad_sum = torch.sum(torch.abs(target_grad)).item()
            
            print(f"\nGradient Summe für Position {jump_target_idx}: {grad_sum:.8f}")
            
            if grad_sum > 0.0:
                print(f"[OK] Embedding Tying ERFOLGREICH!")
                print("     Das Modell leitet Gradienten vom Jump-Token direkt in die Positions-Matrix.")
                print("     (Parameter Sharing ist physikalisch bewiesen)")
            else:
                print("[FAIL] Gradient ist 0. Das Tying ist nicht aktiv.")
                
            # Optional: Prüfen ob Word Embedding Gradient 0 ist (sollte so sein, da überschrieben)
            word_embed_grad = embeddings.word_embeddings.weight.grad
            if word_embed_grad is not None:
                word_grad_sum = torch.sum(torch.abs(word_embed_grad[jump_token_id])).item()
                print(f"Gradient Summe für Word-Embedding (sollte ~0 sein): {word_grad_sum:.8f}")
            
        else:
            print(f"[WARN] {jump_token_str} nicht im Tokenizer.")
    else:
        print("Kein Jump in dieser Funktion gefunden.")

if __name__ == "__main__":
    run_real_check()