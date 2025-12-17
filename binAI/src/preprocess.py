import os
import re
import glob
import torch
import shutil
from tqdm import tqdm
from transformers import BertTokenizerFast
from tokenizers import BertWordPieceTokenizer
from .utils import AssemblyNormalizer, setup_logger
from .config import Config

logger = setup_logger("Preprocess")
CHUNK_SIZE = 10000

def train_tokenizer():
    if os.path.exists(Config.TOKENIZER_PATH):
        logger.warning(f"Lösche alten Tokenizer in {Config.TOKENIZER_PATH}...")
        shutil.rmtree(Config.TOKENIZER_PATH)

    logger.info("Erstelle Trainings-Korpus...")
    files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
    if not files:
        raise ValueError(f"Keine Trainingsdaten in {Config.TRAIN_DIR} gefunden!")

    num_classes = getattr(Config, "NUM_JTP_CLASSES", Config.MAX_LEN)
    normalizer = AssemblyNormalizer(num_jump_classes=num_classes)
    corpus_file = f"tokenizer_corpus_{os.getpid()}.tmp"

    try:
        with open(corpus_file, "w", encoding="utf-8") as f:
            for file_path in tqdm(files, desc="Corpus Build"):
                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as infile:
                        for line in infile:
                            parts = line.strip().split("\t")
                            if len(parts) >= 3:
                                raw = parts[1] + " " + parts[2]
                                clean = normalizer.normalize_for_tokenizer_training(raw)
                                f.write(clean + "\n")
                except: continue

        logger.info("Trainiere WordPiece Tokenizer...")
        tokenizer = BertWordPieceTokenizer(clean_text=True, lowercase=True)
        tokenizer.train(
            files=[corpus_file],
            vocab_size=Config.VOCAB_SIZE,
            min_frequency=2,
            special_tokens=normalizer.ALL_SPECIAL_TOKENS,
        )

        os.makedirs(Config.TOKENIZER_PATH, exist_ok=True)
        tokenizer.save_model(Config.TOKENIZER_PATH)
        
        fast_tokenizer = BertTokenizerFast(
            vocab_file=os.path.join(Config.TOKENIZER_PATH, "vocab.txt"),
            do_lower_case=True,
            unk_token="[UNK]", sep_token="[SEP]", pad_token="[PAD]",
            cls_token="[CLS]", mask_token="[MASK]", clean_text=True,
            tokenize_chinese_chars=False,
        )
        fast_tokenizer.add_special_tokens({"additional_special_tokens": normalizer.ALL_SPECIAL_TOKENS})
        fast_tokenizer.save_pretrained(Config.TOKENIZER_PATH)

    finally:
        if os.path.exists(corpus_file): os.remove(corpus_file)

def _process_file_list(files, tokenizer, normalizer, mode, save_root=None):
    if not files: return

    if save_root is None:
        save_root = os.path.join(Config.OUTPUT_DIR, "processed")

    save_dir = os.path.join(save_root, mode)
    if os.path.exists(save_dir): shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    data_buffer = []
    chunk_counter = 0

    min_func_len = getattr(Config, "MIN_FUNC_TOKENS", 20)

    # --- PERFORMANCE OPTIMIERUNG ---
    vocab_dict = tokenizer.get_vocab()
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    
    # Fallback ID für [CONST] cachen
    const_token_str = normalizer.TOK_CONST
    const_id = vocab_dict.get(const_token_str, tokenizer.unk_token_id)

    logger.info(f"Processing {mode} -> {save_dir} (Min Len: {min_func_len})")

    for fp in tqdm(files, desc=f"Proc {mode}"):
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except: continue

        lines = content.splitlines()
        current_func_lines = []
        in_func = False
        file_functions = []

        for line in lines:
            if line.startswith("### FUNC:"):
                in_func = True
                current_func_lines = []
            elif line.startswith("### ENDFUNC"):
                in_func = False
                if current_func_lines: file_functions.append(current_func_lines)
            elif in_func:
                current_func_lines.append(line)

        for func_lines in file_functions:
            # PASS 1: Parse instructions
            parsed_instrs = []
            addr_to_instr = {}
            for line in func_lines:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    try:
                        addr = int(parts[0], 16)
                        instr_obj = {
                            "addr": addr, "mnemonic": parts[1].strip(),
                            "op_str": parts[2] if len(parts) > 2 else "",
                            "token_start_idx": -1
                        }
                        parsed_instrs.append(instr_obj)
                        addr_to_instr[addr] = instr_obj
                    except: pass
            if not parsed_instrs: continue

            # PASS 2: Calculate Token Positions
            current_token_idx = 1 
            for instr in parsed_instrs:
                if current_token_idx >= Config.MAX_LEN - 1:
                    instr["token_start_idx"] = -1
                else:
                    instr["token_start_idx"] = current_token_idx
                
                norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
                current_token_idx += len(tokenizer(norm_mnem, add_special_tokens=False)["input_ids"])

                clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
                for tok in clean_op.split():
                    if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(r"-?\d+", tok):
                        current_token_idx += 1 
                    else:
                        current_token_idx += len(tokenizer(tok, add_special_tokens=False)["input_ids"])

            # PASS 3: Generate Final Tokens & [JUMP_XXX]
            final_tokens = [cls_id]
            final_labels_jtp = [-100]

            for instr in parsed_instrs:
                if len(final_tokens) >= Config.MAX_LEN - 1: break
                
                norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
                mnem_ids = tokenizer(norm_mnem, add_special_tokens=False)["input_ids"]
                final_tokens.extend(mnem_ids)
                final_labels_jtp.extend([-100] * len(mnem_ids))

                clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
                is_jump_instr = normalizer.is_jump(instr["mnemonic"])

                for tok in clean_op.split():
                    ftok_id = []
                    is_target = False
                    tgt_idx = -1

                    if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(r"-?\d+", tok):
                        try:
                            val = int(tok, 16) if "0x" in tok.lower() else int(tok)
                            
                            # --- STRICT PAPER LOGIC START ---
                            # Wir prüfen strikt, ob wir ein gültiges JUMP-Token generieren können.
                            if is_jump_instr and (val in addr_to_instr):
                                target_obj = addr_to_instr[val]
                                t_idx = target_obj["token_start_idx"]
                                
                                if t_idx != -1 and t_idx < Config.MAX_LEN:
                                    jump_token_str = f"[JUMP_{t_idx}]"
                                    
                                    # CHECK: Existiert das Token wirklich?
                                    if jump_token_str in vocab_dict:
                                        ftok_id = [vocab_dict[jump_token_str]]
                                        is_target = True  # NUR HIER IST ES EIN TARGET!
                                        tgt_idx = t_idx
                                    else:
                                        # Fallback auf CONST -> KEIN TARGET
                                        ftok_id = [const_id]
                                        is_target = False
                                else:
                                    # Out of bounds -> CONST -> KEIN TARGET
                                    ftok_id = [const_id]
                                    is_target = False
                            else:
                                # Kein Sprungbefehl -> CONST -> KEIN TARGET
                                ftok_id = [const_id]
                                is_target = False
                            # --- STRICT PAPER LOGIC END ---

                        except:
                            ftok_id = [const_id]
                            is_target = False
                    else:
                        ftok_id = tokenizer(tok, add_special_tokens=False)["input_ids"]
                    
                    if len(final_tokens) + len(ftok_id) >= Config.MAX_LEN - 1: break

                    final_tokens.extend(ftok_id)
                    lbls = [-100] * len(ftok_id)
                    
                    if is_target: 
                        lbls[0] = tgt_idx 
                    
                    final_labels_jtp.extend(lbls)

            # FILTER: Mindestlänge
            if len(final_tokens) < min_func_len:
                continue

            final_tokens.append(sep_id)
            final_labels_jtp.append(-100)
            
            # Padding
            pad_len = Config.MAX_LEN - len(final_tokens)
            if pad_len > 0:
                final_tokens.extend([pad_id] * pad_len)
                final_labels_jtp.extend([-100] * pad_len)
            
            final_tokens = final_tokens[:Config.MAX_LEN]
            final_labels_jtp = final_labels_jtp[:Config.MAX_LEN]

            data_buffer.append({
                "input_ids": torch.tensor(final_tokens, dtype=torch.long),
                "attention_mask": torch.tensor([1 if t != pad_id else 0 for t in final_tokens], dtype=torch.bool),
                "labels_jtp": torch.tensor(final_labels_jtp, dtype=torch.long)
            })

            if len(data_buffer) >= CHUNK_SIZE:
                torch.save(data_buffer, os.path.join(save_dir, f"chunk_{chunk_counter}.pt"))
                data_buffer = []
                chunk_counter += 1

    if data_buffer:
        torch.save(data_buffer, os.path.join(save_dir, f"chunk_{chunk_counter}.pt"))

def run_full_preprocessing():
    logger.info(f"=== START JTRANS PREPROCESSING (STRICT JTP LOGIC) ===")
    
    # --- AUTO-SKIP if data exists ---
    # --- AUTO-SKIP if data exists ---
    train_processed = os.path.join(Config.PROCESSED_DAT_DIR, "train")
    val_processed = os.path.join(Config.PROCESSED_DAT_DIR, "val")
    tokenizer_exists = os.path.exists(Config.TOKENIZER_PATH)
    
    has_train_data = os.path.exists(train_processed) and len(glob.glob(f"{train_processed}/*.pt")) > 0
    
    if tokenizer_exists and has_train_data:
        logger.info(f"FOUND EXISTING DATA in {train_processed}")
        logger.info("Skipping Preprocessing & Tokenizer Training...")
        return

    # Train Tokenizer first
    train_tokenizer()
    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)
    normalizer = AssemblyNormalizer()

    _process_file_list(glob.glob(f"{Config.TRAIN_DIR}/*.txt"), tokenizer, normalizer, "train", save_root=Config.PROCESSED_DAT_DIR)
    _process_file_list(glob.glob(f"{Config.VAL_DIR}/*.txt"), tokenizer, normalizer, "val", save_root=Config.PROCESSED_DAT_DIR)
    logger.info("=== PREPROCESSING DONE ===")