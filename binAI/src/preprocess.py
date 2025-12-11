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
CHUNK_SIZE = 1000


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
                    with open(
                        file_path, "r", encoding="utf-8", errors="ignore"
                    ) as infile:
                        for line in infile:
                            parts = line.strip().split("\t")
                            if len(parts) >= 3:
                                raw = parts[1] + " " + parts[2]
                                clean = normalizer.normalize_for_tokenizer_training(raw)
                                f.write(clean + "\n")
                except:
                    continue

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

        # Convert to Fast Tokenizer
        fast_tokenizer = BertTokenizerFast(
            vocab_file=os.path.join(Config.TOKENIZER_PATH, "vocab.txt"),
            do_lower_case=True,
            unk_token="[UNK]",
            sep_token="[SEP]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            mask_token="[MASK]",
            clean_text=True,
            tokenize_chinese_chars=False,
        )
        fast_tokenizer.add_special_tokens(
            {"additional_special_tokens": normalizer.ALL_SPECIAL_TOKENS}
        )
        fast_tokenizer.save_pretrained(Config.TOKENIZER_PATH)
        logger.info(f"Tokenizer gespeichert: {Config.TOKENIZER_PATH}")

    finally:
        if os.path.exists(corpus_file):
            os.remove(corpus_file)


def _process_file_list(file_paths, tokenizer, normalizer, output_name):
    save_dir = os.path.join(Config.OUTPUT_DIR, "processed", output_name)
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    data_buffer = []
    chunk_counter = 0

    logger.info(f"Processing {output_name} -> {save_dir}")

    for fp in tqdm(file_paths, desc=f"Proc {output_name}"):
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except:
            continue

        lines = content.splitlines()
        current_func_lines = []
        in_func = False
        file_functions = []

        # Split into Functions
        for line in lines:
            if line.startswith("### FUNC:"):
                in_func = True
                current_func_lines = []
            elif line.startswith("### ENDFUNC"):
                in_func = False
                if current_func_lines:
                    file_functions.append(current_func_lines)
            elif in_func:
                current_func_lines.append(line)

        for func_lines in file_functions:
            # === PASS 1: Parse instructions & Map Address to Object ===
            parsed_instrs = []
            addr_to_instr = {}

            for line in func_lines:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    try:
                        addr = int(parts[0], 16)
                        instr_obj = {
                            "addr": addr,
                            "mnemonic": parts[1].strip(),
                            "op_str": parts[2] if len(parts) > 2 else "",
                            "token_start_idx": -1,  # Will be calculated
                        }
                        parsed_instrs.append(instr_obj)
                        addr_to_instr[addr] = instr_obj
                    except:
                        pass

            if not parsed_instrs:
                continue

            # === PASS 2: Calculate Token Positions (Simulation) ===
            current_token_idx = 1  # Start at 1 because of [CLS]

            for instr in parsed_instrs:
                if current_token_idx >= Config.MAX_LEN - 1:
                    instr["token_start_idx"] = -1  # Out of bounds
                else:
                    instr["token_start_idx"] = current_token_idx

                # Count Mnemonic Tokens
                norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
                ids_mnem = tokenizer(norm_mnem, add_special_tokens=False)["input_ids"]
                current_token_idx += len(ids_mnem)

                # Count Operand Tokens
                clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
                # Simple logic: If it looks like a number/hex, it becomes 1 token ([CONST] or [JUMP_ID])
                # otherwise normal tokenization
                for tok in clean_op.split():
                    if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(
                        r"-?\d+", tok
                    ):
                        current_token_idx += 1
                    else:
                        ids_op = tokenizer(tok, add_special_tokens=False)["input_ids"]
                        current_token_idx += len(ids_op)

            # === PASS 3: Generate Final Tokens & Labels ===
            final_tokens = [tokenizer.cls_token_id]
            final_labels_jtp = [-100]  # -100 = Ignore

            for instr in parsed_instrs:
                if len(final_tokens) >= Config.MAX_LEN - 1:
                    break

                # 1. Mnemonic
                norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
                mnem_ids = tokenizer(norm_mnem, add_special_tokens=False)["input_ids"]
                final_tokens.extend(mnem_ids)
                final_labels_jtp.extend([-100] * len(mnem_ids))

                # 2. Operands
                clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
                is_jump_instr = normalizer.is_jump(instr["mnemonic"])

                for tok in clean_op.split():
                    ftok_id = []
                    is_target = False
                    tgt_idx = -1

                    # Check for Address/Number
                    if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(
                        r"-?\d+", tok
                    ):
                        try:
                            val = int(tok, 16) if "0x" in tok.lower() else int(tok)

                            # JTRANS LOGIC: If Jump & Target is known -> Label = Token Index
                            if is_jump_instr and (val in addr_to_instr):
                                target_obj = addr_to_instr[val]
                                t_idx = target_obj["token_start_idx"]

                                if t_idx != -1 and t_idx < Config.MAX_LEN:
                                    # Input is CONST/LOC (masked later in dataset), Label is INDEX
                                    ftok_id = [
                                        tokenizer.convert_tokens_to_ids(
                                            normalizer.TOK_CONST
                                        )
                                    ]
                                    is_target = True
                                    tgt_idx = t_idx
                                else:
                                    ftok_id = [
                                        tokenizer.convert_tokens_to_ids(
                                            normalizer.TOK_CONST
                                        )
                                    ]
                            else:
                                ftok_id = [
                                    tokenizer.convert_tokens_to_ids(
                                        normalizer.TOK_CONST
                                    )
                                ]
                        except:
                            ftok_id = [
                                tokenizer.convert_tokens_to_ids(normalizer.TOK_CONST)
                            ]
                    else:
                        # Normal text
                        ftok_id = tokenizer(tok, add_special_tokens=False)["input_ids"]

                    if len(final_tokens) + len(ftok_id) >= Config.MAX_LEN - 1:
                        break

                    final_tokens.extend(ftok_id)

                    # Labels creation
                    lbls = [-100] * len(ftok_id)
                    if is_target:
                        lbls[0] = tgt_idx  # The label is the token index!
                    final_labels_jtp.extend(lbls)

            # Padding
            final_tokens.append(tokenizer.sep_token_id)
            final_labels_jtp.append(-100)

            pad_len = Config.MAX_LEN - len(final_tokens)
            if pad_len > 0:
                final_tokens.extend([tokenizer.pad_token_id] * pad_len)
                final_labels_jtp.extend([-100] * pad_len)
            else:
                final_tokens = final_tokens[: Config.MAX_LEN]
                final_labels_jtp = final_labels_jtp[: Config.MAX_LEN]

            data_buffer.append(
                {
                    "input_ids": torch.tensor(final_tokens, dtype=torch.long),
                    "attention_mask": torch.tensor(
                        [1 if t != tokenizer.pad_token_id else 0 for t in final_tokens],
                        dtype=torch.bool,
                    ),
                    "labels_jtp": torch.tensor(final_labels_jtp, dtype=torch.long),
                }
            )

            if len(data_buffer) >= CHUNK_SIZE:
                torch.save(
                    data_buffer, os.path.join(save_dir, f"chunk_{chunk_counter}.pt")
                )
                data_buffer = []
                chunk_counter += 1

    if data_buffer:
        torch.save(data_buffer, os.path.join(save_dir, f"chunk_{chunk_counter}.pt"))


def run_full_preprocessing():
    logger.info("=== START JTRANS PREPROCESSING ===")
    train_tokenizer()
    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)
    normalizer = AssemblyNormalizer()  # Config loaded internally

    _process_file_list(
        glob.glob(f"{Config.TRAIN_DIR}/*.txt"), tokenizer, normalizer, "train"
    )
    _process_file_list(
        glob.glob(f"{Config.VAL_DIR}/*.txt"), tokenizer, normalizer, "val"
    )
    logger.info("=== PREPROCESSING DONE ===")
