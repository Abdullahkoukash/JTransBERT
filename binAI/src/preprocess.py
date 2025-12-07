# src/preprocess.py
import os
import re
import glob
import torch
import shutil
from tqdm import tqdm
from transformers import BertTokenizerFast
from tokenizers import BertWordPieceTokenizer
from .utils import AssemblyNormalizer
from .utils import setup_logger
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

        logger.info("Trainiere WordPiece Tokenizer (Rust Basis)...")
        tokenizer = BertWordPieceTokenizer(clean_text=True, lowercase=True)
        tokenizer.train(
            files=[corpus_file],
            vocab_size=Config.VOCAB_SIZE,
            min_frequency=2,
            special_tokens=normalizer.ALL_SPECIAL_TOKENS,
        )

        logger.info(
            "Konvertiere zu Transformers Tokenizer und registriere Special Tokens..."
        )
        os.makedirs(Config.TOKENIZER_PATH, exist_ok=True)
        tokenizer.save_model(Config.TOKENIZER_PATH)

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

        logger.info(
            f"Tokenizer mit Special Tokens gespeichert in {Config.TOKENIZER_PATH}"
        )

    finally:
        if os.path.exists(corpus_file):
            os.remove(corpus_file)


def _process_file_list(file_paths, tokenizer, normalizer, output_name):
    save_dir = os.path.join(Config.OUTPUT_DIR, "processed", output_name)

    if os.path.exists(save_dir) and len(glob.glob(f"{save_dir}/*.pt")) > 0:
        logger.info(
            f"[Preprocess] Daten für '{output_name}' sind bereits in {save_dir}. Überspringe..."
        )
        return

    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    data_buffer = []
    chunk_counter = 0

    logger.info(
        f"[Preprocess] Konvertiere {output_name} -> {save_dir} ({len(file_paths)} Dateien)"
    )

    for fp in tqdm(file_paths, desc=f"Processing {output_name}"):
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except:
            continue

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
                if current_func_lines:
                    file_functions.append(current_func_lines)
            elif in_func:
                current_func_lines.append(line)

        for func_lines in file_functions:
            # PASS 1: Adressen mappen
            addr_to_index = {}
            parsed_lines = []
            valid_idx = 0
            for line in func_lines:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    try:
                        addr = int(parts[0], 16)
                        parsed_lines.append(
                            {
                                "mnemonic": parts[1].strip(),
                                "op_str": parts[2] if len(parts) > 2 else "",
                            }
                        )
                        addr_to_index[addr] = valid_idx
                        valid_idx += 1
                    except:
                        pass

            if not parsed_lines:
                continue

            # PASS 2: Tokenize
            final_tokens = [tokenizer.cls_token_id]
            final_labels = [-100]

            for item in parsed_lines:
                if len(final_tokens) >= Config.MAX_LEN - 1:
                    break

                norm_mnem = normalizer.normalize_keep_numbers(item["mnemonic"])
                mnem_ids = tokenizer(norm_mnem, add_special_tokens=False)["input_ids"]
                final_tokens.extend(mnem_ids)
                final_labels.extend([-100] * len(mnem_ids))

                clean_op = normalizer.normalize_keep_numbers(item["op_str"])
                raw_tokens = clean_op.split()
                is_jump = normalizer.is_jump(item["mnemonic"])

                for tok in raw_tokens:
                    ftok = tok
                    is_target = False
                    tgt_idx = -1

                    if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(
                        r"-?\d+", tok
                    ):
                        try:
                            val = int(tok, 16) if "0x" in tok.lower() else int(tok)

                            if is_jump and (val in addr_to_index):
                                idx = addr_to_index[val]
                                if idx < len(normalizer.JUMP_TOKENS):
                                    ftok = f"[JUMP_{idx}]"
                                    is_target = True
                                    tgt_idx = idx
                                else:
                                    ftok = normalizer.TOK_CONST
                            else:
                                ftok = normalizer.TOK_CONST
                        except:
                            ftok = normalizer.TOK_CONST

                    ids = tokenizer(ftok, add_special_tokens=False)["input_ids"]
                    if len(final_tokens) + len(ids) >= Config.MAX_LEN - 1:
                        break
                    final_tokens.extend(ids)

                    lbls = [-100] * len(ids)
                    if is_target:
                        lbls[0] = tgt_idx
                    final_labels.extend(lbls)

            final_tokens.append(tokenizer.sep_token_id)
            final_labels.append(-100)

            pad = Config.MAX_LEN - len(final_tokens)
            if pad < 0:
                pad = 0
                final_tokens = final_tokens[: Config.MAX_LEN]
                final_labels = final_labels[: Config.MAX_LEN]

            data_buffer.append(
                {
                    "input_ids": torch.tensor(
                        final_tokens + [tokenizer.pad_token_id] * pad, dtype=torch.long
                    ),
                    "attention_mask": torch.tensor(
                        [1] * len(final_tokens) + [0] * pad, dtype=torch.bool
                    ),
                    "labels_jtp": torch.tensor(
                        final_labels + [-100] * pad, dtype=torch.long
                    ),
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
    logger.info("=== START AUTOMATIC PREPROCESSING ===")

    train_tokenizer()

    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)
    num_classes = getattr(Config, "NUM_JTP_CLASSES", Config.MAX_LEN)
    normalizer = AssemblyNormalizer(num_jump_classes=num_classes)

    # Train
    train_files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
    _process_file_list(train_files, tokenizer, normalizer, "train")

    # Val
    val_files = glob.glob(f"{Config.VAL_DIR}/*.txt")
    _process_file_list(val_files, tokenizer, normalizer, "val")

    # Optional Test
    # test_dir = f"{Config.DATA_DIR}/test"
    # test_files = glob.glob(f"{test_dir}/*.txt")
    # if test_files:
    #     _process_file_list(test_files, tokenizer, normalizer, "test")

    logger.info("=== PREPROCESSING DONE ===")
