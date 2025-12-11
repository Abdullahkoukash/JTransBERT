import os
import torch
import re
from transformers import BertTokenizerFast
from config import Config
from utils import AssemblyNormalizer
from tqdm import tqdm


REAL_FILE_PATH = "/Users/abdullah/Documents/Master/WS2526/BinAI/binary-BERT/binAI/data/new_raw_data/train/x64-clang-3.5-O0_dasync.so.txt"
Config.TOKENIZER_PATH = "/Users/abdullah/Documents/Master/WS2526/BinAI/binary-BERT/binAI/MLM_JTRANS_OPT/tokenizer"

if not os.path.exists(REAL_FILE_PATH):
    import glob

    files = glob.glob(f"{Config.TRAIN_DIR}/*.txt")
    if files:
        REAL_FILE_PATH = files[0]
        print(f"Standard-Datei gewählt: {REAL_FILE_PATH}")


def run_debug_pipeline():
    print(f"\n{'#' * 60}")
    print(f" PIPELINE INSPECTOR: JTP & MLM ALIGNMENT CHECK")
    print(f"{'#' * 60}\n")

    # 1. Tokenizer laden
    if not os.path.exists(Config.TOKENIZER_PATH):
        print(
            "FEHLER: Tokenizer nicht gefunden. Bitte erst Training starten (kurz laufen lassen)."
        )
        return

    print(f"-> Lade Tokenizer aus {Config.TOKENIZER_PATH}...")
    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)
    normalizer = AssemblyNormalizer()

    # 2. Preprocessing Logik Simulieren (EXAKT wie in preprocess.py)
    print(f"-> Verarbeite Datei: {os.path.basename(REAL_FILE_PATH)}")
    raw_samples = simulate_preprocessing(REAL_FILE_PATH, tokenizer, normalizer)

    print(f"-> Gefundene Funktionen (Samples): {len(raw_samples)}")
    if len(raw_samples) == 0:
        print("Keine gültigen Funktionen gefunden!")
        return

    # 3. Suche ein spannendes Beispiel (mit Jumps)
    target_sample = None
    for s in raw_samples:
        # Wir suchen ein Sample, das JTP Labels hat (nicht nur -100)
        if (s["labels_jtp"] != -100).any():
            target_sample = s
            break

    if target_sample is None:
        print("Warnung: Kein Sample mit Jumps gefunden. Zeige das erste Sample.")
        target_sample = raw_samples[0]

    # 4. Maskierung Simulieren (EXAKT wie in dataset.py)
    print("-> Wende Maskierung an (MLM + JTP)...")
    batch = simulate_masking(target_sample, tokenizer)

    # 5. Visualisierung
    visualize_alignment(batch, tokenizer)


def simulate_preprocessing(file_path, tokenizer, normalizer):
    """
    Kopiert die Logik aus preprocess.py (Pass 1-3), um Rohdaten im Speicher zu tokenisieren.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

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

    processed_data = []

    for func_lines in file_functions:
        # --- PASS 1 ---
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
                        "token_start_idx": -1,
                    }
                    parsed_instrs.append(instr_obj)
                    addr_to_instr[addr] = instr_obj
                except:
                    pass
        if not parsed_instrs:
            continue

        # --- PASS 2 ---
        current_token_idx = 1
        for instr in parsed_instrs:
            if current_token_idx >= Config.MAX_LEN - 1:
                instr["token_start_idx"] = -1
            else:
                instr["token_start_idx"] = current_token_idx

            norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
            current_token_idx += len(
                tokenizer(norm_mnem, add_special_tokens=False)["input_ids"]
            )

            clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
            for tok in clean_op.split():
                if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(
                    r"-?\d+", tok
                ):
                    current_token_idx += 1
                else:
                    current_token_idx += len(
                        tokenizer(tok, add_special_tokens=False)["input_ids"]
                    )

        # --- PASS 3 ---
        final_tokens = [tokenizer.cls_token_id]
        final_labels_jtp = [-100]

        for instr in parsed_instrs:
            if len(final_tokens) >= Config.MAX_LEN - 1:
                break

            # Mnemonic
            norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
            mnem_ids = tokenizer(norm_mnem, add_special_tokens=False)["input_ids"]
            final_tokens.extend(mnem_ids)
            final_labels_jtp.extend([-100] * len(mnem_ids))

            # Operands
            clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
            is_jump_instr = normalizer.is_jump(instr["mnemonic"])

            for tok in clean_op.split():
                ftok_id = []
                is_target = False
                tgt_idx = -1

                if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(
                    r"-?\d+", tok
                ):
                    try:
                        val = int(tok, 16) if "0x" in tok.lower() else int(tok)
                        if is_jump_instr and (val in addr_to_instr):
                            t_idx = addr_to_instr[val]["token_start_idx"]
                            if t_idx != -1 and t_idx < Config.MAX_LEN:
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
                                tokenizer.convert_tokens_to_ids(normalizer.TOK_CONST)
                            ]
                    except:
                        ftok_id = [
                            tokenizer.convert_tokens_to_ids(normalizer.TOK_CONST)
                        ]
                else:
                    ftok_id = tokenizer(tok, add_special_tokens=False)["input_ids"]

                if len(final_tokens) + len(ftok_id) >= Config.MAX_LEN - 1:
                    break

                final_tokens.extend(ftok_id)
                lbls = [-100] * len(ftok_id)
                if is_target:
                    lbls[0] = tgt_idx
                final_labels_jtp.extend(lbls)

        final_tokens.append(tokenizer.sep_token_id)
        final_labels_jtp.append(-100)

        # Padding
        pad_len = Config.MAX_LEN - len(final_tokens)
        if pad_len > 0:
            final_tokens.extend([tokenizer.pad_token_id] * pad_len)
            final_labels_jtp.extend([-100] * pad_len)

        processed_data.append(
            {
                "input_ids": torch.tensor(final_tokens, dtype=torch.long),
                "attention_mask": torch.tensor(
                    [1 if t != tokenizer.pad_token_id else 0 for t in final_tokens],
                    dtype=torch.bool,
                ),
                "labels_jtp": torch.tensor(final_labels_jtp, dtype=torch.long),
            }
        )

    return processed_data


def simulate_masking(item, tokenizer):
    """Wendet die Maskierung an, als ob wir im __getitem__ des Datasets wären (Deterministic=True für Test)"""
    input_ids = item["input_ids"].clone()
    labels_jtp = item["labels_jtp"].clone()

    # --- JTP MASKING (Deterministic -> Alle validen Jumps maskieren) ---
    jtp_indices = labels_jtp != -100

    # Wir holen uns die ID für [LOC]
    norm = AssemblyNormalizer()
    loc_id = tokenizer.convert_tokens_to_ids(norm.TOK_LOC)
    if loc_id == tokenizer.unk_token_id:
        print("ACHTUNG: [LOC] Token nicht im Vokabular! Nutze [UNK].")

    # MASKIEREN: Ersetze das Token im Input mit [LOC]
    input_ids[jtp_indices] = loc_id

    # --- MLM MASKING (Vereinfacht für Demo) ---
    labels_mlm = input_ids.clone()
    # Maskiere einfach mal 5% zufällig zum Testen
    prob_matrix = torch.full(labels_mlm.shape, 0.05)
    special_mask = (input_ids == tokenizer.pad_token_id) | (
        input_ids == loc_id
    )  # LOC nicht maskieren
    prob_matrix.masked_fill_(special_mask, value=0.0)
    masked_indices = torch.bernoulli(prob_matrix).bool()
    labels_mlm[~masked_indices] = -100
    input_ids[masked_indices] = tokenizer.mask_token_id

    return {"input_ids": input_ids, "labels_mlm": labels_mlm, "labels_jtp": labels_jtp}


# def visualize_alignment(item, tokenizer):
#     input_ids = item["input_ids"]
#     labels_jtp = item["labels_jtp"]
#     labels_mlm = item["labels_mlm"]

#     tokens = tokenizer.convert_ids_to_tokens(input_ids)

#     print("\n" + "=" * 110)
#     print(
#         f"{'IDX':<5} | {'INPUT TOKEN':<15} | {'JTP TARGET':<15} | {'TARGET TOKEN (Check)'}"
#     )
#     print("=" * 110)

#     # Wir iterieren durch alle Tokens
#     for idx, (tok, jtp_lbl, mlm_lbl) in enumerate(zip(tokens, labels_jtp, labels_mlm)):
#         if tok == "[PAD]":
#             continue

#         jtp_str = ""
#         check_str = ""
#         row_color = ""

#         # Check JTP
#         if jtp_lbl != -100:
#             target_idx = jtp_lbl.item()
#             jtp_str = f"-> {target_idx}"

#             # VERIFIKATION: Was steht an dieser Adresse wirklich?
#             if target_idx < len(tokens):
#                 target_token = tokens[target_idx]
#                 check_str = f"Points to: '{target_token}' at [{target_idx}]"
#             else:
#                 check_str = "OUT OF BOUNDS ERROR"

#             row_color = " <--- JTP ACTIVE"

#         # Check MLM
#         mlm_str = ""
#         if mlm_lbl != -100:
#             original_token = tokenizer.decode([mlm_lbl])
#             mlm_str = f"(Masked: {original_token})"

#         # Nur Zeilen drucken, die interessant sind (Jumps, Masks oder Instruktions-Starts)
#         # Um Spam zu vermeiden, drucken wir Zeilen mit Action oder jeden 5. Token
#         if jtp_lbl != -100 or mlm_lbl != -100 or idx % 10 == 0:
#             print(
#                 f"{idx:<5} | {tok:<15} {mlm_str} | {jtp_str:<15} | {check_str} {row_color}"
#             )

#     print("=" * 110)
#     print("LEGENDE:")
#     print("1. INPUT TOKEN: Was das Modell sieht (sollte [LOC] sein bei Jumps).")
#     print("2. JTP TARGET: Der Index, den das Modell vorhersagen soll.")
#     print(
#         "3. TARGET TOKEN: Zur Kontrolle - steht an diesem Index wirklich der Beginn einer Instruktion?"
#     )


def visualize_alignment(item, tokenizer):
    input_ids = item["input_ids"]
    labels_jtp = item["labels_jtp"]
    labels_mlm = item["labels_mlm"]

    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    print("\n" + "=" * 110)
    print(
        f"{'IDX':<5} | {'INPUT TOKEN':<15} | {'JTP TARGET':<15} | {'TARGET TOKEN (Check)'}"
    )
    print("=" * 110)

    # Wir iterieren durch alle Tokens
    for idx, (tok, jtp_lbl, mlm_lbl) in enumerate(zip(tokens, labels_jtp, labels_mlm)):
        # WICHTIG: Wir brechen ab, sobald Padding kommt, damit die Konsole nicht vollgespammt wird
        if tok == "[PAD]":
            print(f"{idx:<5} | [PAD] ... (Ende der Funktion)")
            break

        jtp_str = ""
        check_str = ""
        row_marker = ""

        # Check JTP
        if jtp_lbl != -100:
            target_idx = jtp_lbl.item()
            jtp_str = f"-> {target_idx}"

            # VERIFIKATION: Was steht an dieser Adresse wirklich?
            if target_idx < len(tokens):
                target_token = tokens[target_idx]
                check_str = f"Points to: '{target_token}' at [{target_idx}]"
            else:
                check_str = "OUT OF BOUNDS ERROR"

            row_marker = " <--- JTP ACTIVE"

        # Check MLM
        mlm_str = ""
        if mlm_lbl != -100:
            original_token = tokenizer.decode([mlm_lbl])
            mlm_str = f"(Masked: {original_token})"
            if not row_marker:
                row_marker = " <--- MLM"

        # ÄNDERUNG: Wir drucken jetzt JEDE Zeile (kein Filter mehr)
        print(
            f"{idx:<5} | {tok:<15} {mlm_str:<15} | {jtp_str:<15} | {check_str} {row_marker}"
        )

    print("=" * 110)


if __name__ == "__main__":
    run_debug_pipeline()
