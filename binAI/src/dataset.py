import torch
from torch.utils.data import Dataset
import re
import os
from tqdm import tqdm
from utils import AssemblyNormalizer


class BinaryDataset(Dataset):
    def __init__(self, file_paths, tokenizer, config):
        self.tokenizer = tokenizer
        self.max_len = config.MAX_LEN

        # JTrans Konfiguration
        self.use_jtrans = config.USE_JTRANS
        self.jump_range = config.JUMP_RANGE
        self.num_jtp_classes = config.NUM_JTP_CLASSES

        self.normalizer = AssemblyNormalizer()

        # Indexierung: Scannt Dateien nach Funktions-Markern
        self.samples = []
        self._index_files(file_paths)

    def _index_files(self, file_paths):
        """
        Erstellt einen Index (Pfad, Offset, Länge) für jede Funktion in den Textdateien.
        """
        # Wir nutzen tqdm nur wenn es viele Dateien sind, um Log nicht zu fluten
        iterator = (
            tqdm(file_paths, desc="Indexing", leave=False)
            if len(file_paths) > 100
            else file_paths
        )

        for fp in iterator:
            if not os.path.exists(fp):
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    while True:
                        start_pos = f.tell()
                        line = f.readline()
                        if not line:
                            break

                        if line.startswith("### FUNC:"):
                            func_name = line.strip().split("FUNC: ")[1]
                            while True:
                                curr_pos = f.tell()
                                sub_line = f.readline()
                                if not sub_line or sub_line.startswith("### ENDFUNC"):
                                    length = curr_pos - start_pos
                                    self.samples.append(
                                        {
                                            "path": fp,
                                            "offset": start_pos,
                                            "length": length,
                                            "name": func_name,
                                        }
                                    )
                                    break
            except:
                continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        meta = self.samples[idx]
        raw_lines = []
        addr_map = {}
        valid_idx = 0

        # 1. Datei-Ausschnitt lesen (Funktion laden)
        try:
            with open(meta["path"], "r", encoding="utf-8", errors="ignore") as f:
                f.seek(meta["offset"])
                content = f.read(meta["length"])
                lines = content.splitlines()
        except:
            return self._empty_batch()

        # 2. Raw Parsing
        for line in lines:
            if line.startswith("###"):
                continue
            if not line.strip():
                continue

            parts = line.strip().split("\t")
            if len(parts) >= 2:
                try:
                    addr = int(parts[0], 16)
                    mnemonic = parts[1]
                    op_str = parts[2] if len(parts) > 2 else ""

                    raw_lines.append({"mnemonic": mnemonic, "op_str": op_str})
                    # Mapping: Adresse -> Zeilenindex (für JTrans)
                    if self.use_jtrans:
                        addr_map[addr] = valid_idx
                    valid_idx += 1
                except:
                    pass

        if not raw_lines:
            return self._empty_batch()

        # 3. Preprocessing & Label-Berechnung pro Zeile
        preprocessed_lines = []  # Speichert (Text, Label) Tupel

        for i, line in enumerate(raw_lines):
            norm_str = self.normalizer.normalize(line["mnemonic"], line["op_str"])
            label = -100  # Default: Ignore

            if self.use_jtrans:
                hex_match = re.search(r"(0x[0-9a-fA-F]+)", line["op_str"])
                if hex_match:
                    target_str = hex_match.group(1)
                    try:
                        target_addr = int(target_str, 16)
                        # Maskierung für BERT Input
                        norm_str = norm_str.replace("const", "[LOC]")

                        # Distanz berechnen
                        if target_addr in addr_map:
                            dist = addr_map[target_addr] - i
                            if abs(dist) <= self.jump_range:
                                label = dist + self.jump_range + 1
                            else:
                                label = self.num_jtp_classes - 1  # Out of Range
                        else:
                            label = self.num_jtp_classes - 1  # External Jump
                    except:
                        pass

            preprocessed_lines.append((norm_str, label))

        # 4. Tokenization mit ALIGNMENT (Der wichtige Fix!)
        all_input_ids = [self.tokenizer.cls_token_id]
        all_jtp_labels = [-100]  # CLS wird ignoriert

        for text, line_label in preprocessed_lines:
            # Zeile tokenisieren (ohne Special Tokens)
            line_tokens = self.tokenizer(text, add_special_tokens=False)["input_ids"]

            # Abbruch, wenn Max Length erreicht (minus 1 für SEP)
            if len(all_input_ids) + len(line_tokens) >= self.max_len - 1:
                break

            all_input_ids.extend(line_tokens)

            # Alignment:
            # Das Label gehört zum ERSTEN Token der Instruktion (dem Mnemonic)
            # Alle weiteren Tokens (Operanden) bekommen -100
            labels_for_this_line = [line_label] + [-100] * (len(line_tokens) - 1)
            all_jtp_labels.extend(labels_for_this_line)

        # SEP Token am Ende
        all_input_ids.append(self.tokenizer.sep_token_id)
        all_jtp_labels.append(-100)

        # Padding auf exakt 512
        pad_len = self.max_len - len(all_input_ids)

        input_ids = torch.tensor(
            all_input_ids + [self.tokenizer.pad_token_id] * pad_len
        )
        attention_mask = torch.tensor([1] * len(all_input_ids) + [0] * pad_len)
        jtp_tensor = torch.tensor(all_jtp_labels + [-100] * pad_len)

        # 5. MLM Masking (Standard)
        labels_mlm = input_ids.clone()
        prob_matrix = torch.full(labels_mlm.shape, 0.15)
        special_mask = (
            (input_ids == self.tokenizer.pad_token_id)
            | (input_ids == self.tokenizer.cls_token_id)
            | (input_ids == self.tokenizer.sep_token_id)
        )
        prob_matrix.masked_fill_(special_mask, value=0.0)
        masked_indices = torch.bernoulli(prob_matrix).bool()
        labels_mlm[~masked_indices] = -100
        input_ids[masked_indices] = self.tokenizer.mask_token_id

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_mlm": labels_mlm,
            "labels_jtp": jtp_tensor,
            "func_name": meta["name"],
        }

    def _empty_batch(self):
        return {
            "input_ids": torch.zeros(self.max_len, dtype=torch.long),
            "attention_mask": torch.zeros(self.max_len, dtype=torch.long),
            "labels_mlm": torch.full((self.max_len,), -100, dtype=torch.long),
            "labels_jtp": torch.full((self.max_len,), -100, dtype=torch.long),
            "func_name": "unknown",
        }
