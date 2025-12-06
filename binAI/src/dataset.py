import torch
from torch.utils.data import Dataset
import re
import os
from tqdm import tqdm
from .utils import AssemblyNormalizer


class BinaryDataset(Dataset):
    def __init__(self, file_paths, tokenizer, config, deterministic=False):
        self.tokenizer = tokenizer
        self.max_len = config.MAX_LEN

        self.use_jtrans = config.USE_JTRANS
        self.jtp_prob = getattr(config, "JTP_PROB", 0.3) if self.use_jtrans else 0.0

        num_classes = getattr(config, "NUM_JTP_CLASSES", config.MAX_LEN)
        self.normalizer = AssemblyNormalizer(num_jump_classes=num_classes)

        self.deterministic = deterministic

        self.samples = []
        self._index_files(file_paths)

    def _index_files(self, file_paths):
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

    def _empty_batch(self):
        return {
            "input_ids": torch.zeros(self.max_len, dtype=torch.long),
            "attention_mask": torch.zeros(self.max_len, dtype=torch.long),
            "labels_mlm": torch.full((self.max_len,), -100, dtype=torch.long),
            "labels_jtp": torch.full((self.max_len,), -100, dtype=torch.long),
            "func_name": "unknown",
        }

    def __getitem__(self, idx):
        if self.deterministic:
            gen = torch.Generator()
            gen.manual_seed(idx)

            def rand_float():
                return torch.rand(1, generator=gen).item()

            def get_prob_matrix(shape, prob):
                return torch.rand(shape, generator=gen) < prob

        else:

            def rand_float():
                return torch.rand(1).item()

            def get_prob_matrix(shape, prob):
                matrix = torch.full(shape, prob)
                return torch.bernoulli(matrix).bool()

        meta = self.samples[idx]

        try:
            with open(meta["path"], "r", encoding="utf-8", errors="ignore") as f:
                f.seek(meta["offset"])
                content = f.read(meta["length"])
                lines = content.splitlines()
        except:
            return self._empty_batch()

        # PASS 1: Parsing
        addr_to_index = {}
        parsed_lines = []
        valid_idx = 0
        for line in lines:
            if line.startswith("###") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                try:
                    addr = int(parts[0], 16)
                    mnemonic = parts[1].strip()
                    op_str = parts[2] if len(parts) > 2 else ""
                    addr_to_index[addr] = valid_idx
                    parsed_lines.append({"mnemonic": mnemonic, "op_str": op_str})
                    valid_idx += 1
                except:
                    pass
        if not parsed_lines:
            return self._empty_batch()

        # PASS 2: Token Construction
        final_tokens_list = [self.tokenizer.cls_token_id]
        final_jtp_labels = [-100]

        for i, item in enumerate(parsed_lines):
            if len(final_tokens_list) >= self.max_len - 1:
                break

            mnemonic = item["mnemonic"]
            op_str = item["op_str"]

            norm_mnemonic = self.normalizer.normalize_keep_numbers(mnemonic)
            clean_op_str = self.normalizer.normalize_keep_numbers(op_str)
            raw_tokens = clean_op_str.split()

            reconstructed_tokens = [norm_mnemonic]
            line_target_label = -100

            is_jump_inst = self.normalizer.is_jump(mnemonic)

            for tok in raw_tokens:
                is_hex = re.fullmatch(r"-?0x[0-9a-fA-F]+", tok)
                is_num = re.fullmatch(r"-?\d+", tok)
                final_tok = tok

                if is_hex or is_num:
                    try:
                        val = int(tok, 16) if "0x" in tok.lower() else int(tok)

                        if self.use_jtrans and is_jump_inst and (val in addr_to_index):
                            target_idx = addr_to_index[val]

                            # BOUNDARY CHECK
                            if (
                                target_idx < self.normalizer.JUMP_TOKENS.__len__()
                            ):  # oder self.num_jtp_classes
                                final_tok = f"[JUMP_{target_idx}]"

                                if rand_float() < self.jtp_prob:
                                    final_tok = self.normalizer.TOK_LOC
                                    line_target_label = target_idx
                            else:
                                final_tok = self.normalizer.TOK_CONST
                        else:
                            final_tok = self.normalizer.TOK_CONST
                    except:
                        final_tok = self.normalizer.TOK_CONST

                reconstructed_tokens.append(final_tok)

            # Tokenization
            line_text = " ".join(reconstructed_tokens)
            line_ids = self.tokenizer(line_text, add_special_tokens=False)["input_ids"]

            if len(final_tokens_list) + len(line_ids) >= self.max_len - 1:
                break
            final_tokens_list.extend(line_ids)

            # Label Alignment
            curr_labels = [-100] * len(line_ids)
            if line_target_label != -100:
                loc_id = self.tokenizer.convert_tokens_to_ids(self.normalizer.TOK_LOC)
                if loc_id in line_ids:
                    curr_labels[line_ids.index(loc_id)] = line_target_label
                else:
                    curr_labels[0] = line_target_label
            final_jtp_labels.extend(curr_labels)

        # Padding
        final_tokens_list.append(self.tokenizer.sep_token_id)
        final_jtp_labels.append(-100)
        pad_len = self.max_len - len(final_tokens_list)

        input_ids = torch.tensor(
            final_tokens_list + [self.tokenizer.pad_token_id] * pad_len
        )
        attention_mask = torch.tensor([1] * len(final_tokens_list) + [0] * pad_len)
        labels_jtp = torch.tensor(final_jtp_labels + [-100] * pad_len)

        # MLM MASKING
        labels_mlm = input_ids.clone()

        # Mask gen True/False
        masked_indices = get_prob_matrix(labels_mlm.shape, 0.15)

        # Special Tokens
        all_special_ids = torch.tensor(self.tokenizer.all_special_ids)
        special_mask = torch.isin(input_ids, all_special_ids)

        masked_indices.masked_fill_(special_mask, False)

        labels_mlm[~masked_indices] = -100
        input_ids[masked_indices] = self.tokenizer.mask_token_id

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_mlm": labels_mlm,
            "labels_jtp": labels_jtp,
            "func_name": meta["name"],
        }
