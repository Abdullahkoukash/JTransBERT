# src/dataset.py
import torch
from torch.utils.data import Dataset
import glob
import os
from .utils import AssemblyNormalizer


class BinaryDataset(Dataset):
    def __init__(self, tokenizer, config, mode="train", deterministic=False):
        self.tokenizer = tokenizer
        self.max_len = config.MAX_LEN
        self.use_jtrans = config.USE_JTRANS
        self.jtp_prob = getattr(config, "JTP_PROB", 0.3) if self.use_jtrans else 0.0
        self.deterministic = deterministic

        processed_dir = os.path.join(config.OUTPUT_DIR, "processed", mode)
        chunk_files = glob.glob(f"{processed_dir}/*.pt")

        if not chunk_files:
            print(f"WARNUNG: Keine Daten in {processed_dir}!")
            self.samples = []
        else:
            self.samples = []
            print(f"load Dataset '{mode}' from {processed_dir}...")
            for cf in chunk_files:
                try:
                    data = torch.load(cf, weights_only=True)
                except:
                    data = torch.load(cf)
                self.samples.extend(data)

        self.all_special_ids = torch.tensor(tokenizer.all_special_ids, dtype=torch.long)

        self.norm = AssemblyNormalizer(
            num_jump_classes=getattr(config, "NUM_JTP_CLASSES", config.MAX_LEN)
        )

        if self.norm.TOK_LOC in tokenizer.vocab:
            self.loc_token_id = tokenizer.convert_tokens_to_ids(self.norm.TOK_LOC)
        else:
            self.loc_token_id = tokenizer.unk_token_id

        self.jump_ids_to_revert = torch.tensor(
            [tokenizer.convert_tokens_to_ids(t) for t in self.norm.JUMP_TOKENS],
            dtype=torch.long,
        )
        self.const_token_id = tokenizer.convert_tokens_to_ids(self.norm.TOK_CONST)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        input_ids = item["input_ids"].clone()
        attention_mask = item["attention_mask"].clone().long()
        labels_jtp = item["labels_jtp"].clone()

        # (USE_JTRANS=False)
        if not self.use_jtrans:
            is_jump_id = torch.isin(input_ids, self.jump_ids_to_revert)

            if is_jump_id.any():
                input_ids[is_jump_id] = self.const_token_id

            labels_jtp[:] = -100

        #  USE_JTRANS=True)
        if self.use_jtrans:
            if self.deterministic:
                jtp_indices = labels_jtp != -100
                input_ids[jtp_indices] = self.loc_token_id
            else:
                jtp_indices = labels_jtp != -100
                rand_matrix = torch.rand(input_ids.shape)

                mask_cond = jtp_indices & (rand_matrix < self.jtp_prob)
                input_ids[mask_cond] = self.loc_token_id

                labels_jtp[jtp_indices & (~mask_cond)] = -100

        # MLM MASKING
        labels_mlm = input_ids.clone()
        prob_matrix = torch.full(labels_mlm.shape, 0.15)

        special_mask = torch.isin(input_ids, self.all_special_ids)
        prob_matrix.masked_fill_(special_mask, value=0.0)

        if self.deterministic:
            g = torch.Generator()
            g.manual_seed(idx)
            masked_indices = torch.bernoulli(prob_matrix, generator=g).bool()
        else:
            masked_indices = torch.bernoulli(prob_matrix).bool()

        labels_mlm[~masked_indices] = -100

        # 80% [MASK]
        indices_replaced = (
            torch.bernoulli(torch.full(labels_mlm.shape, 0.8)).bool() & masked_indices
        )
        input_ids[indices_replaced] = self.tokenizer.mask_token_id

        # 10% Random Token
        indices_random = (
            torch.bernoulli(torch.full(labels_mlm.shape, 0.5)).bool()
            & masked_indices
            & ~indices_replaced
        )
        random_words = torch.randint(
            len(self.tokenizer), labels_mlm.shape, dtype=torch.long
        )
        input_ids[indices_random] = random_words[indices_random]

        # 10% Original -> no change

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_mlm": labels_mlm,
            "labels_jtp": labels_jtp,
        }
