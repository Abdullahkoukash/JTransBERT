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
        self.jtp_prob = getattr(config, "JTP_PROB", 0.5)
        self.deterministic = deterministic

        processed_dir = os.path.join(config.OUTPUT_DIR, "processed", mode)
        chunk_files = glob.glob(f"{processed_dir}/*.pt")

        self.samples = []
        if not chunk_files:
            print(f"WARNUNG: Keine Daten in {processed_dir}!")
        else:
            print(f"Lade Dataset '{mode}' aus {len(chunk_files)} Chunks...")
            for cf in chunk_files:
                # Load to CPU RAM to save VRAM
                data = torch.load(cf, map_location="cpu")
                self.samples.extend(data)

        self.norm = AssemblyNormalizer()

        # Get IDs for special tokens
        if self.norm.TOK_LOC in tokenizer.vocab:
            self.loc_token_id = tokenizer.convert_tokens_to_ids(self.norm.TOK_LOC)
        else:
            self.loc_token_id = tokenizer.unk_token_id

        self.mask_token_id = tokenizer.mask_token_id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        input_ids = item["input_ids"].clone()
        attention_mask = item["attention_mask"].clone().long()
        labels_jtp = item["labels_jtp"].clone()
        # labels_jtp enthält jetzt Token-Indizes (z.B. 45) oder -100

        # --- JTRANS LOGIC ---
        if self.use_jtrans:
            # Finde alle Positionen, wo ein Jump Target vorhergesagt werden soll
            jtp_indices = labels_jtp != -100

            if self.deterministic:
                # Im Val-Modus: Maskiere alle Jumps mit [LOC]
                input_ids[jtp_indices] = self.loc_token_id
            else:
                # Im Train-Modus: Wahrscheinlichkeit anwenden
                rand_matrix = torch.rand(input_ids.shape)
                mask_cond = jtp_indices & (rand_matrix < self.jtp_prob)

                # Input -> [LOC]
                input_ids[mask_cond] = self.loc_token_id

                # Labels, die nicht maskiert wurden, ignorieren wir (-100)
                # (Wir trainieren nur an den Stellen, wo wir auch maskiert haben)
                labels_jtp[jtp_indices & (~mask_cond)] = -100
        else:
            labels_jtp[:] = -100

        # --- MLM MASKING ---
        labels_mlm = input_ids.clone()
        prob_matrix = torch.full(labels_mlm.shape, 0.15)

        # Special Tokens nicht maskieren
        special_mask = (
            (input_ids == self.tokenizer.pad_token_id)
            | (input_ids == self.tokenizer.cls_token_id)
            | (input_ids == self.tokenizer.sep_token_id)
            | (input_ids == self.loc_token_id)
        )  # [LOC] nicht nochmal maskieren

        prob_matrix.masked_fill_(special_mask, value=0.0)

        if self.deterministic:
            g = torch.Generator()
            g.manual_seed(idx)
            masked_indices = torch.bernoulli(prob_matrix, generator=g).bool()
        else:
            masked_indices = torch.bernoulli(prob_matrix).bool()

        labels_mlm[~masked_indices] = -100

        # 80% -> [MASK]
        indices_replaced = (
            torch.bernoulli(torch.full(labels_mlm.shape, 0.8)).bool() & masked_indices
        )
        input_ids[indices_replaced] = self.mask_token_id

        # 10% -> Random
        indices_random = (
            torch.bernoulli(torch.full(labels_mlm.shape, 0.5)).bool()
            & masked_indices
            & ~indices_replaced
        )
        random_words = torch.randint(
            len(self.tokenizer), labels_mlm.shape, dtype=torch.long
        )
        input_ids[indices_random] = random_words[indices_random]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_mlm": labels_mlm,
            "labels_jtp": labels_jtp,
        }
