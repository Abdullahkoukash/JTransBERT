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
        self.enable_mlm = getattr(config, "ENABLE_MLM", True)
        self.jtp_prob = getattr(config, "JTP_PROB", 0.5)
        self.deterministic = deterministic

        processed_dir = os.path.join(config.PROCESSED_DAT_DIR, mode)
        chunk_files = glob.glob(f"{processed_dir}/*.pt")

        self.samples = []
        if not chunk_files:
            print(f"WARNING: No data found in {processed_dir}!")
        else:
            print(f"Loading Dataset '{mode}' from {len(chunk_files)} Chunks...")
            for cf in chunk_files:
                data = torch.load(cf, map_location="cpu") 
                self.samples.extend(data)

        self.norm = AssemblyNormalizer()
        vocab = tokenizer.get_vocab()
        
        # --- SPEED OPTIMIZATION: BOOLEAN MASK ---
        # We create a mask of vocabulary length.
        # self.is_jump_token[id] is True if id is a Jump-Token.
        # This allows O(1) lookup instead of expensive "torch.isin"
        self.vocab_size = len(tokenizer)
        self.is_jump_token = torch.zeros(self.vocab_size, dtype=torch.bool)
        
        for t in self.norm.JUMP_TOKENS:
            tok_id = vocab.get(t, None)
            if tok_id is not None and tok_id < self.vocab_size:
                self.is_jump_token[tok_id] = True
        
        # Cache [LOC] ID
        if self.norm.TOK_LOC in vocab:
            self.loc_token_id = vocab[self.norm.TOK_LOC]
        else:
            self.loc_token_id = tokenizer.unk_token_id
        
        self.mask_token_id = tokenizer.mask_token_id
        
        # Cache Standard Special Token IDs
        self.pad_token_id = tokenizer.pad_token_id
        self.cls_token_id = tokenizer.cls_token_id
        self.sep_token_id = tokenizer.sep_token_id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        input_ids = item["input_ids"].clone()
        attention_mask = item["attention_mask"].clone().long()
        labels_jtp = item["labels_jtp"].clone() 

        # --- JTP LOGIC ---
        if self.use_jtrans:
            # We rely on strict preprocessing:
            # labels_jtp != -100 is only set where [JUMP_x] actually was.
            
            # --- SAFETY CLAMP (Fix for NaN issue) ---
            # User might change MAX_LEN to 128, but data might have targets > 128.
            # Convert such targets to -100 to avoid IndexErrors or Instability.
            invalid_mask = (labels_jtp >= self.max_len) | (labels_jtp < -100)
            if invalid_mask.any():
                # print(f"DEBUG: Masking {invalid_mask.sum()} invalid JTP labels (idx >= {self.max_len})")
                labels_jtp[invalid_mask] = -100

            jtp_indices = (labels_jtp != -100)
            
            if self.deterministic:
                # Deterministic means: Same masking every time (Seeded), but still 50% probability!
                g = torch.Generator()
                g.manual_seed(int(idx)) # Use sample index as seed
                rand_matrix = torch.rand(input_ids.shape, generator=g)
                
                mask_cond = jtp_indices & (rand_matrix < self.jtp_prob)
                input_ids[mask_cond] = self.loc_token_id
                labels_jtp[jtp_indices & (~mask_cond)] = -100
            else:
                rand_matrix = torch.rand(input_ids.shape)
                mask_cond = jtp_indices & (rand_matrix < self.jtp_prob)
                input_ids[mask_cond] = self.loc_token_id
                labels_jtp[jtp_indices & (~mask_cond)] = -100
        else:
            labels_jtp[:] = -100

        # --- MLM MASKING (OPTIMIZED) ---
        # --- MLM MASKING (OPTIMIZED) ---
        labels_mlm = input_ids.clone()
        
        if self.enable_mlm:
            prob_matrix = torch.full(labels_mlm.shape, 0.15)
            
            # 1. Protect Standard Special Tokens
            special_mask = (input_ids == self.pad_token_id) | \
                           (input_ids == self.cls_token_id) | \
                           (input_ids == self.sep_token_id) | \
                           (input_ids == self.loc_token_id)
            
            # 2. PROTECT JUMP TOKENS (FAST LOOKUP)
            # Use boolean mask for direct lookup
            # input_ids serves as index for the mask
            jump_protection = self.is_jump_token[input_ids]
            special_mask = special_mask | jump_protection
            
            prob_matrix.masked_fill_(special_mask, value=0.0)
    
            if self.deterministic:
                g = torch.Generator()
                g.manual_seed(idx)
                masked_indices = torch.bernoulli(prob_matrix, generator=g).bool()
            else:
                masked_indices = torch.bernoulli(prob_matrix).bool()
    
            labels_mlm[~masked_indices] = -100
            
            # Standard BERT Masking
            indices_replaced = torch.bernoulli(torch.full(labels_mlm.shape, 0.8)).bool() & masked_indices
            input_ids[indices_replaced] = self.mask_token_id
            
            indices_random = torch.bernoulli(torch.full(labels_mlm.shape, 0.5)).bool() & masked_indices & ~indices_replaced
            random_words = torch.randint(len(self.tokenizer), labels_mlm.shape, dtype=torch.long)
            input_ids[indices_random] = random_words[indices_random]
        else:
            # If MLM is disabled: No masking, labels set to -100
            labels_mlm[:] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_mlm": labels_mlm,
            "labels_jtp": labels_jtp
        }