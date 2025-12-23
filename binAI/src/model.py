import torch
import torch.nn as nn
from transformers import BertConfig, BertForMaskedLM
from transformers.models.bert.modeling_bert import BertEmbeddings
import os

class JTransEmbeddings(BertEmbeddings):
    def __init__(self, config, pos_to_jie_map_tensor):
        super().__init__(config)
        # pos_to_jie_map_tensor: Mapping Position -> Jump Token ID (or -1)
        self.register_buffer("pos_to_jie_map", pos_to_jie_map_tensor)

    def forward(
        self,
        input_ids=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        past_key_values_length=0,
    ):
        # 1. Standard Word Embeddings
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        
        # 2. Standard Position Embeddings (Get base embeddings first)
        if position_ids is None:
            if input_ids is not None:
                # Create the position ids from the input token ids.
                seq_length = input_ids.shape[1]
                position_ids = torch.arange(past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=input_ids.device)
                position_ids = position_ids.unsqueeze(0).expand(input_ids.shape[:2])
            else:
                seq_length = inputs_embeds.shape[1]
                position_ids = torch.arange(past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=inputs_embeds.device)
                position_ids = position_ids.unsqueeze(0).expand(inputs_embeds.shape[:2])

            if hasattr(self, "position_ids") and self.position_ids is not None:
                 # Note: This is a hack because the original BertEmbeddings implementation can rely on self.position_ids 
                 # but we want to be safe. Typically self.create_position_ids_... is enough.
                 pass

        # Get base position embeddings (standard lookup)
        # We need to compute them ourselves or call super part-way, but super().forward sums everything.
        # So we better compute position_embeddings manually here to modify them.
        
        position_embeddings = self.position_embeddings(position_ids)
        
        # --- JTRANS WEIGHT TYING LOGIC START ---
        # "the source token’s embedding (JUMP_X) is used as the positional encoding of the target token (P_X)"
        
        # We need to find which positions in the sequence allow for this replacement.
        # self.pos_to_jie_map maps Position Index -> Jump Token ID.
        
        # Only valid for positions < MAX_LEN.
        # 'position_ids' contains the positions for the current batch.
        
        # Check valid range for lookups
        valid_pos_mask = (position_ids < self.pos_to_jie_map.size(0)) & (position_ids >= 0)
        
        # Retrieve the Jump Token ID for each position in the batch
        # Initialize with -1 (meaning no Jump Token for this position)
        mapped_jump_token_ids = torch.full_like(position_ids, -1)
        
        mapped_jump_token_ids[valid_pos_mask] = self.pos_to_jie_map[position_ids[valid_pos_mask]]
        
        # Where do we actually have a mapped Jump Token?
        replace_mask = mapped_jump_token_ids != -1
        
        if replace_mask.any():
            # Fetch the WORD embeddings of those Jump Tokens
            # These are the "source embeddings"
            jump_token_embeds = self.word_embeddings(mapped_jump_token_ids[replace_mask])
            
            # OPTIMIZATION: Use torch.where instead of in-place assignment 
            # In-place ops like `pos[mask] = val` break torch.compile graphs and can cause Autograd errors.
            # Convert flattened/masked updates back to tensor shape or use where.
            
            # Since jump_token_embeds is flattened, we need to handle this carefully.
            # Best approach: Create a full tensor of replacements first.
            
            full_jump_embeds = self.word_embeddings(torch.clamp(mapped_jump_token_ids, min=0)) # Clamp -1 to 0 just for lookup safety
            # Now use torch.where to mix them
            # expand replace_mask for broadcasting: (Batch, Seq) -> (Batch, Seq, Hidden)
            replace_mask_expanded = replace_mask.unsqueeze(-1).expand_as(position_embeddings)
            
            position_embeddings = torch.where(replace_mask_expanded, full_jump_embeds, position_embeddings)
            
        # --- JTRANS WEIGHT TYING LOGIC END ---

        # 3. Token Type Embeddings
        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                buffered_token_type_ids = self.token_type_ids[:, :seq_length]
                buffered_token_type_ids_expanded = buffered_token_type_ids.expand(input_ids.shape[0], seq_length)
                token_type_ids = buffered_token_type_ids_expanded
            else:
                token_type_ids = torch.zeros(input_ids.size(), dtype=torch.long, device=self.position_embeddings.weight.device)

        token_type_embeddings = self.token_type_embeddings(token_type_ids)

        # 4. Sum and Norm
        embeddings = inputs_embeds + position_embeddings + token_type_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class JTransBERT(nn.Module):
    def __init__(self, config_obj, tokenizer=None):
        super().__init__()
        self.use_jtrans = config_obj.USE_JTRANS
        self.enable_mlm = getattr(config_obj, "ENABLE_MLM", True)
        
        # Loss Weights form Config
        self.loss_weight_mlm = getattr(config_obj, "LOSS_WEIGHT_MLM", 1.0)
        self.loss_weight_jtp = getattr(config_obj, "LOSS_WEIGHT_JTP", 1.0)


        real_vocab_size = config_obj.VOCAB_SIZE
        if tokenizer is not None:
            real_vocab_size = len(tokenizer)
            if real_vocab_size != config_obj.VOCAB_SIZE:
                print(f"[Model] Adjusting Vocab Size: {config_obj.VOCAB_SIZE} -> {real_vocab_size}")

        self.bert_config = BertConfig(
            vocab_size=real_vocab_size,
            hidden_size=config_obj.HIDDEN_SIZE,
            num_hidden_layers=config_obj.NUM_LAYERS,
            num_attention_heads=config_obj.NUM_HEADS,
            max_position_embeddings=config_obj.MAX_LEN,
        )

        self.bert_mlm = BertForMaskedLM(self.bert_config)

        if self.use_jtrans and tokenizer is not None:
            # New Mapping: Position Index -> Jump Token ID
            # Default to -1
            pos_to_jie_map = torch.full((config_obj.MAX_LEN,), -1, dtype=torch.long)
            vocab = tokenizer.get_vocab()
            
            count_jumps = 0
            for i in range(config_obj.NUM_JTP_CLASSES):
                if i >= config_obj.MAX_LEN: break
                
                token_str = f"[JUMP_{i}]"
                if token_str in vocab:
                    # If this token exists, map Position 'i' to its Token ID
                    pos_to_jie_map[i] = vocab[token_str]
                    count_jumps += 1
            
            self.bert_mlm.bert.embeddings = JTransEmbeddings(self.bert_config, pos_to_jie_map)
            print(f"[Model] JTrans Embeddings Active. Mapped {count_jumps} jump tokens.")

        if self.use_jtrans:
            self.jtp_head = nn.Sequential(
                nn.Linear(config_obj.HIDDEN_SIZE, config_obj.HIDDEN_SIZE),
                nn.GELU(),
                nn.LayerNorm(config_obj.HIDDEN_SIZE), 
                nn.Linear(config_obj.HIDDEN_SIZE, config_obj.NUM_JTP_CLASSES),
            )
            # --- JTP INIT ---
            self.jtp_head.apply(self._init_weights)

    def forward(self, input_ids, attention_mask, labels_mlm=None, labels_jtp=None):
        outputs = self.bert_mlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels_mlm,
            output_hidden_states=True,
        )

        jtp_loss = torch.tensor(0.0, device=input_ids.device)
        jtp_logits = None

        if self.use_jtrans:
            last_hidden_state = outputs.hidden_states[-1]
            jtp_logits = self.jtp_head(last_hidden_state)

            # --- FIX: Avoid NaN if no valid labels in batch ---
            if labels_jtp is not None:
                valid_jtp_mask = labels_jtp != -100
                if valid_jtp_mask.any():
                    loss_fct = nn.CrossEntropyLoss()
                    jtp_loss = loss_fct(
                        jtp_logits.view(-1, self.jtp_head[-1].out_features),
                        labels_jtp.view(-1),
                    )
        
        # --- Weighted Loss Calculation ---
        mlm_loss_raw = outputs.loss if (self.enable_mlm and outputs.loss is not None) else torch.tensor(0.0, device=input_ids.device)
        
        total_loss = (mlm_loss_raw * self.loss_weight_mlm) + (jtp_loss * self.loss_weight_jtp)

        return {
            "loss": total_loss,
            "mlm_loss": mlm_loss_raw,
            "jtp_loss": jtp_loss,
            "mlm_logits": outputs.logits,
            "jtp_logits": jtp_logits,
        }
    
    @classmethod
    def from_pretrained(cls, path, config_obj, tokenizer=None):
        model = cls(config_obj, tokenizer)
        bert_loaded = BertForMaskedLM.from_pretrained(path)
        
        if bert_loaded.config.vocab_size != model.bert_config.vocab_size:
            print(f"WARNING: Loaded Model Vocab ({bert_loaded.config.vocab_size}) != Config ({model.bert_config.vocab_size}).")
        
        model.bert_mlm.load_state_dict(bert_loaded.state_dict(), strict=False)

        if model.use_jtrans and os.path.exists(f"{path}/jtp_head.pt"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
            state_dict = torch.load(f"{path}/jtp_head.pt", map_location=torch.device(device), weights_only=True)
            model.jtp_head.load_state_dict(state_dict)
        return model

    def save_pretrained(self, path):
        self.bert_mlm.save_pretrained(path)
        if self.use_jtrans:
            torch.save(self.jtp_head.state_dict(), f"{path}/jtp_head.pt")

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)