import torch
import torch.nn as nn
from transformers import BertConfig, BertForMaskedLM
from transformers.models.bert.modeling_bert import BertEmbeddings
import os

class JTransEmbeddings(BertEmbeddings):
    """
    Paper Compliance: Embedding Tying.
    E(JUMP_k) shares parameters with P_k (Position Embedding).
    Ref: Section 4.2.2 "source token embedding ... shares parameters with ... target token's position embedding"
    """
    def __init__(self, config, jump_map_tensor):
        super().__init__(config)
        # jump_map_tensor: Mapping TokenID -> TargetPos (oder -1)
        # Buffer wird gespeichert, ist aber kein lernbarer Parameter
        self.register_buffer("jump_map", jump_map_tensor)

    def forward(
        self,
        input_ids=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        past_key_values_length=0,
    ):
        # 1. Standard Word Embeddings (Lookup E(x))
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)

        # 2. JTRANS LOGIC: Parameter Sharing
        # Wir ersetzen E(JUMP_k) durch P_k
        target_positions = self.jump_map[input_ids] # Shape: [Batch, Seq]
        jump_mask = target_positions != -1
        
        if jump_mask.any():
            # Hole P_k (Position Embedding des Ziels)
            # self.position_embeddings ist die Matrix für Positionsvektoren
            tied_embeds = self.position_embeddings(target_positions[jump_mask])
            
            # Überschreibe E(JUMP_k) mit P_k
            inputs_embeds[jump_mask] = tied_embeds

        # 3. Addiere Current Position Embedding (P_current) & Token Type Embedding
        # Das entspricht der Formel im Paper: Input = TokenEmbed + PosEmbed
        # Für Jumps gilt: TokenEmbed ist P_target.
        # Also: V = P_target + P_current (plus LayerNorm/Dropout)
        return super().forward(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            past_key_values_length=past_key_values_length
        )

class JTransBERT(nn.Module):
    def __init__(self, config_obj, tokenizer=None):
        super().__init__()
        self.use_jtrans = config_obj.USE_JTRANS

        # --- VOCAB SIZE SAFEGUARD ---
        # Falls der Tokenizer mehr Tokens hat als in Config definiert (z.B. durch Special Tokens),
        # passen wir die Config an, um Index-Fehler zu vermeiden.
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

        # --- JTRANS INJECTION ---
        if self.use_jtrans and tokenizer is not None:
            # Erstelle Mapping Tabelle: Welche Token-ID gehört zu welcher Position?
            # Nutze real_vocab_size für die Größe des Tensors!
            jump_map = torch.full((real_vocab_size,), -1, dtype=torch.long)
            vocab = tokenizer.get_vocab()
            
            # Fülle Tabelle für [JUMP_0] ... [JUMP_511]
            count_jumps = 0
            for i in range(config_obj.NUM_JTP_CLASSES):
                token_str = f"[JUMP_{i}]"
                if token_str in vocab:
                    jump_map[vocab[token_str]] = i
                    count_jumps += 1
            
            # Tausche die Standard Embeddings gegen unsere JTransEmbeddings aus
            self.bert_mlm.bert.embeddings = JTransEmbeddings(self.bert_config, jump_map)
            print(f"[Model] JTrans Embeddings Active. Mapped {count_jumps} jump tokens.")

        if self.use_jtrans:
            self.jtp_head = nn.Sequential(
                nn.Linear(config_obj.HIDDEN_SIZE, config_obj.HIDDEN_SIZE),
                nn.GELU(),
                nn.LayerNorm(config_obj.HIDDEN_SIZE),
                nn.Linear(config_obj.HIDDEN_SIZE, config_obj.NUM_JTP_CLASSES),
            )

    def forward(self, input_ids, attention_mask, labels_mlm=None, labels_jtp=None):
        outputs = self.bert_mlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels_mlm,
            output_hidden_states=True,
        )

        loss = outputs.loss if outputs.loss is not None else torch.tensor(0.0, device=input_ids.device)
        jtp_loss = torch.tensor(0.0, device=input_ids.device)
        jtp_logits = None

        if self.use_jtrans:
            last_hidden_state = outputs.hidden_states[-1]
            jtp_logits = self.jtp_head(last_hidden_state)

            if labels_jtp is not None:
                loss_fct = nn.CrossEntropyLoss()
                jtp_loss = loss_fct(
                    jtp_logits.view(-1, self.jtp_head[-1].out_features),
                    labels_jtp.view(-1),
                )
                loss += jtp_loss

        return {
            "loss": loss,
            "mlm_loss": outputs.loss,
            "jtp_loss": jtp_loss,
            "mlm_logits": outputs.logits,
            "jtp_logits": jtp_logits,
        }
    
    @classmethod
    def from_pretrained(cls, path, config_obj, tokenizer=None):
        model = cls(config_obj, tokenizer)
        # Basis BERT laden
        bert_loaded = BertForMaskedLM.from_pretrained(path)
        
        # Check Vocab Size Mismatch beim Laden
        if bert_loaded.config.vocab_size != model.bert_config.vocab_size:
            print(f"WARNUNG: Loaded Model Vocab ({bert_loaded.config.vocab_size}) != Config ({model.bert_config.vocab_size}).")
            # Wir versuchen trotzdem zu laden (strict=False hilft oft)
        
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