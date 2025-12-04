# src/model.py
import torch
import torch.nn as nn
from transformers import BertConfig, BertModel, BertForMaskedLM
import os


class JTransBERT(nn.Module):
    def __init__(self, config_obj):
        super().__init__()
        self.use_jtrans = config_obj.USE_JTRANS

        self.bert_config = BertConfig(
            vocab_size=config_obj.VOCAB_SIZE,
            hidden_size=config_obj.HIDDEN_SIZE,
            num_hidden_layers=config_obj.NUM_LAYERS,
            num_attention_heads=config_obj.NUM_HEADS,
            max_position_embeddings=config_obj.MAX_LEN,
        )

        self.bert_mlm = BertForMaskedLM(self.bert_config)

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

        # --- FIX: Handling wenn keine Labels da sind (Inference Mode) ---
        if outputs.loss is not None:
            loss = outputs.loss
        else:
            # Wenn kein Loss da ist, nehmen wir 0.0 (Dummy), aber auf dem richtigen Device (GPU/CPU)
            loss = torch.tensor(0.0, device=input_ids.device)

        mlm_logits = outputs.logits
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
            "mlm_loss": outputs.loss if outputs.loss is not None else 0.0,
            "jtp_loss": jtp_loss,
            "mlm_logits": mlm_logits,
            "jtp_logits": jtp_logits,
        }

  #  @classmethod
  #  def from_pretrained(cls, path, config_obj):
  #      model = cls(config_obj)
  #      model.bert_mlm = BertForMaskedLM.from_pretrained(path)
  #      if model.use_jtrans and os.path.exists(f"{path}/jtp_head.pt"):
  #          model.jtp_head.load_state_dict(torch.load(f"{path}/jtp_head.pt"))
  #      return model

    @classmethod
    def from_pretrained(cls, path, config_obj):
        model = cls(config_obj)
        model.bert_mlm = BertForMaskedLM.from_pretrained(path)
        
        if model.use_jtrans and os.path.exists(f"{path}/jtp_head.pt"):
            # Dynamische Geräte-Auswahl: Wenn CUDA da ist, nimm es, sonst CPU
            device = "cuda" if torch.cuda.is_available() else "cpu"
             # Lade den State Dictionary mit der korrekten map_location
            state_dict = torch.load(
                f"{path}/jtp_head.pt", 
                map_location=torch.device(device), 
                weights_only=True
            )
            
            model.jtp_head.load_state_dict(state_dict)
            
        return model
    def save_pretrained(self, path):
        self.bert_mlm.save_pretrained(path)
        if self.use_jtrans:
            torch.save(self.jtp_head.state_dict(), f"{path}/jtp_head.pt")
