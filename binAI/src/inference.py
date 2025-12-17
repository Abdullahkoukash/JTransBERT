import torch
import os
from transformers import BertTokenizerFast
from .model import JTransBERT
from .config import Config
from .utils import AssemblyNormalizer

class JTransInference:
    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self._load_model()
        self.normalizer = AssemblyNormalizer()

    def _load_model(self):
        print(f"Loading model from {self.model_path}...")
        

        self.tokenizer = BertTokenizerFast.from_pretrained(self.model_path)
        Config.VOCAB_SIZE = len(self.tokenizer)
        
        self.model = JTransBERT(Config, self.tokenizer).to(self.device)
        
        try:
            sd = torch.load(os.path.join(self.model_path, "pytorch_model.bin"), map_location=self.device)
            self.model.load_state_dict(sd)
        except:
            try:
                sd = torch.load(os.path.join(self.model_path, "bert_model", "pytorch_model.bin"), map_location=self.device)
                self.model.load_state_dict(sd)
            except Exception as e:
                print(f"FATAL: Could not load model weights: {e}")
                raise e
        
        self.model.eval()

    def get_embedding(self, file_path):
        """
        Reads a raw assembly file, normalizes it, and returns the pooled embedding (mean of CLS tokens).
        """
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
            
        full_text = ""
        for line in lines:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                norm_line = self.normalizer.normalize(parts[1], parts[2] if len(parts) > 2 else "")
                full_text += norm_line + " "
                
        if not full_text.strip():
            return None

        tokens = self.tokenizer(full_text, add_special_tokens=False)["input_ids"]
        
        max_len = Config.MAX_LEN 
        chunk_size = max_len - 2
        stride = 256
        
        chunks = []
        for i in range(0, len(tokens), stride):
            chunk = tokens[i : i + chunk_size]
            if len(chunk) < 10: break
            
            input_ids = [self.tokenizer.cls_token_id] + chunk + [self.tokenizer.sep_token_id]
            
            pad_len = max_len - len(input_ids)
            if pad_len > 0:
                input_ids += [self.tokenizer.pad_token_id] * pad_len
                
            chunks.append(input_ids)
            if len(chunks) > 50: break

        if not chunks: return None

        batch_input = torch.tensor(chunks, dtype=torch.long).to(self.device)
        batch_mask = (batch_input != self.tokenizer.pad_token_id).long().to(self.device)
        
        with torch.no_grad():
            outputs = self.model.bert_mlm.bert(batch_input, attention_mask=batch_mask)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            final_embedding = torch.mean(cls_embeddings, dim=0)

        return final_embedding.cpu().numpy()
