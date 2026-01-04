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
        
        # Try loading weights (Bin or SafeTensors)
        try:
             # Check for safetensors first (Default in newer Transformers)
            st_path = os.path.join(self.model_path, "model.safetensors")
            bin_path = os.path.join(self.model_path, "pytorch_model.bin")
            
            if os.path.exists(st_path):
                from safetensors.torch import load_file
                sd = load_file(st_path, device=str(self.device))
            elif os.path.exists(bin_path):
                sd = torch.load(bin_path, map_location=self.device)
            else:
                 # Check sub-folder
                st_path = os.path.join(self.model_path, "bert_model", "model.safetensors")
                bin_path = os.path.join(self.model_path, "bert_model", "pytorch_model.bin")
                if os.path.exists(st_path):
                     from safetensors.torch import load_file
                     sd = load_file(st_path, device=str(self.device))
                else:
                     sd = torch.load(bin_path, map_location=self.device)

            self.model.load_state_dict(sd, strict=False) # Strict=False because JTransHead might be separate
            
            # Load JTP Head if exists
            jtp_path = os.path.join(self.model_path, "jtp_head.pt")
            if os.path.exists(jtp_path):
                 self.model.jtp_head.load_state_dict(torch.load(jtp_path, map_location=self.device, weights_only=True))
                 
        except Exception as e:
            print(f"FATAL: Could not load model weights: {e}")
            raise e
        
        self.model.eval()

    def get_function_embeddings(self, file_path, min_tokens=10):
        """
        Parses a file, splits into functions, and returns a list of dicts:
        [{'name': 'func_X', 'embedding': np.array, 'tokens': int}, ...]
        """
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        lines = content.splitlines()
        functions = []
        current_func_lines = []
        current_func_name = None
        in_func = False

        # --- PASS 1: Split into Functions ---
        for line in lines:
            if line.startswith("### FUNC:"):
                in_func = True
                current_func_name = line.split(":", 1)[1].strip()
                current_func_lines = []
            elif line.startswith("### ENDFUNC"):
                in_func = False
                if current_func_lines and current_func_name:
                    functions.append((current_func_name, current_func_lines))
            elif in_func:
                current_func_lines.append(line)

        results = []
        
        # --- PASS 2: Process Each Function ---
        for func_name, func_lines in functions:
            full_text = ""
            for line in func_lines:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    norm_line = self.normalizer.normalize_keep_numbers(parts[1] + " " + (parts[2] if len(parts) > 2 else ""))
                    full_text += norm_line + " "
            
            if not full_text.strip(): continue

            # Tokenize
            tokens = self.tokenizer(full_text, add_special_tokens=False)["input_ids"]
            
            # --- FILTER: Min Length ---
            if len(tokens) < min_tokens:
                continue

            # Chunking (Standard Sliding Window or Truncation)
            # For JTrans evaluation, typically we take the first chunk (up to MAX_LEN)
            # or mean of chunks. For simplicity -> First Chunk (Standard for Function Embedding tasks)
            
            input_ids = [self.tokenizer.cls_token_id] + tokens[:Config.MAX_LEN-2] + [self.tokenizer.sep_token_id]
            pad_len = Config.MAX_LEN - len(input_ids)
            if pad_len > 0:
                input_ids += [self.tokenizer.pad_token_id] * pad_len
            
            batch_input = torch.tensor([input_ids], dtype=torch.long).to(self.device)
            batch_mask = (batch_input != self.tokenizer.pad_token_id).long().to(self.device)

            with torch.no_grad():
                outputs = self.model.bert_mlm.bert(batch_input, attention_mask=batch_mask)
                cls_embedding = outputs.last_hidden_state[:, 0, :] # [1, Hidden]
                
            results.append({
                "name": func_name,
                "embedding": cls_embedding.cpu().numpy()[0],
                "num_tokens": len(tokens)
            })

        return results
