import torch
import os
from transformers import BertTokenizerFast
from .model import JTransBERT
from .config import Config
from .utils import AssemblyNormalizer
from .preprocessing_eval import process_file_content

class JTransInference:
    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self._load_model()
        self.normalizer = AssemblyNormalizer()
        self._debug_printed = False

    def _load_model(self):
        print(f"Loading model from {self.model_path}...")
        

        self.tokenizer = BertTokenizerFast.from_pretrained(self.model_path)
        Config.VOCAB_SIZE = len(self.tokenizer)
        
        self.model = JTransBERT(Config, self.tokenizer).to(self.device)
        
        try:
            st_path = os.path.join(self.model_path, "model.safetensors")
            bin_path = os.path.join(self.model_path, "pytorch_model.bin")
            
            if os.path.exists(st_path):
                from safetensors.torch import load_file
                sd = load_file(st_path, device=str(self.device))
            elif os.path.exists(bin_path):
                sd = torch.load(bin_path, map_location=self.device)
            else:
                st_path = os.path.join(self.model_path, "bert_model", "model.safetensors")
                bin_path = os.path.join(self.model_path, "bert_model", "pytorch_model.bin")
                if os.path.exists(st_path):
                     from safetensors.torch import load_file
                     sd = load_file(st_path, device=str(self.device))
                else:
                     sd = torch.load(bin_path, map_location=self.device)

            self.model.load_state_dict(sd, strict=False)
            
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

        # Use the shared preprocessing logic!
        processed_data = process_file_content(content, self.tokenizer, self.normalizer, min_func_len=min_tokens, max_len=Config.MAX_LEN)
        
        results = []
        
        # DEBUG: Show user what text is being evaluated (Once)
        if not self._debug_printed and len(processed_data) > 0:
            import logging
            logger = logging.getLogger("Evaluate")
            
            # Reconstruct text from IDs for display
            first_func = processed_data[0]
            ids = first_func["input_ids"]
            # Filter standard specials
            ids = [i.item() for i in ids if i not in [self.tokenizer.pad_token_id, self.tokenizer.cls_token_id, self.tokenizer.sep_token_id]]
            decoded = self.tokenizer.decode(ids)
            
            logger.info(f"\n[DEBUG] Example Eval Tokens ({first_func['func_name']}):\n{decoded[:500]} ... [truncated]\n")
            self._debug_printed = True

        for item in processed_data:
            input_ids = item["input_ids"].unsqueeze(0).to(self.device)   # [1, MaxLen]
            attention_mask = item["attention_mask"].unsqueeze(0).to(self.device) # [1, MaxLen]
            
            # Run Model
            with torch.no_grad():
                outputs = self.model.bert_mlm.bert(input_ids, attention_mask=attention_mask)
                cls_embedding = outputs.last_hidden_state[:, 0, :] # [1, Hidden]
            
            # Count actual tokens
            num_tokens = (input_ids != self.tokenizer.pad_token_id).sum().item()

            results.append({
                "name": item["func_name"],
                "embedding": cls_embedding.cpu().numpy()[0],
                "num_tokens": num_tokens
            })

        return results
