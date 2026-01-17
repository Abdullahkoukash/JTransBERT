import torch
import os
import logging
import importlib.util
from transformers import BertTokenizerFast, BertForMaskedLM
from .model import JTransBERT, JTransEmbeddings
from .config import Config
from .utils import AssemblyNormalizer, setup_logger
from .preprocessing_eval import process_file_content

logger = setup_logger("Inference")


def load_train_config(model_path):
    """
    Load the saved train_config.py from the experiment folder.
    Falls back to global Config if not found.
    """
    experiment_dir = os.path.dirname(model_path)
    config_path = os.path.join(experiment_dir, "train_config.py")
    
    if os.path.exists(config_path):
        logger.info(f"[Config] Loading from: {config_path}")
        spec = importlib.util.spec_from_file_location("train_config", config_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Config
    else:
        logger.warning(f"[Config] No train_config.py found at {config_path}, using global Config")
        return Config


class InferencePipeline:
    def __init__(self, model_path, device=None):

        if device:
            self.device = device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        self.model_path = model_path
        self.config = load_train_config(model_path)  
        self._load_model()
        self.normalizer = AssemblyNormalizer()
        self._debug_printed = False

    def _load_model(self):
        logger.info(f"Loading model from {self.model_path}...")
        logger.info(f"[Device] Using: {self.device}")
        logger.info(f"[Config] USE_JTRANS: {self.config.USE_JTRANS}")
        torch.manual_seed(42)
        

        try:
            self.tokenizer = BertTokenizerFast.from_pretrained(self.model_path)
        except Exception:
            # Fallback 1: tokenizer/ in same directory (experiment root)
            tok_path = os.path.join(self.model_path, "tokenizer")
            if os.path.exists(tok_path):
                logger.info(f"[Tokenizer] Loading from: {tok_path}")
                self.tokenizer = BertTokenizerFast.from_pretrained(tok_path)
            else:
                # Fallback 2: ../tokenizer (model_path is epoch folder)
                experiment_dir = os.path.dirname(self.model_path)
                tok_path = os.path.join(experiment_dir, "tokenizer")
                if os.path.exists(tok_path):
                    logger.info(f"[Tokenizer] Loading from: {tok_path}")
                    self.tokenizer = BertTokenizerFast.from_pretrained(tok_path)
                else:
                    raise FileNotFoundError(f"Tokenizer not found in {self.model_path} or {tok_path}")
        self.config.VOCAB_SIZE = len(self.tokenizer)
        
        logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
        bert_mlm = BertForMaskedLM.from_pretrained(self.model_path)
        logging.getLogger("transformers.modeling_utils").setLevel(logging.WARNING)
        
        self.model = JTransBERT(self.config, self.tokenizer).to(self.device)
        self.model.bert_mlm = bert_mlm.to(self.device)
        
        if self.config.USE_JTRANS:
            pos_to_jie_map = torch.full((self.config.MAX_LEN,), -1, dtype=torch.long)
            vocab = self.tokenizer.get_vocab()
            count = 0
            for i in range(self.config.NUM_JTP_CLASSES):
                if i >= self.config.MAX_LEN: break
                if f"[JUMP_{i}]" in vocab:
                    pos_to_jie_map[i] = vocab[f"[JUMP_{i}]"]
                    count += 1
            
            jtrans_emb = JTransEmbeddings(self.model.bert_mlm.config, pos_to_jie_map).to(self.device)
            jtrans_emb.word_embeddings.weight.data = bert_mlm.bert.embeddings.word_embeddings.weight.data.clone()
            jtrans_emb.position_embeddings.weight.data = bert_mlm.bert.embeddings.position_embeddings.weight.data.clone()
            jtrans_emb.token_type_embeddings.weight.data = bert_mlm.bert.embeddings.token_type_embeddings.weight.data.clone()
            jtrans_emb.LayerNorm.weight.data = bert_mlm.bert.embeddings.LayerNorm.weight.data.clone()
            jtrans_emb.LayerNorm.bias.data = bert_mlm.bert.embeddings.LayerNorm.bias.data.clone()
            
            self.model.bert_mlm.bert.embeddings = jtrans_emb
            logger.info("[Model] JTrans Embeddings Active.")
        
        self.model.eval()

    def get_function_embeddings(self, file_path, min_tokens=10):
        """Parse file, extract functions, return list of {name, embedding, num_tokens}."""
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        processed_data = process_file_content(content, self.tokenizer, self.normalizer, 
                                              min_func_len=min_tokens, max_len=self.config.MAX_LEN)
        results = []
        
        # Debug: show first function's tokens once
        if not self._debug_printed and processed_data:
            logger = logging.getLogger("Evaluate")
            first = processed_data[0]
            ids = [i.item() for i in first["input_ids"] 
                   if i not in [self.tokenizer.pad_token_id, self.tokenizer.cls_token_id, self.tokenizer.sep_token_id]]
            decoded = self.tokenizer.decode(ids)
            logger.info(f"\n[DEBUG] Example Eval Tokens ({first['func_name']}):\n{decoded[:500]} ... [truncated]\n")
            self._debug_printed = True

        for item in processed_data:
            input_ids = item["input_ids"].unsqueeze(0).to(self.device)
            attention_mask = item["attention_mask"].unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.bert_mlm.bert(input_ids, attention_mask=attention_mask)
                cls_embedding = outputs.last_hidden_state[:, 0, :]
            
            num_tokens = (input_ids != self.tokenizer.pad_token_id).sum().item()
            results.append({
                "name": item["func_name"],
                "embedding": cls_embedding.cpu().numpy()[0],
                "num_tokens": num_tokens
            })

        return results
