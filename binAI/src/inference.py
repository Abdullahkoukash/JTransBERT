import torch
import os
import logging
from transformers import BertTokenizerFast, BertForMaskedLM
from .model import JTransBERT, JTransEmbeddings
from .config import Config
from .utils import AssemblyNormalizer, setup_logger
from .preprocessing_eval import process_file_content

logger = setup_logger("Inference")

class InferencePipeline:
    def __init__(self, model_path, device=None):

        if device:
            self.device = device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        self.model_path = model_path
        self._load_model()
        self.normalizer = AssemblyNormalizer()
        self._debug_printed = False

    def _load_model(self):
        logger.info(f"Loading model from {self.model_path}...")
        logger.info(f"[Device] Using: {self.device}")
        torch.manual_seed(42)
        
        self.tokenizer = BertTokenizerFast.from_pretrained(self.model_path)
        Config.VOCAB_SIZE = len(self.tokenizer)
        
        # Suppress HuggingFace warning about unused pos_to_jie_map
        logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
        bert_mlm = BertForMaskedLM.from_pretrained(self.model_path)
        logging.getLogger("transformers.modeling_utils").setLevel(logging.WARNING)
        
        self.model = JTransBERT(Config, self.tokenizer).to(self.device)
        self.model.bert_mlm = bert_mlm.to(self.device)
        
        if Config.USE_JTRANS:
            # Build jump token mapping
            pos_to_jie_map = torch.full((Config.MAX_LEN,), -1, dtype=torch.long)
            vocab = self.tokenizer.get_vocab()
            count = 0
            for i in range(Config.NUM_JTP_CLASSES):
                if i >= Config.MAX_LEN: break
                if f"[JUMP_{i}]" in vocab:
                    pos_to_jie_map[i] = vocab[f"[JUMP_{i}]"]
                    count += 1
            
            # Create JTrans embeddings and copy weights
            jtrans_emb = JTransEmbeddings(self.model.bert_mlm.config, pos_to_jie_map).to(self.device)
            jtrans_emb.word_embeddings.weight.data = bert_mlm.bert.embeddings.word_embeddings.weight.data.clone()
            jtrans_emb.position_embeddings.weight.data = bert_mlm.bert.embeddings.position_embeddings.weight.data.clone()
            jtrans_emb.token_type_embeddings.weight.data = bert_mlm.bert.embeddings.token_type_embeddings.weight.data.clone()
            jtrans_emb.LayerNorm.weight.data = bert_mlm.bert.embeddings.LayerNorm.weight.data.clone()
            jtrans_emb.LayerNorm.bias.data = bert_mlm.bert.embeddings.LayerNorm.bias.data.clone()
            
            self.model.bert_mlm.bert.embeddings = jtrans_emb
            logger.info("[Model] JTrans Embeddings Active.")
        
        # Load JTP head
        jtp_path = os.path.join(self.model_path, "jtp_head.pt")
        if os.path.exists(jtp_path):
            self.model.jtp_head.load_state_dict(torch.load(jtp_path, map_location=self.device, weights_only=True))
            logger.info("[Model] JTP Head Loaded.")
        
        self.model.eval()

    def get_function_embeddings(self, file_path, min_tokens=10):
        """Parse file, extract functions, return list of {name, embedding, num_tokens}."""
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        processed_data = process_file_content(content, self.tokenizer, self.normalizer, 
                                              min_func_len=min_tokens, max_len=Config.MAX_LEN)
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
