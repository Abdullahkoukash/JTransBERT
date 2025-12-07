# src/evaluate.py
import torch
import torch.nn.functional as F
from transformers import BertTokenizerFast
from .model import JTransBERT
from .config import Config
from .dataset import BinaryDataset


def get_embedding(model, tokenizer, filepath, device):
    ds = BinaryDataset([filepath], tokenizer, Config, use_jtrans=False)
    item = ds[0]

    input_ids = item["input_ids"].unsqueeze(0).to(device)
    mask = item["attention_mask"].unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model.bert_mlm.bert(input_ids, attention_mask=mask)
        embeddings = outputs.last_hidden_state.mean(dim=1)

    return embeddings


def evaluate_similarity(file1, file2, model_path=Config.MODEL_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Lade Modell aus {model_path}...")
    model = JTransBERT.from_pretrained(model_path, Config, use_jtrans=False).to(device)
    model.eval()

    tokenizer = BertTokenizerFast.from_pretrained(model_path)

    print(f"Berechne Embeddings...")
    emb1 = get_embedding(model, tokenizer, file1, device)
    emb2 = get_embedding(model, tokenizer, file2, device)

    sim = F.cosine_similarity(emb1, emb2)
    print(f"Cosine Similarity: {sim.item():.4f}")

    return sim.item()
