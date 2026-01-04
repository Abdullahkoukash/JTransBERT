import torch
import torch.nn.functional as F
from .inference import InferencePipeline


def evaluate_similarity(file1, file2, model_path):
    print(f"Loading Model from {model_path}...")
    inference = InferencePipeline(model_path)
    
    print(f"Calculating Embeddings...")
    emb1 = inference.get_embedding(file1)
    emb2 = inference.get_embedding(file2)
    
    if emb1 is None or emb2 is None:
        print("Could not calculate embeddings (empty files or preprocessing error).")
        return 0.0

    emb1 = torch.tensor(emb1).unsqueeze(0)
    emb2 = torch.tensor(emb2).unsqueeze(0)

    sim = F.cosine_similarity(emb1, emb2)
    print(f"Cosine Similarity: {sim.item():.4f}")

    return sim.item()
