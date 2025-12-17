import torch
import torch.nn.functional as F
from .inference import JTransInference


def evaluate_similarity(file1, file2, model_path):
    print(f"Lade Modell aus {model_path}...")
    inference = JTransInference(model_path)
    
    print(f"Berechne Embeddings...")
    emb1 = inference.get_embedding(file1)
    emb2 = inference.get_embedding(file2)
    
    if emb1 is None or emb2 is None:
        print("Konnte Embeddings nicht berechnen (leere Dateien oder Preprocessing Fehler).")
        return 0.0

    emb1 = torch.tensor(emb1).unsqueeze(0)
    emb2 = torch.tensor(emb2).unsqueeze(0)

    sim = F.cosine_similarity(emb1, emb2)
    print(f"Cosine Similarity: {sim.item():.4f}")

    return sim.item()
