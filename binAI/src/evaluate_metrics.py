import torch
import glob
import os
import csv  # Neu hinzugefügt
import numpy as np
from tqdm import tqdm
from transformers import BertTokenizerFast
from torch.utils.data import DataLoader
from sklearn.metrics.pairwise import cosine_similarity

from .config import Config
from .model import JTransBERT
from .dataset import BinaryDataset

K_VALUES = [1, 5, 10]  # Für Precision@K (wir messen @1, @5 und @10)


def extract_label_from_filename(filename):
    """
    Versucht, das 'Label' (Programm-Name) aus dem Dateinamen zu extrahieren.
    Beispiel: 'x64-gcc-9-O3_clamscan.txt' -> 'clamscan'
    """
    base = os.path.basename(filename).replace(".txt", "")
    if "_" in base:
        return base.split("_")[-1]
    return base


def get_binary_embedding(model, tokenizer, filepath, device):
    """
    Berechnet EINEN Vektor für eine ganze Binary-Datei.
    Strategie: Sliding Window über die Datei -> Mean Pooling aller Chunks.
    """
    from .utils import AssemblyNormalizer

    norm = AssemblyNormalizer()

    lines = []
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                lines.append(
                    norm.normalize(parts[1], parts[2] if len(parts) > 2 else "")
                )

    full_text = " ".join(lines)
    tokens = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    # Chunking (Sliding Window mit Overlap)
    chunk_size = 510
    stride = 256

    chunks = []
    for i in range(0, len(tokens), stride):
        chunk = tokens[i : i + chunk_size]
        if len(chunk) < 10:
            break
        input_ids = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
        chunks.append(input_ids)
        if len(chunks) > 50:
            break

    if not chunks:
        return None

    max_len = 512
    batch_input = torch.zeros((len(chunks), max_len), dtype=torch.long)
    batch_mask = torch.zeros((len(chunks), max_len), dtype=torch.long)

    for i, c in enumerate(chunks):
        l = len(c)
        batch_input[i, :l] = torch.tensor(c)
        batch_mask[i, :l] = 1

    batch_input = batch_input.to(device)
    batch_mask = batch_mask.to(device)

    with torch.no_grad():
        outputs = model.bert_mlm.bert(input_ids=batch_input, attention_mask=batch_mask)
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        final_embedding = torch.mean(cls_embeddings, dim=0)

    return final_embedding.cpu().numpy()


def calculate_metrics(model_path):
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"--- Starte Evaluation mit Modell: {model_path} ---")
    print("DEVICE:", device)

    # 1. Modell laden
    model = JTransBERT.from_pretrained(model_path, Config).to(device)
    model.eval()
    tokenizer = BertTokenizerFast.from_pretrained(model_path)

    # 2. Test-Dateien sammeln
    test_files = glob.glob(f"{Config.DATA_DIR}/test/*.txt")[:]

    if not test_files:
        print("Keine Test-Dateien gefunden!")
        return

    print(f"Berechne Embeddings für {len(test_files)} Dateien...")

    embeddings = []
    labels = []
    filenames = []

    for fpath in tqdm(test_files):
        emb = get_binary_embedding(model, tokenizer, fpath, device)
        if emb is not None:
            embeddings.append(emb)
            labels.append(extract_label_from_filename(fpath))
            filenames.append(os.path.basename(fpath))

    embeddings = np.array(embeddings)

    # 3. Ähnlichkeits-Matrix
    print("Berechne Similarity Matrix...")
    sim_matrix = cosine_similarity(embeddings)

    # 4. Metriken berechnen
    print("Berechne Precision, MRR, nDCG...")

    map_k = {k: [] for k in K_VALUES}
    mrr_list = []
    ndcg_list = []

    for i in range(len(embeddings)):
        query_label = labels[i]
        sorted_indices = np.argsort(sim_matrix[i])[::-1]
        sorted_indices = [idx for idx in sorted_indices if idx != i]

        relevance = [1 if labels[idx] == query_label else 0 for idx in sorted_indices]

        # Precision@K
        for k in K_VALUES:
            num_relevant = sum(relevance[:k])
            map_k[k].append(num_relevant / k)

        # MRR
        first_match_idx = next((x for x, val in enumerate(relevance) if val == 1), -1)
        if first_match_idx != -1:
            mrr_list.append(1.0 / (first_match_idx + 1))
        else:
            mrr_list.append(0.0)

        # nDCG@10
        k_ndcg = 10
        dcg = 0.0
        idcg = 0.0
        current_rel = relevance[:k_ndcg]
        ideal_rel = sorted(current_rel, reverse=True)

        for idx, val in enumerate(current_rel):
            dcg += (2**val - 1) / np.log2(idx + 2)

        for idx, val in enumerate(ideal_rel):
            idcg += (2**val - 1) / np.log2(idx + 2)

        if idcg > 0:
            ndcg_list.append(dcg / idcg)
        else:
            ndcg_list.append(0.0)

    # Ergebnisse mitteln
    avg_p1 = np.mean(map_k[1])
    avg_p5 = np.mean(map_k[5])
    avg_p10 = np.mean(map_k[10])
    avg_mrr = np.mean(mrr_list)
    avg_ndcg = np.mean(ndcg_list)

    # 5. Ergebnisse auf der Konsole ausgeben
    print("\n=== EVALUATION RESULTS ===")
    print(f"Modell: {model_path}")
    print(f"Precision@1:  {avg_p1:.4f}")
    print(f"Precision@5:  {avg_p5:.4f}")
    print(f"Precision@10: {avg_p10:.4f}")
    print(f"MRR:          {avg_mrr:.4f}")
    print(f"nDCG@10:      {avg_ndcg:.4f}")
    print("==========================\n")

    # 6. Ergebnisse in CSV schreiben
    # Pfad für die CSV-Datei im Modell-Ordner erstellen
    csv_filename = "evaluation_results.csv"
    csv_path = os.path.join(model_path, csv_filename)

    print(f"Schreibe Ergebnisse in: {csv_path}")

    # Datenstruktur für CSV
    header = ["Model_Path", "Precision@1", "Precision@5", "Precision@10", "MRR", "nDCG@10"]
    row = [model_path, avg_p1, avg_p5, avg_p10, avg_mrr, avg_ndcg]

    try:
        # Datei im Schreibmodus öffnen (überschreibt existierende Datei oder erstellt neu)
        with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerow(row)
        print("CSV Datei erfolgreich gespeichert.")
    except Exception as e:
        print(f"Fehler beim Speichern der CSV: {e}")


if __name__ == "__main__":
    # Beispielaufruf
    # calculate_metrics(r"Pfad/Zu/Deinem/Modell")
    pass
