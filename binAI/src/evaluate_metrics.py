import torch
import glob
import os
import csv
import numpy as np
from tqdm import tqdm
from transformers import BertTokenizerFast
from torch.utils.data import DataLoader
from sklearn.metrics.pairwise import cosine_similarity

from .config import Config

from .inference import JTransInference

K_VALUES = [1, 5, 10] 


def extract_label_from_filename(filename):
    base = os.path.basename(filename).replace(".txt", "")
    if "_" in base:
        return base.split("_")[-1]
    return base


def calculate_metrics(model_path):
    print(f"--- Starte Evaluation mit Modell: {model_path} ---")

    inference = JTransInference(model_path)
    
    test_files = glob.glob(f"{Config.DATA_DIR}/test/*.txt")[:]
    if not test_files:
        print("Keine Test-Dateien gefunden!")
        return

    print(f"Berechne Embeddings für {len(test_files)} Dateien...")

    embeddings = []
    labels = []

    for fpath in tqdm(test_files):
        emb = inference.get_embedding(fpath)
        if emb is not None:
            embeddings.append(emb)
            labels.append(extract_label_from_filename(fpath))

    embeddings = np.array(embeddings)
    if len(embeddings) == 0:
        print("Keine Embeddings generiert.")
        return

    print("Berechne Similarity Matrix...")
    sim_matrix = cosine_similarity(embeddings)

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

    avg_p1 = np.mean(map_k[1])
    avg_p5 = np.mean(map_k[5])
    avg_p10 = np.mean(map_k[10])
    avg_mrr = np.mean(mrr_list)
    avg_ndcg = np.mean(ndcg_list)

    print("\n=== EVALUATION RESULTS ===")
    print(f"Modell: {model_path}")
    print(f"Precision@1:  {avg_p1:.4f}")
    print(f"Precision@5:  {avg_p5:.4f}")
    print(f"Precision@10: {avg_p10:.4f}")
    print(f"MRR:          {avg_mrr:.4f}")
    print(f"nDCG@10:      {avg_ndcg:.4f}")
    print("==========================\n")

    csv_filename = "evaluation_results.csv"
    csv_path = os.path.join(model_path, csv_filename)
    print(f"Schreibe Ergebnisse in: {csv_path}")

    header = ["Model_Path", "Precision@1", "Precision@5", "Precision@10", "MRR", "nDCG@10"]
    row = [model_path, avg_p1, avg_p5, avg_p10, avg_mrr, avg_ndcg]

    try:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerow(row)
        print("CSV Datei erfolgreich gespeichert.")
    except Exception as e:
        print(f"Fehler beim Speichern der CSV: {e}")


# if __name__ == "__main__":
#     # calculate_metrics(r"Pfad/Zu/Modell")
#     pass
