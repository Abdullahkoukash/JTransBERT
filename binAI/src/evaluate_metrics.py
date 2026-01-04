import torch
import glob
import os
import csv
import yaml
import numpy as np
import random
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from .inference import JTransInference

# Load Config
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "inference_config.yaml")

def load_config():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"Config file not found at {CONFIG_PATH}")
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)

def calculate_metrics():
    cfg = load_config()
    model_path = cfg["model_path"]
    data_path = cfg["data_path"]
    min_tokens = cfg.get("min_func_tokens", 10)
    pool_size = cfg.get("pool_size", -1)
    
    print(f"--- Starting Evaluation ---")
    print(f"Model: {model_path}")
    print(f"Data: {data_path}")
    print(f"Min Tokens: {min_tokens}")

    inference = JTransInference(model_path)
    test_files = glob.glob(f"{data_path}/*.txt")
    
    if not test_files:
        print("No test files found!")
        return

    print(f"Building Database from {len(test_files)} files...")
    
    # Structure: [ {'emb': vec, 'func_name': str, 'file': str}, ... ]
    db = []
    
    for fpath in tqdm(test_files, desc="Processing Files"):
        filename = os.path.basename(fpath)
        func_embs = inference.get_function_embeddings(fpath, min_tokens=min_tokens)
        
        for item in func_embs:
            # We store the Function Name and the Filename (Compiler/Opt config)
            db.append({
                "vec": item["embedding"],
                "func_name": item["name"],
                "file": filename,
                "full_id": f"{filename}::{item['name']}"
            })

    if not db:
        print("No valid functions found (check min_tokens filter).")
        return

    print(f"Database built. Total Functions: {len(db)}")
    
    print("Running Similarity Search...")
    
    k_values = cfg.get("k_values", [1, 5, 10])
    recall_k = {k: [] for k in k_values}
    mrr_list = []
    ndcg_list = []
    
    # For every function in the DB, treat it as a Query
    # The "Ground Truth" are other functions in the DB with the SAME NAME but DIFFERENT FILE
    
    # Optimization: Use Matrix Operations
    # But if DB is huge (>50k), we might crash memory. 
    # Let's do batch processing or per-query loops if pool_size is active.
    
    all_vecs = np.array([d["vec"] for d in db])
    
    for i, query in enumerate(tqdm(db, desc="Evaluating")):
        query_vec = query["vec"].reshape(1, -1)
        query_name = query["func_name"]
        query_file = query["file"]
        
        # Define Ground Truths: Same Function Name, Different File
        # We need indices of positive matches
        pos_indices = [
            idx for idx, candidate in enumerate(db)
            if candidate["func_name"] == query_name and candidate["file"] != query_file
        ]
        
        if not pos_indices:
            # If a function exists only in one file, we can't evaluate retrieval. Skip.
            continue
            
        # Select Candidates (Pool)
        if pool_size > 0 and pool_size < len(db):
            # Sample Random Negatives
            # We must include the positives + random negatives
            neg_indices = [idx for idx in range(len(db)) if idx not in pos_indices and idx != i]
            
            # If not enough negatives, take all
            sample_size = min(len(neg_indices), pool_size)
            sampled_neg_indices = random.sample(neg_indices, sample_size)
            
            # Final Pool Indices
            pool_indices = pos_indices + sampled_neg_indices
        else:
            # Full Search
            pool_indices = [idx for idx in range(len(db)) if idx != i]
            
        # Calculate Cosine Similarity against Pool
        pool_vecs = all_vecs[pool_indices]
        sims = cosine_similarity(query_vec, pool_vecs)[0] # Shape: [PoolSize]
        
        # We need to map back which index in `sims` corresponds to a positive match
        # The first `len(pos_indices)` elements in `pool_indices` are our positives.
        
        # Sort by similarity (High to Low)
        sorted_indices_local = np.argsort(sims)[::-1]
        
        # Where did our positives land?
        # In our `pool_indices`, the positives are at indices 0, 1, ... len(pos_indices)-1
        # Let's check the rank of any of these "Positive Local Indices"
        
        # Convert local sorted indices to "Is Positive?" boolean array
        # Optimization logic:
        # pool_indices structure: [Pos1, Pos2, Neg1, Neg2, Neg3...]
        # Local Index 0 -> Pos1
        # Local Index 1 -> Pos2
        
        is_hit_array = [
            1 if (sorted_idx < len(pos_indices)) else 0 
            for sorted_idx in sorted_indices_local
        ]
        
        # --- METRICS ---
        
        # Recall@K (Is ANY positive in the top K?)
        for k in k_values:
            hits_at_k = sum(is_hit_array[:k])
            recall_k[k].append(1 if hits_at_k > 0 else 0)
            
        # MRR (Rank of the FIRST positive)
        try:
            first_hit_rank = is_hit_array.index(1) + 1 # 1-based
            mrr_list.append(1.0 / first_hit_rank)
        except ValueError:
            mrr_list.append(0.0)
            
        # nDCG@10
        # Rel: 1 for Positive, 0 for Negative
        # IDCG (Best possible): 1, 1, ... (as many as we have positives)
        k_ndcg = 10
        dcg = 0.0
        idcg = 0.0
        
        current_rel = is_hit_array[:k_ndcg]
        
        # Calculate DCG
        for idx, rel in enumerate(current_rel):
            if rel == 1:
                dcg += 1.0 / np.log2(idx + 2)
                
        # Calculate IDCG
        num_possible_matches = min(len(pos_indices), k_ndcg)
        for idx in range(num_possible_matches):
            idcg += 1.0 / np.log2(idx + 2)
            
        if idcg > 0:
            ndcg_list.append(dcg / idcg)
        else:
            ndcg_list.append(0.0)

    # --- REPORTING ---
    if not mrr_list:
        print("No queries had valid ground truths for evaluation.")
        return

    avg_recall = {k: np.mean(v) for k, v in recall_k.items()}
    avg_mrr = np.mean(mrr_list)
    avg_ndcg = np.mean(ndcg_list)

    print("\n=== EVALUATION RESULTS ===")
    print(f"Model: {model_path}")
    for k, val in avg_recall.items():
        print(f"Recall@{k}:  {val:.4f}")
    print(f"MRR:        {avg_mrr:.4f}")
    print(f"nDCG@10:    {avg_ndcg:.4f}")
    print("==========================\n")

    # Save CSV
    csv_filename = cfg.get("output_csv", "evaluation_results.csv")
    
    # Logic: Model Path is usually ".../ExperimentName/bert_model_epX"
    # We want ".../ExperimentName/results/csv_filename"
    
    experiment_dir = os.path.dirname(model_path) # Up one level -> .../ExperimentName
    results_dir = os.path.join(experiment_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    full_csv_path = os.path.join(results_dir, csv_filename)
    
    header = ["Model"] + [f"Recall@{k}" for k in k_values] + ["MRR", "nDCG@10"]
    row = [model_path] + [avg_recall[k] for k in k_values] + [avg_mrr, avg_ndcg]
    
    try:
        write_header = not os.path.exists(full_csv_path)
        with open(full_csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header: writer.writerow(header)
            writer.writerow(row)
        print(f"Saved results to: {full_csv_path}")
    except Exception as e:
        print(f"Error saving CSV: {e}")

if __name__ == "__main__":
    calculate_metrics()
