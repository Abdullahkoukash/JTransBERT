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
from .analyze_tensorboard import find_best_epoch
from .utils import setup_logger

logger = setup_logger("Evaluate")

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
    
    # AUTO-SELECT BEST MODEL
    runs_dir = os.path.join(model_path, "runs")
    if os.path.exists(runs_dir):
        logger.info(f"Detected Experiment Root at {model_path}. Auto-selecting best model from Tensorboard logs...")
        best_ep, min_loss = find_best_epoch(runs_dir)
        
        if best_ep is not None:            
            auto_path = os.path.join(model_path, f"bert_model_ep{best_ep+1}")
            if os.path.exists(auto_path):
                logger.info(f"Selected Best Model: {auto_path} (Loss: {min_loss:.6f})")
                model_path = auto_path
            else:
                logger.warning(f"Best epoch is {best_ep+1} but folder {auto_path} not found. Attempting fuzzy match...")
                all_subdirs = [d for d in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, d))]
                match = next((d for d in all_subdirs if d.endswith(f"_ep{best_ep+1}")), None)
                if match:
                    model_path = os.path.join(model_path, match)
                    logger.info(f"Selected Best Model: {model_path} (Loss: {min_loss:.6f})")
                else:
                    logger.error("Could not locate best model folder. Using provided path.")
        else:
            logger.warning("Could not determine best epoch from logs. Using provided path.")

    logger.info(f"--- Starting Evaluation ---")
    logger.info(f"Model: {model_path}")
    logger.info(f"Data: {data_path}")
    logger.info(f"Min Tokens: {min_tokens}")

    inference = JTransInference(model_path)
    test_files = glob.glob(f"{data_path}/*.txt")
    
    if not test_files:
        logger.error("No test files found!")
        return

    #Build Function Database
    logger.info(f"Building Database from {len(test_files)} files...")
    
    # Structure: [ {'emb': vec, 'func_name': str, 'file': str}, ... ]
    db = []
    
    for fpath in tqdm(test_files, desc="Processing Files"):
        filename = os.path.basename(fpath)
        func_embs = inference.get_function_embeddings(fpath, min_tokens=min_tokens)
        
        for item in func_embs:
            # store the Function Name and the Filename (Compiler/Opt config)
            db.append({
                "vec": item["embedding"],
                "func_name": item["name"],
                "file": filename,
                "full_id": f"{filename}::{item['name']}"
            })

    if not db:
        logger.warning("No valid functions found (check min_tokens filter).")
        return

    logger.info(f"Database built. Total Functions: {len(db)}")
    
    # Similarity Search
    logger.info("Running Similarity Search...")
    
    k_values = cfg.get("k_values", [1, 5, 10])
    recall_k = {k: [] for k in k_values}
    mrr_list = []
    ndcg_list = []
    
    all_vecs = np.array([d["vec"] for d in db])
    
    for i, query in enumerate(tqdm(db, desc="Evaluating")):
        query_vec = query["vec"].reshape(1, -1)
        query_name = query["func_name"]
        query_file = query["file"]
        
        # Ground Truths: Same Function Name, Different File
        pos_indices = [
            idx for idx, candidate in enumerate(db)
            if candidate["func_name"] == query_name and candidate["file"] != query_file
        ]
        
        if not pos_indices:
            # If a function exists only in one file, Skip.
            continue
            
        # Select Candidates (Pool)
        if pool_size > 0 and pool_size < len(db):
            # Sample Random Negatives
            neg_indices = [idx for idx in range(len(db)) if idx not in pos_indices and idx != i]
            
            sample_size = min(len(neg_indices), pool_size)
            sampled_neg_indices = random.sample(neg_indices, sample_size)
            
            pool_indices = pos_indices + sampled_neg_indices
        else:
            # Full Search
            pool_indices = [idx for idx in range(len(db)) if idx != i]
            
        # Cosine Similarity against Pool
        pool_vecs = all_vecs[pool_indices]
        sims = cosine_similarity(query_vec, pool_vecs)[0] # Shape: [PoolSize]
        

        # Sort by similarity (High to Low)
        sorted_indices_local = np.argsort(sims)[::-1]
        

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
        logger.warning("No queries had valid ground truths for evaluation.")
        return

    avg_recall = {k: np.mean(v) for k, v in recall_k.items()}
    avg_mrr = np.mean(mrr_list)
    avg_ndcg = np.mean(ndcg_list)

    logger.info("\n=== EVALUATION RESULTS ===")
    logger.info(f"Model: {model_path}")
    for k, val in avg_recall.items():
        logger.info(f"Recall@{k}:  {val:.4f}")
    logger.info(f"MRR:        {avg_mrr:.4f}")
    logger.info(f"nDCG@10:    {avg_ndcg:.4f}")
    logger.info("==========================\n")

    csv_filename = cfg.get("output_csv", "evaluation_results.csv")
    
    
    experiment_dir = os.path.dirname(model_path)
    results_dir = os.path.join(experiment_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    full_csv_path = os.path.join(results_dir, csv_filename)
    
    header = ["Model"] + [f"Recall@{k}" for k in k_values] + ["MRR", "nDCG@10"]
    row = [model_path] + [avg_recall[k] for k in k_values] + [avg_mrr, avg_ndcg]
    
    try:
        with open(full_csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerow(row)
        logger.info(f"Saved results to: {full_csv_path}")
    except Exception as e:
        logger.error(f"Error saving CSV: {e}")

if __name__ == "__main__":
    calculate_metrics()
