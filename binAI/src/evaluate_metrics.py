import glob
import os
import csv
import yaml
import numpy as np
import random
import torch
import torch.nn.functional as F
from tqdm import tqdm
from .inference import InferencePipeline
from .analyze_tensorboard import find_best_epoch
from .utils import setup_logger

logger = setup_logger("Evaluate")
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "inference_config.yaml")


def parse_filename(filename):
    """
    Parse filename to extract metadata for cross-compiler evaluation.
    Expected format: x64-clang-3.5-O0_clamconf.asm.txt
    
    Returns: (arch, compiler, opt, binary_name) or None if parsing fails
    """
    try:
        # Remove extensions: .asm.txt or .txt
        base = filename.replace(".asm.txt", "").replace(".txt", "")
        
        # Split by underscore: ['x64-clang-3.5-O0', 'clamconf']
        parts = base.split("_")
        if len(parts) < 2:
            return None
            
        binary_name = parts[-1]  # e.g., 'clamconf'
        prefix = "_".join(parts[:-1])  # e.g., 'x64-clang-3.5-O0'
        
        # Split prefix by dash: ['x64', 'clang', '3.5', 'O0']
        prefix_parts = prefix.split("-")
        if len(prefix_parts) < 3:
            return None
        
        arch = prefix_parts[0]  # e.g., 'x64'
        compiler = prefix_parts[1]  # e.g., 'clang' or 'gcc'
        opt = prefix_parts[-1]  # e.g., 'O0', 'O1', 'O2', 'O3'
        
        return (arch, compiler, opt, binary_name)
    except Exception:
        return None


def load_config():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def calculate_metrics():
    cfg = load_config()
    model_path = cfg["model_path"]
    data_path = cfg["data_path"]
    min_tokens = cfg.get("min_func_tokens", 10)
    pool_size = cfg.get("pool_size", -1)

    # Auto-select best model from tensorboard logs
    runs_dir = os.path.join(model_path, "runs")
    if os.path.exists(runs_dir):
        logger.info(
            f"Detected Experiment Root at {model_path}. Auto-selecting best model..."
        )
        best_ep, min_loss = find_best_epoch(runs_dir)

        if best_ep is not None:
            auto_path = os.path.join(model_path, f"bert_model_ep{best_ep + 1}")
            if os.path.exists(auto_path):
                logger.info(f"Selected: {auto_path} (Loss: {min_loss:.6f})")
                model_path = auto_path
            else:
                logger.warning(f"Best epoch folder not found, using provided path")
        else:
            logger.warning("Could not determine best epoch, using provided path")

    logger.info(f"--- Starting Evaluation ---")
    logger.info(f"Model: {model_path}")
    logger.info(f"Data: {data_path}")
    logger.info(f"Min Tokens: {min_tokens}")

    inference = InferencePipeline(model_path)
    test_files = sorted(glob.glob(f"{data_path}/*.txt"))

    if not test_files:
        logger.error("No test files found!")
        return

    logger.info(f"Building Database from {len(test_files)} files...")

    db = []
    skipped_files = 0
    for fpath in tqdm(test_files, desc="Processing Files"):
        filename = os.path.basename(fpath)
        parsed = parse_filename(filename)
        
        if parsed is None:
            logger.warning(f"Could not parse filename: {filename}, skipping...")
            skipped_files += 1
            continue
            
        arch, compiler, opt, binary_name = parsed
        func_embs = inference.get_function_embeddings(fpath, min_tokens=min_tokens)

        for item in func_embs:
            db.append(
                {
                    "vec": item["embedding"],
                    "func_name": item["name"],
                    "file": filename,
                    "arch": arch,
                    "compiler": compiler,
                    "opt": opt,
                    "binary": binary_name,
                    "full_id": f"{filename}::{item['name']}",
                }
            )

    if skipped_files > 0:
        logger.info(f"Skipped {skipped_files} files due to unparseable filenames")

    if not db:
        logger.warning("No valid functions found (check min_tokens filter)")
        return

    logger.info(f"Database built. Total Functions: {len(db)}")
    
    k_values = cfg.get("k_values", [1, 5, 10])
    ndcg_k_config = cfg.get("ndcg_k", [10])  # Default to nDCG@10 if not specified
    
    # Support both single pool_size and list of pool_sizes
    pool_sizes = cfg.get("pool_sizes", None)
    if pool_sizes is None:
        pool_sizes = [cfg.get("pool_size", -1)]
    
    # GPU acceleration for cosine similarity
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using {device} for similarity computation")
    all_vecs = torch.tensor(np.array([d["vec"] for d in db]), dtype=torch.float32, device=device)
    all_vecs = F.normalize(all_vecs, p=2, dim=1)  # Pre-normalize for faster cosine sim

    # Pre-compute ground truth indices for each query (reusable across pool sizes)
    logger.info("Pre-computing ground truth indices...")
    gt_cache = []
    for i, query in enumerate(db):
        pos_indices = [
            idx for idx, c in enumerate(db)
            if c["func_name"] == query["func_name"]
            and c["arch"] == query["arch"]
            and c["opt"] == query["opt"]
            and c["binary"] == query["binary"]
            and c["compiler"] != query["compiler"]
        ]
        gt_cache.append(pos_indices)

    # Results storage for all pool sizes
    all_results = []

    for pool_size in pool_sizes:
        logger.info(f"\n--- Evaluating with pool_size={pool_size} ---")
        
        recall_k = {k: [] for k in k_values}
        mrr_list = []
        # Support dynamic nDCG K values. Map -1 to "All" string key.
        ndcg_storage = {k if k != -1 else "All": [] for k in ndcg_k_config}

        for i, query in enumerate(tqdm(db, desc=f"Pool={pool_size}")):
            pos_indices = gt_cache[i]
            if not pos_indices:
                continue

            # Build candidate pool
            if pool_size > 0 and pool_size < len(db):
                neg_indices = [idx for idx in range(len(db)) if idx not in pos_indices and idx != i]
                sample_size = min(len(neg_indices), pool_size)
                pool_indices = pos_indices + random.sample(neg_indices, sample_size)
            else:
                pool_indices = [idx for idx in range(len(db)) if idx != i]

            pool_vecs = all_vecs[pool_indices]
            query_tensor = all_vecs[i:i+1]
            sims = (query_tensor @ pool_vecs.T).squeeze(0).cpu().numpy()

            sorted_indices_local = np.lexsort((np.arange(len(sims)), -sims))
            pos_set = set(pos_indices)
            is_hit = [1 if pool_indices[idx] in pos_set else 0 for idx in sorted_indices_local]

            # Recall@K
            for k in k_values:
                recall_k[k].append(1 if sum(is_hit[:k]) > 0 else 0)

            # MRR
            try:
                first_hit_rank = is_hit.index(1) + 1
                mrr_list.append(1.0 / first_hit_rank)
            except ValueError:
                mrr_list.append(0.0)

            # nDCG@K Helper
            def compute_ndcg(k_val):
                dcg = sum(1.0 / np.log2(idx + 2) for idx, rel in enumerate(is_hit[:k_val]) if rel == 1)
                num_pos = min(len(pos_indices), k_val)
                idcg = sum(1.0 / np.log2(idx + 2) for idx in range(num_pos))
                return dcg / idcg if idcg > 0 else 0.0

            # Compute configured nDCG metrics
            for k in ndcg_k_config:
                if k == -1:
                    ndcg_storage["All"].append(compute_ndcg(len(is_hit)))
                else:
                    ndcg_storage[k].append(compute_ndcg(k))

        if not mrr_list:
            logger.warning(f"No queries had valid ground truths for pool_size={pool_size}")
            continue

        avg_recall = {k: np.mean(v) for k, v in recall_k.items()}
        avg_mrr = np.mean(mrr_list)
        avg_ndcg = {k: np.mean(v) for k, v in ndcg_storage.items()}

        logger.info(f"=== Results (pool_size={pool_size}) ===")
        for k, val in avg_recall.items():
            logger.info(f"Recall@{k}:  {val:.4f}")
        logger.info(f"MRR:        {avg_mrr:.4f}")
        for k, val in avg_ndcg.items():
            logger.info(f"nDCG@{k}:    {val:.4f}")

        all_results.append({
            "pool_size": pool_size,
            **{f"Recall@{k}": avg_recall[k] for k in k_values},
            "MRR": avg_mrr,
            **{f"nDCG@{k}": avg_ndcg[k] for k in avg_ndcg}
        })

    # Save combined results
    experiment_dir = os.path.dirname(model_path)
    results_dir = os.path.join(experiment_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, cfg.get("output_csv", "evaluation_results.csv"))
    
    # Dynamic header based on config
    ndcg_keys = sorted([k for k in ndcg_k_config if k != -1])
    if -1 in ndcg_k_config: 
        ndcg_keys.append("All")
        
    header = ["Model", "PoolSize"] + [f"Recall@{k}" for k in k_values] + ["MRR"] + [f"nDCG@{k}" for k in ndcg_keys]

    try:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for res in all_results:
                row = [
                    model_path, 
                    res["pool_size"]
                ] + [res[f"Recall@{k}"] for k in k_values] + [
                    res["MRR"]] + [res[f"nDCG@{k}"] for k in ndcg_keys]
                
                writer.writerow(row)
        logger.info(f"\nSaved all results to: {csv_path}")
    except Exception as e:
        logger.error(f"Error saving CSV: {e}")


if __name__ == "__main__":
    calculate_metrics()

