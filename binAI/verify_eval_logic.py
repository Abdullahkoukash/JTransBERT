
import os
import sys
import logging
import torch
import numpy as np
from tqdm import tqdm
import random
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from binAI.src.evaluate_metrics import parse_filename
from binAI.src.inference import InferencePipeline
from binAI.src.config import Config

logging.basicConfig(level=logging.INFO, 
                    format='%(message)s',
                    handlers=[
                        logging.FileHandler("verify_log.txt", mode='w'),
                        logging.StreamHandler()
                    ])
logger = logging.getLogger("VerifyEval")

def verify_logic():
    logger.info("=== EVALUATION LOGIC VERIFICATION TOOL (LOGGING TO verify_log.txt) ===")
    
    project_root = "/Users/abdullah/Documents/Master/WS2526/BinAI/binary-BERT"
    data_path = os.path.join(project_root, "binAI/data/new_raw_data/val")
    model_path = os.path.join(project_root, "binAI/results/JTP_01/bert_model_ep2")
    
    if not os.path.exists(data_path):
        logger.error(f"CRITICAL: Data path {data_path} does not exist!")
        return

    files = [f for f in os.listdir(data_path) if f.endswith(".txt")]
    files.sort()
    
    logger.info(f"\n[1] Examining Files in {data_path}...")
    valid_files = []
    for f in files:
        parsed = parse_filename(f)
        if parsed:
            logger.info(f"  {f} -> Arch:{parsed[0]}, Comp:{parsed[1]}, Opt:{parsed[2]}, Bin:{parsed[3]}")
            valid_files.append(f)
    
    logger.info(f"\n[2] Running Inference on {len(valid_files)} files (taking first 3 if more)...")
    target_files = valid_files[:3]
    inference = InferencePipeline(model_path)
    
    db = []
    for filename in target_files:
        fpath = os.path.join(data_path, filename)
        arch, compiler, opt, binary_name = parse_filename(filename)
        funcs = inference.get_function_embeddings(fpath, min_tokens=10)
        logger.info(f"  File {filename}: Found {len(funcs)} functions")
        
        for item in funcs:
            db.append({
                "vec": item["embedding"],
                "func_name": item["name"],
                "file": filename,
                "arch": arch,
                "compiler": compiler,
                "opt": opt,
                "binary": binary_name,
                "full_id": f"{filename}::{item['name']}"
            })


    
    curl_funcs = [d for d in db if "curl" in d['binary']]
    
    if not curl_funcs:
        logger.warning("No 'curl' functions found. Picking from all.")
        candidates_pool = db
    else:
        candidates_pool = curl_funcs
        
    num_samples = min(5, len(candidates_pool))
    sampled_queries = random.sample(candidates_pool, num_samples)
    
    logger.info(f"\n[3] STARTING LOGIC & EMBEDDING QUALITY CHECK FOR {num_samples} RANDOM FUNCTIONS")
    
    for i, query in enumerate(sampled_queries):
        logger.info(f"\n--- TEST CASE {i+1}/{num_samples} ---")
        logger.info(f"QUERY: {query['func_name']} ({query['compiler']}, {query['arch']}, {query['opt']})")
        
        query_vec = query["vec"].reshape(1, -1)
        gt_found = 0
        best_gt_sim = -1.0
        
        gt_candidates = []
        for idx, candidate in enumerate(db):
            if candidate["full_id"] == query["full_id"]: continue
            
            is_name_match = candidate['func_name'] == query['func_name']
            is_arch_match = candidate['arch'] == query['arch']
            is_opt_match = candidate['opt'] == query['opt']
            is_bin_match = candidate['binary'] == query['binary']
            is_comp_diff  = candidate['compiler'] != query['compiler']
            
            is_gt = (is_name_match and is_arch_match and is_opt_match and is_bin_match and is_comp_diff)
            
            if is_gt:
                cand_vec = candidate["vec"].reshape(1, -1)
                sim = cosine_similarity(query_vec, cand_vec)[0][0]
                gt_candidates.append((candidate, sim))
                if sim > best_gt_sim: best_gt_sim = sim
                gt_found += 1
                logger.info(f"   GT FOUND: {candidate['file']} :: {candidate['func_name']}")
                logger.info(f"     -> Similarity: {sim:.4f}")

        if gt_found == 0:
            logger.warning("   No GT found.")
            continue
            
        negatives = [d for d in db if d["binary"] != query["binary"]]
        if not negatives:
            negatives = [d for d in db if d["full_id"] != query["full_id"] and d["func_name"] != query["func_name"]]
            
        if negatives:
            neg = random.choice(negatives)
            neg_vec = neg["vec"].reshape(1, -1)
            neg_sim = cosine_similarity(query_vec, neg_vec)[0][0]
            
            logger.info(f"  RANDOM NEG: {neg['file']} :: {neg['func_name']}")
            logger.info(f"     -> Similarity: {neg_sim:.4f}")
            
            diff = best_gt_sim - neg_sim
            logger.info(f"   DELTA (GT - NEG): {diff:.4f}")
            if diff > 0.1:
                logger.info("     -> LOOKS GOOD! GT is clearly closer.")
            elif diff > 0:
                logger.info("     -> OKAY, GT is closer but margin is small.")
            else:
                logger.warning("     -> WARNING: Random negative is closer than GT!")

    logger.info("\n VERIFICATION FINISHED.")

if __name__ == "__main__":
    verify_logic()
