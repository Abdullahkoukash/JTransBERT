import argparse
import sys
import os
import shutil 

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.train import run_training
from src.evaluate import evaluate_similarity
from src.evaluate_metrics import calculate_metrics
from src.config import Config


def main():
    parser = argparse.ArgumentParser(description="BERT/JTrans Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. TRAIN Command
    train_parser = subparsers.add_parser("train", help="Start pretraining")

    # 2. EVAL Command (Single Pair)
    eval_parser = subparsers.add_parser(
        "sim", help="Calculates similarity between 2 files"
    )
    eval_parser.add_argument("file1", type=str)
    eval_parser.add_argument("file2", type=str)
    eval_parser.add_argument("--model", type=str, default="./output/bert_model")

    metrics_parser = subparsers.add_parser(
        "metrics", help="Calculates Precision, MRR, nDCG"
    )
    metrics_parser.add_argument("--model", type=str, default="./output/bert_model")

    args = parser.parse_args()

    if args.command == "train":
        mlm_status = "ENABLED" if getattr(Config, "ENABLE_MLM", True) else "DISABLED (JTP ONLY)"
        print(f"Mode: Training | JTrans: {Config.USE_JTRANS} | MLM: {mlm_status}")

        try:
            os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

            src_config_path = os.path.join(
                os.path.dirname(__file__), "src", "config.py"
            )
            dst_config_path = os.path.join(Config.OUTPUT_DIR, "train_config.py")

            shutil.copy(src_config_path, dst_config_path)
            print(f"-> Configuration saved to: {dst_config_path}")

        except Exception as e:
            print(f"WARNING: Could not save config.py: {e}")

        run_training()

    elif args.command == "sim":
        evaluate_similarity(args.file1, args.file2, args.model)

    elif args.command == "metrics":
        print(f"Mode: Metrics Evaluation | JTrans Architecture: {Config.USE_JTRANS}")
        calculate_metrics(args.model)


if __name__ == "__main__":
    main()
