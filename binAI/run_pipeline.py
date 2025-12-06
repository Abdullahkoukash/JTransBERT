import argparse
import sys
import os
import shutil  # <--- NEU: Zum Kopieren von Dateien

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.train import run_training
from src.evaluate import evaluate_similarity
from src.evaluate_metrics import calculate_metrics
from src.config import Config


def main():
    parser = argparse.ArgumentParser(description="BERT/JTrans Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. TRAIN Command
    train_parser = subparsers.add_parser("train", help="Startet das Pretraining")
    train_parser.add_argument(
        "--use_jtrans",
        action="store_true",
        help="Aktiviert JTrans (Jump Target Prediction)",
    )

    # 2. EVAL Command (Single Pair)
    eval_parser = subparsers.add_parser(
        "sim", help="Berechnet Similarity zwischen 2 Dateien"
    )
    eval_parser.add_argument("file1", type=str)
    eval_parser.add_argument("file2", type=str)
    eval_parser.add_argument("--model", type=str, default="./output/bert_model")
    eval_parser.add_argument("--use_jtrans", action="store_true")

    metrics_parser = subparsers.add_parser(
        "metrics", help="Berechnet Precision, MRR, nDCG"
    )
    metrics_parser.add_argument("--model", type=str, default="./output/bert_model")
    metrics_parser.add_argument(
        "--use_jtrans",
        action="store_true",
        help="Setzen, falls Checkpoint JTrans nutzt",
    )

    args = parser.parse_args()

    Config.USE_JTRANS = getattr(args, "use_jtrans", False)

    if args.command == "train":
        print(f"Modus: Training | JTrans: {Config.USE_JTRANS}")

        try:
            os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

            src_config_path = os.path.join(
                os.path.dirname(__file__), "src", "config.py"
            )
            dst_config_path = os.path.join(Config.OUTPUT_DIR, "train_config.py")

            shutil.copy(src_config_path, dst_config_path)
            print(f"-> Konfiguration gesichert unter: {dst_config_path}")

        except Exception as e:
            print(f"WARNUNG: Konnte config.py nicht sichern: {e}")

        run_training()

    elif args.command == "sim":
        evaluate_similarity(args.file1, args.file2, args.model)

    elif args.command == "metrics":
        print(f"Modus: Metrics Evaluation | JTrans-Architektur: {Config.USE_JTRANS}")
        calculate_metrics(args.model)


if __name__ == "__main__":
    main()
