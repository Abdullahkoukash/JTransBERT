import argparse
import sys
import os

# Füge src zum Pfad hinzu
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
    eval_parser.add_argument(
        "--use_jtrans", action="store_true"
    )  # Wichtig für Modell-Laden

    # 3. METRICS Command (Full Dataset Evaluation)
    metrics_parser = subparsers.add_parser(
        "metrics", help="Berechnet Precision, MRR, nDCG"
    )
    metrics_parser.add_argument("--model", type=str, default="./output/bert_model")
    # FIX: Auch metrics braucht dieses Argument, damit die Architektur korrekt geladen wird
    metrics_parser.add_argument(
        "--use_jtrans",
        action="store_true",
        help="Setzen, falls Checkpoint JTrans nutzt",
    )

    args = parser.parse_args()

    # --- FIX: Sicherer Zugriff auf use_jtrans ---
    # Falls ein Command das Argument nicht hat, nehmen wir False an
    Config.USE_JTRANS = getattr(args, "use_jtrans", False)

    if args.command == "train":
        print(f"Modus: Training | JTrans: {Config.USE_JTRANS}")
        run_training()

    elif args.command == "sim":
        evaluate_similarity(args.file1, args.file2, args.model)

    elif args.command == "metrics":
        print(f"Modus: Metrics Evaluation | JTrans-Architektur: {Config.USE_JTRANS}")
        calculate_metrics(args.model)


if __name__ == "__main__":
    main()
