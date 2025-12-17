import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import BertTokenizerFast
from src.config import Config
from src.utils import AssemblyNormalizer

# ==========================================
# KONFIGURATION
# ==========================================
# Wo liegen deine Daten? (Wir schauen in Train & Val)
SEARCH_DIRS = [Config.TRAIN_DIR, Config.VAL_DIR, Config.TEST_DIR]
# Falls du einen "Raw" Ordner hast, wo noch alles unsortiert liegt, füge ihn hier hinzu:
# SEARCH_DIRS.append("../data/new_raw_data/all_projects")

OUTPUT_RAW_CSV = "dataset_functions_raw.csv"
OUTPUT_SUMMARY_CSV = "dataset_projects_summary.csv"


def get_project_name(filename):
    """
    Versucht, den Projektnamen aus dem Dateinamen zu erraten.
    Beispiel: 'x64-clang-3.5-O0_curl.asm.txt' -> 'curl'
    """
    base = os.path.basename(filename)
    base = base.replace(".asm.txt", "").replace(".txt", "")

    # Heuristik: Projektname steht oft nach dem letzten Unterstrich
    if "_" in base:
        return base.split("_")[-1]
    return base


def analyze_data():
    print(f"\n{'#' * 60}")
    print(f" DATASET ANALYSIS TOOL (CSV EXPORT)")
    print(f"{'#' * 60}\n")
#    Config.TOKENIZER_PATH = r"./MLM_JTRANS_OPT/tokenizer"    
    	
    if not os.path.exists(Config.TOKENIZER_PATH):
        print(
            "FEHLER: Kein Tokenizer gefunden. Bitte erst Training/Pipeline kurz starten."
        )
        return

    print("Lade Tokenizer...")
    tokenizer = BertTokenizerFast.from_pretrained(Config.TOKENIZER_PATH)
    normalizer = AssemblyNormalizer()

    # Alle Dateien sammeln
    all_files = []
    for d in SEARCH_DIRS:
        if os.path.exists(d):
            all_files.extend(glob.glob(os.path.join(d, "*.txt")))

    if not all_files:
        print("Keine .txt Dateien gefunden!")
        return

    print(f"Analysiere {len(all_files)} Dateien in {SEARCH_DIRS}...")

    stats = []

    # Iteration durch alle Dateien
    for filepath in tqdm(all_files, desc="Scanning Files"):
        project = get_project_name(filepath)
        filename = os.path.basename(filepath)

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception as e:
            print(f"Fehler beim Lesen von {filename}: {e}")
            continue

        lines = content.splitlines()
        current_func_tokens = 0
        in_func = False
        func_id = 0  # Zähler für Funktionen innerhalb einer Datei

        for line in lines:
            if line.startswith("### FUNC:"):
                in_func = True
                current_func_tokens = 1  # [CLS]
                func_id += 1

            elif line.startswith("### ENDFUNC"):
                in_func = False
                current_func_tokens += 1  # [SEP]

                stats.append(
                    {
                        "project": project,
                        "file": filename,
                        "func_id": func_id,
                        "length": current_func_tokens,
                    }
                )

            elif in_func:
                # Schnell-Tokenisierung (Schätzung)
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    mnem = normalizer.normalize_keep_numbers(parts[1])
                    # Wir nutzen hier den echten Tokenizer für Präzision,
                    # auch wenn es etwas langsamer ist als split()
                    text_to_tok = mnem
                    if len(parts) > 2:
                        text_to_tok += " " + normalizer.normalize_keep_numbers(parts[2])

                    ids = tokenizer(text_to_tok, add_special_tokens=False)["input_ids"]
                    current_func_tokens += len(ids)

    # ==========================================
    # AUSWERTUNG & EXPORT
    # ==========================================
    df = pd.DataFrame(stats)

    if df.empty:
        print("Keine Funktionen gefunden.")
        return

    # 1. Rohdaten speichern
    print(f"\n-> Speichere Rohdaten in '{OUTPUT_RAW_CSV}'...")
    df.to_csv(OUTPUT_RAW_CSV, index=False)

    print(f"\n{'=' * 80}")
    print(f"GESAMT STATISTIK ({len(df)} Funktionen)")
    print(f"{'=' * 80}")
    print(df["length"].describe(percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]))

    waste_512 = (512 - df[df["length"] <= 512]["length"]).sum()
    total_slots_512 = len(df) * 512
    waste_percent = (waste_512 / total_slots_512) * 100

    print(f"\nBei MAX_LEN = 512:")
    print(
        f"- Abgeschnitten (>512): {len(df[df['length'] > 512])} ({len(df[df['length'] > 512]) / len(df):.2%})"
    )
    print(f"- Padding-Waste:        {waste_percent:.2f}%")

    # 2. Projekt-Vergleich
    print(f"\n{'=' * 80}")
    print(f"PROJEKT ZUSAMMENFASSUNG")
    print(f"{'=' * 80}")

    proj_stats = (
        df.groupby("project")["length"]
        .agg(
            Count="count",
            Mean="mean",
            Median="median",
            Max="max",
            P95=lambda x: np.percentile(x, 95),
        )
        .sort_values("Count", ascending=False)
    )

    print(proj_stats.head(15).to_string())

    # 3. Zusammenfassung speichern
    print(f"\n-> Speichere Projekt-Statistiken in '{OUTPUT_SUMMARY_CSV}'...")
    proj_stats.to_csv(OUTPUT_SUMMARY_CSV)

    print(f"\nFERTIG! Du kannst die CSV-Dateien jetzt in Excel öffnen.")


if __name__ == "__main__":
    analyze_data()
