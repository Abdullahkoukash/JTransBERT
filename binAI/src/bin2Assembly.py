import angr
import os
import sys
import cle
import logging

logging.getLogger("angr").setLevel(logging.ERROR)
logging.getLogger("cle").setLevel(logging.ERROR)

# --- KONFIGURATION ---
ECHTER_PFAD_ZU_DATASET = (
	"/home/k/koukash/Dataset-1"  
 # "/Users/abdullah/Documents/Master/WS2526/BinAI/JTrans/data/Dataset-1"
)

# Output Ordner
OUTPUT_DIR_BASE = "../data/function_data_x64"

SPLIT_FILES = {
   "train": "../data/splits/train_files.txt",
   "val": "../data/splits/val_files.txt",
   "test": "../data/splits/test_files.txt",
}

def resolve_path(path_from_list):
    """Findet den echten Pfad zur Datei."""
    clean_path = path_from_list.strip()
    if "Dataset-1" in clean_path:
        relativer_teil = clean_path.split("Dataset-1")[-1].strip(os.sep)
        neuer_pfad = os.path.join(ECHTER_PFAD_ZU_DATASET, relativer_teil)
        if os.path.exists(neuer_pfad):
            return neuer_pfad
    if os.path.exists(clean_path):
        return clean_path
    return None

def is_elf_binary(filepath):
    """Prüft auf ELF Magic Bytes."""
    try:
        if os.path.isdir(filepath): return False
        with open(filepath, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except:
        return False

def process_file_list(list_file, split_name):
    output_dir = os.path.join(OUTPUT_DIR_BASE, split_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"[*] Starte Extraktion (x64 Functions): {split_name.upper()}")
    print(f"{'=' * 60}")

    if not os.path.exists(list_file):
        print(f"[FEHLER] Liste nicht gefunden: {list_file}")
        return

    with open(list_file, "r") as f:
        raw_paths = [l.strip() for l in f if l.strip()]

    count_ok = 0
    
    for i, raw_path in enumerate(raw_paths):
        
        # 1. Filter: Nur x64 Dateien
        filename = os.path.basename(raw_path)
        if not filename.startswith("x64"):
            continue

        real_path = resolve_path(raw_path)
        if not real_path:
            continue

        output_txt = os.path.join(output_dir, filename + ".txt")

        # Resume: Überspringen, wenn Datei schon existiert
        if os.path.exists(output_txt) and os.path.getsize(output_txt) > 10:
            count_ok += 1
            continue

        if not is_elf_binary(real_path):
            continue

        try:
            # --- ANGR LOGIK ---
            p = angr.Project(real_path, auto_load_libs=False)
            
            # normalize=True ist wichtig für saubere Funktionen
            cfg = p.analyses.CFGFast(normalize=True)
            
            functions_found = 0
            file_content = []

            # 3. Traverse CFG via Functions
            for addr, func in cfg.functions.items():
                
                # --- FIX: Sicherer Check der Attribute ---
                # Wir nutzen getattr, falls das Attribut in deiner Version fehlt
                is_alignment = getattr(func, 'is_alignment', False)
                
                # Filter: Uninteressante Funktionen überspringen
                if func.is_plt or func.is_simprocedure or is_alignment:
                    continue
                
                if func.name in ['UnresolvableCallTarget', 'UnresolvableJumpTarget']:
                    continue

                functions_found += 1
                file_content.append(f"### FUNC: {func.name}")
                
                # Blöcke sortieren
                blocks = sorted(list(func.blocks), key=lambda b: b.addr)
                
                for block in blocks:
                    try:
                        if not block.capstone: 
                            continue
                            
                        for insn in block.capstone.insns:
                            # Format: ADRESSE <TAB> MNEMONIC <TAB> OPERANDEN
                            line = f"{hex(insn.address)}\t{insn.mnemonic}\t{insn.op_str}"
                            file_content.append(line)
                        
                        file_content.append("") # Leerzeile nach Block
                    except Exception:
                        continue 

                file_content.append("### ENDFUNC\n")

            # Schreiben
            if functions_found > 0 and len(file_content) > 0:
                with open(output_txt, "w") as out_f:
                    out_f.write("\n".join(file_content))
                count_ok += 1

        except Exception as e:
            print(f"[FEHLER] bei {filename}: {e}")
            pass

        # Status
        if (i + 1) % 50 == 0:
            print(f"Progress {split_name}: {i + 1}/{len(raw_paths)} -> OK (x64): {count_ok}")

    print(f"--- FERTIG {split_name} ---")
    print(f"Erfolgreich extrahiert: {count_ok}")

if __name__ == "__main__":
    for split, lst in SPLIT_FILES.items():
        process_file_list(lst, split)
