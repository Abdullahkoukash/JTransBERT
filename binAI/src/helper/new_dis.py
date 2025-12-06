import angr
import sys
import os
import logging


logging.getLogger("angr").setLevel(logging.CRITICAL)
logging.getLogger("cle").setLevel(logging.CRITICAL)
logging.getLogger("claripy").setLevel(logging.CRITICAL)
logging.getLogger("ailment").setLevel(logging.CRITICAL)


# --- KONFIGURATION ---
ECHTER_PFAD_ZU_DATASET = (
    "../data/Dataset-1"
)
OUTPUT_DIR_BASE = "../data/new_raw_data"

SPLIT_FILES = {
    "train": "../data/splits/train_files.txt",
#    "val": "../data/splits/val_files.txt",
#    "test": "../data/splits/test_files.txt",
}

# Angr Logging unterdrücken, damit die Konsole sauber bleibt
logging.getLogger("angr").setLevel(logging.ERROR)
logging.getLogger("cle").setLevel(logging.ERROR)


def resolve_path(path_from_list):
    """
    Findet den echten Pfad zur Datei, egal was in der Textdatei steht.
    """
    clean_path = path_from_list.strip()

    # Wenn "Dataset-1" im Pfad vorkommt, Pfad reparieren
    if "Dataset-1" in clean_path:
        relativer_teil = clean_path.split("Dataset-1")[-1].strip(os.sep)
        neuer_pfad = os.path.join(ECHTER_PFAD_ZU_DATASET, relativer_teil)
        if os.path.exists(neuer_pfad):
            return neuer_pfad

    # Fallback: Pfad existiert direkt
    if os.path.exists(clean_path):
        return clean_path

    return None


def is_elf_binary(filepath):
    """Prüft auf ELF Magic Bytes (filtert Shell-Skripte/Textdateien)"""
    try:
        if os.path.isdir(filepath):
            return False
        with open(filepath, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except:
        return False


def process_file_list(list_file, split_name):
    output_dir = os.path.join(OUTPUT_DIR_BASE, split_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"[*] Starte Split: {split_name.upper()}")
    print(f"[*] Lesen von: {list_file}")
    print(f"{'=' * 60}")

    if not os.path.exists(list_file):
        print(f"[FEHLER] Liste nicht gefunden: {list_file}")
        return

    with open(list_file, "r") as f:
        raw_paths = [l.strip() for l in f if l.strip()]

    count_ok = 0
    count_skip = 0
    count_miss = 0

    for i, raw_path in enumerate(raw_paths):
        # 1. Pfad auflösen
        real_path = resolve_path(raw_path)

        if not real_path:
            count_miss += 1
            # Optional: Loggen, welche fehlen
            # print(f"Missing: {raw_path}")
            continue

        # Zieldatei bestimmen (z.B. binaryname.asm.txt)
        filename = os.path.basename(real_path)
        # Wir nennen es .asm.txt, damit klar ist, dass es Text ist, aber Code enthält
        output_txt = os.path.join(output_dir, filename + ".asm.txt")

        # 2. Resume Feature (Überspringen, wenn Output schon existiert und nicht leer ist)
        if os.path.exists(output_txt) and os.path.getsize(output_txt) > 0:
            count_ok += 1  # Zählen wir als erledigt
            continue

        # 3. Binary Check (Keine Shellscripte analysieren)
        if not is_elf_binary(real_path):
            count_skip += 1
            continue

        try:
            # --- ANGR ANALYSE (Notebook Logik) ---
            
            # Projekt laden
            proj = angr.Project(real_path, auto_load_libs=False)
            
            # CFG erstellen (normalize=True hilft bei überlappenden Blöcken)
            cfg = proj.analyses.CFGFast(normalize=True)

            with open(output_txt, "w", encoding="utf-8") as out_f:
                
                # Funktionen sortiert nach Adresse abrufen
                # cfg.kb.functions.items() liefert (address, function_object)
                sorted_functions = sorted(cfg.kb.functions.items(), key=lambda item: item[0])

                for func_addr, func in sorted_functions:
                    # Filter: Wir überspringen SimProcedures (interne Angr-Hooks) und Syscalls,
                    # wenn sie keinen echten Code im Binary haben.
                    if func.is_syscall or func.is_simprocedure:
                        continue
                    
                    # HEADER schreiben
                    out_f.write(f"### FUNC: {func.name}\n")

                    # Blöcke innerhalb der Funktion sortieren
                    sorted_blocks = sorted(func.blocks, key=lambda b: b.addr)

                    for block in sorted_blocks:
                        try:
                            # Capstone Disassembly holen
                            if block.capstone:
                                for insn in block.capstone.insns:
                                    # FORMATIERUNG: Adresse <Tab> Mnemonic <Tab> Operands
                                    # Beispiel: 0x4005b6    mov    rbp, rsp
                                    line = f"{hex(insn.address)}\t{insn.mnemonic}\t{insn.op_str}\n"
                                    out_f.write(line)
                                
                                # Leerzeile nach jedem Block (Visuelle Trennung wie im Notebook)
                                out_f.write("\n")
                        except Exception:
                            # Falls ein Block kaputt ist (kommt bei Obfuscation vor), weiter
                            continue

                    # FOOTER schreiben
                    out_f.write("### ENDFUNC\n\n")

            count_ok += 1

        except Exception as e:
            print(f"\n[FEHLER] bei {filename}: {e}")
            # Datei löschen, falls sie halb geschrieben wurde, damit Resume sie neu macht
            if os.path.exists(output_txt):
                os.remove(output_txt)

        # Fortschrittsanzeige alle 50 Dateien
        if (i + 1) % 50 == 0:
            print(f"Progress {split_name}: {i + 1}/{len(raw_paths)} | OK: {count_ok} | Skripte skipped: {count_skip}")

    print(f"--- FERTIG {split_name} ---")
    print(f"Total Processed/Existing: {count_ok}")
    print(f"Skipped (Not ELF): {count_skip}")
    print(f"Missing Files: {count_miss}")


if __name__ == "__main__":
    # Überprüfen, ob Dataset-Pfad stimmt
    if not os.path.exists(ECHTER_PFAD_ZU_DATASET):
        print(f"WARNUNG: Dataset-Pfad existiert nicht: {ECHTER_PFAD_ZU_DATASET}")
        print("Bitte Variable ECHTER_PFAD_ZU_DATASET oben im Skript anpassen!")
        sys.exit(1)

    for split_name, list_file_path in SPLIT_FILES.items():
        process_file_list(list_file_path, split_name)
