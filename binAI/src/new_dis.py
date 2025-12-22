import angr
import sys
import os
import logging


logging.getLogger("angr").setLevel(logging.CRITICAL)
logging.getLogger("cle").setLevel(logging.CRITICAL)
logging.getLogger("claripy").setLevel(logging.CRITICAL)
logging.getLogger("ailment").setLevel(logging.CRITICAL)


ECHTER_PFAD_ZU_DATASET = "../data/Dataset-1"
OUTPUT_DIR_BASE = "../data/new_raw_data"

SPLIT_FILES = {
    #"train": "../data/splits/train_files.txt",
     #  "val": "../data/splits/val_files.txt",
     "test": "../data/splits/test_files.txt",
}

logging.getLogger("angr").setLevel(logging.ERROR)
logging.getLogger("cle").setLevel(logging.ERROR)


def resolve_path(path_from_list):
    """
    Finds the real path to the file, regardless of what's in the text file.
    """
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
    """Checks for ELF Magic Bytes (filters shell scripts/text files)"""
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
    print(f"[*] Starting Split: {split_name.upper()}")
    print(f"[*] Reading from: {list_file}")
    print(f"{'=' * 60}")

    if not os.path.exists(list_file):
        print(f"[ERROR] List not found: {list_file}")
        return

    with open(list_file, "r") as f:
        raw_paths = [l.strip() for l in f if l.strip()]

    count_ok = 0
    count_skip = 0
    count_miss = 0

    for i, raw_path in enumerate(raw_paths):
        real_path = resolve_path(raw_path)

        if not real_path:
            count_miss += 1
            continue

        filename = os.path.basename(real_path)
        output_txt = os.path.join(output_dir, filename + ".asm.txt")

        if os.path.exists(output_txt) and os.path.getsize(output_txt) > 0:
            count_ok += 1
            continue

        if not is_elf_binary(real_path):
            count_skip += 1
            continue

        try:
            proj = angr.Project(real_path, auto_load_libs=False)

            cfg = proj.analyses.CFGFast(normalize=True)

            with open(output_txt, "w", encoding="utf-8") as out_f:
                sorted_functions = sorted(
                    cfg.kb.functions.items(), key=lambda item: item[0]
                )

                for func_addr, func in sorted_functions:
                    if func.is_syscall or func.is_simprocedure:
                        continue

                    out_f.write(f"### FUNC: {func.name}\n")

                    sorted_blocks = sorted(func.blocks, key=lambda b: b.addr)

                    for block in sorted_blocks:
                        try:
                            if block.capstone:
                                for insn in block.capstone.insns:
                                    line = f"{hex(insn.address)}\t{insn.mnemonic}\t{insn.op_str}\n"
                                    out_f.write(line)

                                out_f.write("\n")
                        except Exception:
                            continue

                    # Write FOOTER
                    out_f.write("### ENDFUNC\n\n")

            count_ok += 1

        except Exception as e:
            print(f"\n[ERROR] at {filename}: {e}")
            if os.path.exists(output_txt):
                os.remove(output_txt)

        if (i + 1) % 50 == 0:
            print(
                f"Progress {split_name}: {i + 1}/{len(raw_paths)} | OK: {count_ok} | Scripts skipped: {count_skip}"
            )

    print(f"--- FINISHED {split_name} ---")
    print(f"Total Processed/Existing: {count_ok}")
    print(f"Skipped (Not ELF): {count_skip}")
    print(f"Missing Files: {count_miss}")


if __name__ == "__main__":
    if not os.path.exists(ECHTER_PFAD_ZU_DATASET):
        print(f"WARNING: Dataset path does not exist: {ECHTER_PFAD_ZU_DATASET}")
        print("Please adjust ECHTER_PFAD_ZU_DATASET variable at the top of the script!")
        sys.exit(1)

    for split_name, list_file_path in SPLIT_FILES.items():
        process_file_list(list_file_path, split_name)
