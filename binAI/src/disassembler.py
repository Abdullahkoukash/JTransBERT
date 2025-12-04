import angr
import sys
import os

def disassemble_binary(binary_path):
    print(f"--- Processing: {binary_path} ---")
    
    try:
        # Projekt laden (auto_load_libs=False spart Zeit und fokussiert auf die Main-Binary)
        proj = angr.Project(binary_path, auto_load_libs=False)
        
        # CFG (Control Flow Graph) erstellen, um Funktionen zu finden
        # CFGFast ist schneller, CFGEmulated ist genauer. Für reines Disassembly reicht meist Fast.
        cfg = proj.analyses.CFGFast(normalize=True)
        
    except Exception as e:
        print(f"ERROR loading binary {binary_path}: {e}")
        return

    # Funktionen nach Adresse sortieren, damit die Ausgabe chronologisch/linear wirkt
    # cfg.kb.functions.items() gibt (Adresse, Funktionsobjekt) zurück
    sorted_functions = sorted(cfg.kb.functions.items(), key=lambda item: item[0])

    for func_addr, func in sorted_functions:
        # Überspringe "interne" Angr-Funktionen, die keine echten Code-Bereiche sind
        if func.is_syscall:
            continue

        print(f"### FUNC: {func.name}")

        # Blöcke innerhalb der Funktion sortieren
        sorted_blocks = sorted(func.blocks, key=lambda b: b.addr)

        for block in sorted_blocks:
            try:
                # Capstone Disassembly abrufen
                # block.capstone.insns enthält die Instruktionen
                for insn in block.capstone.insns:
                    # Formatierung: Adresse (Hex) <Tab> Mnemonic <Tab> Operands
                    # Beispiel: 0x4936b8    sub    rsp, 8
                    addr_str = hex(insn.address)
                    print(f"{addr_str}\t{insn.mnemonic}\t{insn.op_str}")
                
                # Leerzeile nach jedem Block (wie im Beispiel gewünscht für die Struktur)
                print("") 
            except Exception:
                # Falls ein Block nicht disassembliert werden kann (z.B. Daten statt Code)
                continue

        print("### ENDFUNC\n")

def main():
    if len(sys.argv) < 2:
        print("Usage: python script.py <path_to_text_file_with_binary_paths>")
        sys.exit(1)

    list_file_path = sys.argv[1]

    if not os.path.exists(list_file_path):
        print(f"File not found: {list_file_path}")
        sys.exit(1)

    with open(list_file_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        binary_path = line.strip()
        # Leere Zeilen oder Kommentare überspringen
        if not binary_path or binary_path.startswith("#"):
            continue
            
        if os.path.exists(binary_path):
            disassemble_binary(binary_path)
        else:
            print(f"WARNING: Binary path does not exist: {binary_path}")

if __name__ == "__main__":
    main()
