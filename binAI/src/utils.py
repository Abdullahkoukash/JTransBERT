# src/utils.py
import re
import os
import logging


def setup_logger(name, log_file=None):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


class AssemblyNormalizer:
    """
    Implementiert Normalisierung basierend auf Slide 2.
    Fixes: Kleinschreibung (const) und Leerzeichen-Padding.
    """

    def normalize(self, mnemonic, op_str):
        text = f"{mnemonic} {op_str}"

        # 1. Lowercase
        text = text.lower()

        # 2. Bracket removal
        text = text.replace("[", " ").replace("]", " ")

        # 3. Comma replacement
        text = text.replace(",", " ")

        # 4. Constant Normalization (Hex & Numbers -> const)
        # Wir fügen Leerzeichen ein (' const '), damit es nicht an Registern klebt (z.B. "rbpconst")
        text = re.sub(r"-?0x[0-9a-fA-F]+", " const ", text)
        text = re.sub(r"\b\d+\b", " const ", text)

        # 5. Whitespace bereinigen (doppelte Leerzeichen weg)
        return " ".join(text.split())
