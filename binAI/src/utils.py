# src/utils.py
import re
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
    def __init__(self, num_jump_classes=512):
        self.JUMP_MNEMONICS = {
            "jmp",
            "call",
            "ret",
            "je",
            "jz",
            "jne",
            "jnz",
            "jg",
            "jge",
            "jl",
            "jle",
            "ja",
            "jae",
            "jb",
            "jbe",
            "loop",
            "loope",
            "loopne",
        }

        # --- STANDARD: UPPERCASE ---
        self.TOK_LOC = "[LOC]"
        self.TOK_CONST = "[CONST]"
        self.TOK_STR = "[STR]"
        self.TOK_FUNC = "[FUNC]"

        # Jumps also uppercase: [JUMP_0], [JUMP_1]...
        self.JUMP_TOKENS = [f"[JUMP_{i}]" for i in range(num_jump_classes)]

        self.ALL_SPECIAL_TOKENS = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            self.TOK_LOC,
            self.TOK_CONST,
            self.TOK_STR,
            self.TOK_FUNC,
        ] + self.JUMP_TOKENS

    def _clean_basics(self, text):
        text = text.lower()

        # Ex: "mov rax, [rbx]" -> "mov rax  rbx "
        text = text.replace("[", " ").replace("]", " ")

        for char in [",", "+", "*", ":", "(", ")"]:
            text = text.replace(char, " ")
        return " ".join(text.split())

    def normalize_for_tokenizer_training(self, text):
        text = self._clean_basics(text)
        # Hex and Numbers -> [CONST]
        text = re.sub(r"-?0x[0-9a-f]+", self.TOK_CONST, text)
        text = re.sub(r"\b\d+\b", self.TOK_CONST, text)
        return text

    def normalize_keep_numbers(self, text):
        return self._clean_basics(text)

    def is_jump(self, mnemonic):
        return mnemonic.strip().lower() in self.JUMP_MNEMONICS
