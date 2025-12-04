import unittest
import torch
import os
import shutil
from transformers import BertTokenizerFast

from config import Config
from src.utils import AssemblyNormalizer
from src.dataset import BinaryDataset
from src.model import JTransBERT


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """
        Wird EINMAL vor allen Tests ausgeführt.
        Wir erstellen hier Dummy-Dateien für die Tests.
        """
        print("\n=== Starte System-Tests ===")
        os.makedirs("test_data", exist_ok=True)

        # 1. Erstelle eine Dummy Assembly Datei
        # Zeile 0: Adresse 0x1000
        # Zeile 1: Adresse 0x1004, Springt zu 0x1000 (Distanz -1)
        cls.dummy_file = "test_data/dummy.txt"
        with open(cls.dummy_file, "w") as f:
            f.write("0x1000\tmov\teax, 1\n")
            f.write("0x1004\tjmp\t0x1000\n")  # Sprung zurück
            f.write("0x1008\tret\n")

        # 2. Lade einen Standard Tokenizer für den Test (muss nicht der trainierte sein)
        cls.tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
        cls.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["[LOC]", "CONST"]}
        )

    @classmethod
    def tearDownClass(cls):
        """Räumt nach den Tests auf."""
        if os.path.exists("test_data"):
            shutil.rmtree("test_data")
        print("\n=== Tests beendet. Test-Daten bereinigt. ===")

    # --- TEST 1: Utils / Normalizer ---
    def test_normalizer(self):
        print("\n[Test] Utils: AssemblyNormalizer")
        norm = AssemblyNormalizer()

        # Testfall A: Hex-Zahlen und Klammern
        raw_mnem = "mov"
        raw_op = "rax, [rbp-0x10]"
        # Erwartung: mov rax rbp -CONST (oder ähnlich, je nach Implementierung)
        # Klammern weg, Komma weg, Hex zu CONST
        result = norm.normalize(raw_mnem, raw_op)

        self.assertNotIn("[", result, "Klammern sollten entfernt sein")
        self.assertNotIn(",", result, "Kommas sollten entfernt sein")
        self.assertIn("const", result, "Hex-Zahlen sollten zu 'const' werden")
        print(f"   Input: {raw_mnem} {raw_op}")
        print(f"   Output: {result}")

    # --- TEST 2: Config ---
    def test_config(self):
        print("\n[Test] Config")
        # Prüfen ob wichtige Parameter da sind
        self.assertTrue(hasattr(Config, "MAX_LEN"))
        self.assertTrue(hasattr(Config, "USE_JTRANS"))
        # Testen ob wir den Schalter umlegen können
        Config.USE_JTRANS = True
        self.assertTrue(Config.USE_JTRANS)

    # --- TEST 3: Dataset (JTrans Logik) ---
    def test_dataset_jtrans_logic(self):
        print("\n[Test] Dataset: JTrans Label Generierung")
        Config.USE_JTRANS = True  # Wir wollen JTrans testen
        Config.JUMP_RANGE = 5
        Config.MAX_LEN = 20  # Kurz für Test

        ds = BinaryDataset([self.dummy_file], self.tokenizer, Config)
        item = ds[0]

        # Prüfen der Tensor Shapes
        self.assertEqual(item["input_ids"].shape[0], 20)
        self.assertEqual(item["labels_jtp"].shape[0], 20)

        # LOGIK CHECK:
        # Die 2. Instruktion (Index 1) ist "jmp 0x1000".
        # 0x1000 ist bei Index 0.
        # Distanz = 0 - 1 = -1.
        # Label = Distanz(-1) + Range(5) + 1 = 5

        # Da Tokenizer Tokens einfügt ([CLS] mov ...), ist das Alignment schwer exakt zu prüfen
        # ohne die genaue Token-Anzahl zu kennen.
        # Aber wir prüfen, ob überhaupt ein Label > 0 generiert wurde.

        jtp_labels = item["labels_jtp"]
        has_valid_label = torch.any((jtp_labels > 0) & (jtp_labels != -100))

        self.assertTrue(has_valid_label, "Das Dataset sollte JTrans Labels generieren!")
        print("   JTP Labels gefunden (Ausschnitt):", jtp_labels[:5].tolist())

    # --- TEST 4: Dataset (MLM Only) ---
    def test_dataset_mlm_only(self):
        print("\n[Test] Dataset: MLM Only Mode")
        Config.USE_JTRANS = False

        ds = BinaryDataset([self.dummy_file], self.tokenizer, Config)
        item = ds[0]

        # Prüfen ob JTP Labels alle -100 sind (ignoriert)
        jtp_labels = item["labels_jtp"]
        is_all_ignored = torch.all(jtp_labels == -100)

        self.assertTrue(
            is_all_ignored, "Wenn USE_JTRANS=False, sollten alle JTP Labels -100 sein."
        )

    # --- TEST 5: Model (Forward Pass) ---
    def test_model_forward(self):
        print("\n[Test] Model: Forward Pass & Output Shapes")
        Config.USE_JTRANS = True
        Config.MAX_LEN = 16  # Klein halten für CPU Test

        model = JTransBERT(Config)
        model.eval()  # Evaluation mode

        # Dummy Input erstellen
        input_ids = torch.randint(0, 1000, (2, 16))  # Batch Size 2, Len 16
        mask = torch.ones((2, 16))

        # Forward Pass
        outputs = model(input_ids, mask)

        # 1. MLM Head Check
        self.assertIsNotNone(outputs["mlm_logits"])
        self.assertEqual(outputs["mlm_logits"].shape, (2, 16, Config.VOCAB_SIZE))

        # 2. JTP Head Check (da JTrans=True)
        self.assertIsNotNone(outputs["jtp_logits"])
        self.assertEqual(outputs["jtp_logits"].shape, (2, 16, Config.NUM_JTP_CLASSES))

        print("   Model Output Shapes korrekt.")


if __name__ == "__main__":
    unittest.main()
