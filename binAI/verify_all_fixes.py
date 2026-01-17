#!/usr/bin/env python3
"""
Verification script for Training Determinism and Dynamic Masking.
Tests that:
1. set_seed() makes training reproducible
2. Dynamic masking produces different masks per epoch (train)
3. Deterministic masking produces same masks per epoch (val)
4. labels_mlm contains -100 for unmaksed tokens
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from binAI.src.dataset import BinaryDataset
from binAI.src.config import Config
from binAI.src.utils import set_seed

class MockTokenizer:
    def __init__(self):
        self.vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4, "[LOC]": 5}
        for i in range(256):
            self.vocab[f"[JUMP_{i}]"] = 6 + i
        self.mask_token_id = 4
        self.pad_token_id = 0
        self.cls_token_id = 2
        self.sep_token_id = 3
        self.unk_token_id = 1
    def __len__(self): return 1000
    def get_vocab(self): return self.vocab

def setup_dummy_data():
    """Use real preprocessed data from JTP_01 results"""
    # Point to existing preprocessed data (absolute path)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    Config.PROCESSED_DAT_DIR = os.path.join(script_dir, "results/JTP_01/processed")
    return None  # No cleanup needed

def cleanup(path):
    pass  # Nothing to clean up when using real data

def test_deterministic_masking():
    """Test that deterministic=True produces identical outputs"""
    print("\n=== TEST 1: Deterministic Masking (Val Dataset) ===")
    tokenizer = MockTokenizer()
    ds = BinaryDataset(tokenizer, Config, mode="train", deterministic=True)
    
    item1 = ds[0]
    item2 = ds[0]
    
    same_input = torch.equal(item1["input_ids"], item2["input_ids"])
    same_labels = torch.equal(item1["labels_mlm"], item2["labels_mlm"])
    
    if same_input and same_labels:
        print("PASS: Deterministic mode produces identical outputs for same index")
    else:
        print("FAIL: Outputs differ!")
    return same_input and same_labels

def test_dynamic_masking():
    """Test that deterministic=False produces different masks on consecutive calls"""
    print("\n=== TEST 2: Dynamic Masking (Train Dataset) ===")
    tokenizer = MockTokenizer()
    
    # With deterministic=False, consecutive calls should produce different masks
    # because torch.bernoulli uses the global RNG which advances
    set_seed(42)
    ds = BinaryDataset(tokenizer, Config, mode="train", deterministic=False)
    
    # Call __getitem__ twice - should get different masks due to RNG advancement
    item1 = ds[0]
    item2 = ds[0]
    
    # Check if masks (labels_mlm) are different
    different = not torch.equal(item1["labels_mlm"], item2["labels_mlm"])
    
    if different:
        print("PASS: Dynamic masking produces different outputs per call")
    else:
        print("FAIL: Masks are identical (should be different)!")
    return different

def test_labels_contain_minus100():
    """Test that unmaksed tokens have label -100"""
    print("\n=== TEST 3: Unmasked Labels = -100 ===")
    tokenizer = MockTokenizer()
    ds = BinaryDataset(tokenizer, Config, mode="train", deterministic=True)
    
    item = ds[0]
    labels = item["labels_mlm"]
    
    has_minus100 = (labels == -100).any().item()
    ratio = (labels == -100).sum().item() / labels.numel()
    
    # Expect ~85% to be -100 (only ~15% masked)
    if has_minus100 and ratio > 0.5:
        print(f"PASS: {ratio*100:.1f}% of labels are -100 (unmasked)")
    else:
        print(f"FAIL: Only {ratio*100:.1f}% are -100 (expected ~85%)")
    return has_minus100 and ratio > 0.5

def test_reproducibility():
    """Test that set_seed + deterministic=False is reproducible across runs"""
    print("\n=== TEST 4: Run-to-Run Reproducibility ===")
    tokenizer = MockTokenizer()
    
    # Run A
    set_seed(42)
    torch.manual_seed(100)
    ds_a = BinaryDataset(tokenizer, Config, mode="train", deterministic=False)
    item_a = ds_a[0]
    
    # Run B (fresh start, same seeds)
    set_seed(42)
    torch.manual_seed(100)
    ds_b = BinaryDataset(tokenizer, Config, mode="train", deterministic=False)
    item_b = ds_b[0]
    
    same = torch.equal(item_a["input_ids"], item_b["input_ids"])
    
    if same:
        print("PASS: Same seed = Same output (Reproducible)")
    else:
        print("FAIL: Outputs differ despite same seed!")
    return same

if __name__ == "__main__":
    print("=" * 60)
    print("VERIFICATION: Training Determinism & Dynamic Masking")
    print("=" * 60)
    
    dummy_path = setup_dummy_data()
    
    try:
        results = [
            test_deterministic_masking(),
            test_dynamic_masking(),
            test_labels_contain_minus100(),
            test_reproducibility(),
        ]
        
        print("\n" + "=" * 60)
        if all(results):
            print("ALL TESTS PASSED!")
        else:
            print(f"{results.count(False)}/{len(results)} TESTS FAILED")
        print("=" * 60)
    finally:
        cleanup(dummy_path)
