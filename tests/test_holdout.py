"""Guardrails for the deterministic eval set and the train/val disjointness guard.

The whole length-generalization premise rests on (a) eval pairs being identical
everywhere they are generated and (b) train never drawing a held-out val pair.
"""

import numpy as np

from src.datasets.addition_dataset import AdditionDataset
from src.datasets.holdout import build_reserved_hashes, eval_pair, eval_pairs, pair_hash
from src.evaluation.length_generalization import make_eval_pairs

VAL = dict(seed=12345, n=64, min_len=1, max_len=5)


def test_eval_pairs_deterministic():
    assert eval_pairs(7, 50, max_len=5) == eval_pairs(7, 50, max_len=5)


def test_eval_pair_matches_eval_pairs():
    pairs = eval_pairs(3, 20, min_len=1, max_len=5)
    for ind, p in enumerate(pairs):
        assert eval_pair(3, ind, min_len=1, max_len=5) == p


def test_make_eval_pairs_uses_same_source():
    # OOD sweep pairs must match AdditionDataset(fixed_length=...) exactly.
    assert make_eval_pairs(6, 32, seed=99) == eval_pairs(99, 32, fixed_length=6)


def test_dataset_eval_matches_eval_pair():
    ds = AdditionDataset(
        split="eval", min_len=1, max_len=5, seed=12345, dataset_length=32
    )
    for ind in range(32):
        assert ds._sample_pair(ind) == eval_pair(12345, ind, min_len=1, max_len=5)


def test_build_reserved_hashes_persists_and_reloads(tmp_path):
    path = tmp_path / "holdout.pt"
    hashes1, mo1 = build_reserved_hashes(path=path, **VAL)
    assert path.exists()
    assert mo1 == 10 ** VAL["max_len"]

    # Second call loads the cached file and returns an identical set.
    hashes2, mo2 = build_reserved_hashes(path=path, **VAL)
    assert hashes2 == hashes1 and mo2 == mo1

    # Deleting the cache and rebuilding reproduces the same hashes.
    path.unlink()
    hashes3, _ = build_reserved_hashes(path=path, **VAL)
    assert hashes3 == hashes1


def test_reserved_covers_val_pairs(tmp_path):
    hashes, mo = build_reserved_hashes(path=tmp_path / "h.pt", **VAL)
    for a, b in eval_pairs(VAL["seed"], VAL["n"], VAL["min_len"], VAL["max_len"]):
        assert pair_hash(a, b, mo) in hashes


def test_train_rejects_reserved_pairs(tmp_path):
    holdout = dict(path=str(tmp_path / "h.pt"), **VAL)
    ds = AdditionDataset(
        split="train", min_len=1, max_len=5, holdout=holdout, dataset_length=10
    )
    reserved, mo = ds._reserved, ds._max_operand
    assert reserved is not None

    np.random.seed(0)
    for _ in range(20000):
        a, b = ds._sample_pair(0)
        assert pair_hash(a, b, mo) not in reserved


def test_no_holdout_leaves_train_unguarded():
    ds = AdditionDataset(split="train", min_len=1, max_len=5, dataset_length=10)
    assert ds._reserved is None
    a, b = ds._sample_pair(0)  # still samples fine
    assert a >= 0 and b >= 0
