"""Deterministic eval-pair generation and the train/val disjointness guard.

Two things live here so they stay in lock-step:

* :func:`eval_pairs` -- the single source of truth for the deterministic eval
  set. Both :class:`~src.datasets.addition_dataset.AdditionDataset`'s eval split
  and :mod:`src.evaluation.length_generalization` call it, so the training
  monitor, the OOD length sweep, and ``inference.py`` all score identical pairs.

* :func:`build_reserved_hashes` -- turns the in-distribution val pairs into a set
  of pair hashes (persisted to disk) that the train split rejects during
  sampling. This makes train and val provably disjoint rather than merely
  unlikely to overlap. OOD pairs (operand length > the train ``max_len``) are
  disjoint by construction, so only the val pairs need reserving.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.datasets.sampling import sample_operand

try:  # torch is always present at runtime; guard only helps static tooling
    import torch
except ImportError:  # pragma: no cover
    torch = None


def eval_pair(
    seed: int,
    ind: int,
    min_len: int = 1,
    max_len: int = 5,
    fixed_length: int | None = None,
) -> tuple[int, int]:
    """Deterministic ``(a, b)`` pair for index ``ind``.

    Drawn from a local ``np.random.default_rng(seed + ind)``, so it is
    independent of worker count / call order. With ``fixed_length`` both operands
    have exactly that many digits (the per-length OOD curve); otherwise each
    operand's length is uniform in ``[min_len, max_len]``.
    """
    rng = np.random.default_rng(seed + ind)
    if fixed_length is not None:
        la = lb = fixed_length
    else:
        la = int(rng.integers(min_len, max_len + 1))
        lb = int(rng.integers(min_len, max_len + 1))
    a = sample_operand(la, rng.integers)
    b = sample_operand(lb, rng.integers)
    return a, b


def eval_pairs(
    seed: int,
    n: int,
    min_len: int = 1,
    max_len: int = 5,
    fixed_length: int | None = None,
) -> list[tuple[int, int]]:
    """Deterministic list of the first ``n`` :func:`eval_pair` pairs."""
    return [eval_pair(seed, ind, min_len, max_len, fixed_length) for ind in range(n)]


def pair_hash(a: int, b: int, max_operand: int) -> int:
    """Collision-free hash of an ordered pair, valid while ``a, b < max_operand``."""
    return a * max_operand + b


def _normalize_fixed(fixed, max_len: int) -> list[dict]:
    """Expand a fixed-length eval-set spec into per-length reservation entries.

    ``fixed`` is the OOD sweep's spec ``{seed, n, lengths}`` (or ``None``). Only
    lengths ``<= max_len`` are kept: a length-``L`` operand with ``L > max_len``
    is ``>= 10 ** max_len``, so it can never collide with a train operand and
    would break :func:`pair_hash`'s collision-free range. Returns a sorted list of
    plain-Python ``{seed, n, length}`` dicts (JSON-safe for ``meta`` equality).
    """
    if fixed is None:
        return []
    seed = int(fixed["seed"])
    n = int(fixed["n"])
    lengths = sorted(
        {int(length) for length in fixed["lengths"] if int(length) <= max_len}
    )
    return [{"seed": seed, "n": n, "length": length} for length in lengths]


def build_reserved_hashes(
    seed: int,
    n: int,
    min_len: int,
    max_len: int,
    path: str | Path,
    fixed=None,
) -> tuple[set[int], int]:
    """Build (or load) the set of eval pair hashes the train split must avoid.

    Regenerates the val pairs via :func:`eval_pairs`, hashes them with
    ``max_operand = 10 ** max_len`` (an upper bound on any length-``max_len``
    operand), and persists ``{pairs, hashes, meta}`` to ``path``. On a later call
    the file is reloaded when its ``meta`` matches, so the held-out set is frozen
    and identical across every run and PE variant.

    ``fixed`` (the OOD sweep's ``{seed, n, lengths}`` spec) additionally reserves
    the deterministic **fixed-length** eval pairs whose operand length is
    ``<= max_len``. Those are the in-distribution points of the
    length-generalization curve (e.g. the length-5 anchor); without this the train
    split could sample them and the curve's anchor would not be held out.

    Returns:
        (reserved_hashes, max_operand).
    """
    max_operand = 10**max_len
    fixed_entries = _normalize_fixed(fixed, max_len)
    meta = {
        "seed": seed,
        "n": n,
        "min_len": min_len,
        "max_len": max_len,
        "fixed": fixed_entries,
    }
    path = Path(path)

    if path.exists():
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data.get("meta") == meta:
            return set(data["hashes"]), max_operand

    pairs = eval_pairs(seed, n, min_len=min_len, max_len=max_len)
    hashes = {pair_hash(a, b, max_operand) for a, b in pairs}

    # Reserve the in-distribution fixed-length eval pairs (curve anchors) too.
    for entry in fixed_entries:
        fixed_pairs = eval_pairs(
            entry["seed"], entry["n"], fixed_length=entry["length"]
        )
        hashes |= {pair_hash(a, b, max_operand) for a, b in fixed_pairs}

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pairs": pairs, "hashes": sorted(hashes), "meta": meta}, path)
    return hashes, max_operand
