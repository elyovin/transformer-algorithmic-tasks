"""Shared base for the single-length algorithmic tasks (DYCK-3, KV, INDEX).

Factors out the structure already proven in :class:`AdditionDataset`:

* ``split="train"`` -- ``__getitem__`` ignores the index and samples a **fresh**
  problem whose size is uniform in ``[min_len, max_len]``. Randomness is derived
  from the numpy legacy global RNG (re-seeded per DataLoader worker by
  :func:`src.utils.init_utils.set_worker_seed`), so the stream is fresh within a
  run yet reproducible across runs given ``(seed, num_workers)``.
* ``split="eval"`` -- ``__getitem__(idx)`` is **deterministic** via a local
  ``np.random.default_rng(seed + idx)``. With ``fixed_length`` the problem has
  exactly that size (the per-length OOD curve); otherwise the size is drawn in
  ``[min_len, max_len]`` (the in-distribution val monitor).

Train/val disjointness (the H-B discipline, generalized): the reserved set holds
the *token sequences* of the deterministic val set plus the in-distribution
fixed-length eval sets, and the train split rejects any sampled problem whose
tokens collide. Reserved keys are tuples of ints (hash-stable across processes),
rebuilt deterministically each run -- no on-disk cache needed for these tasks.

Subclasses implement the task; everything else is generic:

* ``VOCAB_SIZE``, ``EOS_ID``, ``PAD_ID`` (class attributes)
* ``_sample(rng, length) -> problem``
* ``_encode(problem) -> (input_ids, loss_mask)``
* ``prompt_ids(problem)`` / ``answer_ids(problem)`` (answer excludes ``<eos>``)
* ``max_new_tokens(length)``
"""

from __future__ import annotations

import numpy as np

from src.datasets.base_dataset import BaseDataset

try:  # torch is always present at runtime; guard only helps static tooling
    import torch
except ImportError:  # pragma: no cover
    torch = None


class BaseAlgoDataset(BaseDataset):
    VOCAB_SIZE: int = 0
    EOS_ID: int = 0
    PAD_ID: int = 0

    def __init__(
        self,
        min_len: int = 1,
        max_len: int = 8,
        dataset_length: int = 100_000,
        split: str = "train",
        fixed_length: int | None = None,
        seed: int = 0,
        name: str = "train",
        holdout: dict | None = None,
        *args,
        **kwargs,
    ):
        assert split in {"train", "eval"}, f"unknown split {split!r}"
        assert min_len <= max_len, "require min_len <= max_len"
        self.min_len = min_len
        self.max_len = max_len
        self.split = split
        self.fixed_length = fixed_length
        self.seed = seed
        self.name = name

        # Train/val disjointness: reject any train problem whose token sequence is
        # in the reserved (val + in-dist fixed-length) set. Only train needs it.
        self._reserved: set[tuple] | None = None
        if split == "train" and holdout is not None:
            self._reserved = self._build_reserved(**holdout)

        index = [{"id": i} for i in range(dataset_length)]
        super().__init__(index, *args, **kwargs)

    # --- subclass hooks ----------------------------------------------------
    def _sample(self, rng, length: int):
        raise NotImplementedError

    def _encode(self, problem):
        raise NotImplementedError

    def prompt_ids(self, problem):
        raise NotImplementedError

    def answer_ids(self, problem):
        raise NotImplementedError

    def max_new_tokens(self, length: int) -> int:
        raise NotImplementedError

    # --- sampling ----------------------------------------------------------
    def _rng_for(self, ind: int):
        if self.split == "train":
            # Seed a fresh Generator from the per-worker-reseeded legacy global,
            # so problems are fresh per call yet reproducible per (seed, workers).
            return np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        return np.random.default_rng(self.seed + ind)

    def _draw_length(self, rng) -> int:
        if self.split == "eval" and self.fixed_length is not None:
            return int(self.fixed_length)
        return int(rng.integers(self.min_len, self.max_len + 1))

    def _key(self, problem) -> tuple:
        return tuple(self._encode(problem)[0])

    def _problem(self, ind: int):
        rng = self._rng_for(ind)
        if self.split == "train" and self._reserved is not None:
            while True:
                length = self._draw_length(rng)
                problem = self._sample(rng, length)
                if self._key(problem) not in self._reserved:
                    return problem
        length = self._draw_length(rng)
        return self._sample(rng, length)

    def __getitem__(self, ind: int):
        problem = self._problem(ind)
        input_ids, loss_mask = self._encode(problem)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.long),
        }

    # --- deterministic eval interface (used by the generic AR evaluator) ---
    def eval_problem(self, seed: int, idx: int, length: int):
        """Deterministic problem of exactly ``length`` for eval index ``idx``.

        Matches this dataset's ``split="eval", fixed_length=length`` draw order,
        so the OOD sweep and the trained-on holdout stay in lock-step.
        """
        rng = np.random.default_rng(seed + idx)
        return self._sample(rng, length)

    # --- holdout -----------------------------------------------------------
    def _build_reserved(
        self,
        seed: int,
        n: int,
        min_len: int,
        max_len: int,
        fixed: dict | None = None,
    ) -> set[tuple]:
        """Reproduce the deterministic val set (mixed lengths) plus any
        in-distribution fixed-length eval sets, and return their token keys.

        Mirrors the eval draw order exactly: mixed val draws a length first, then
        the problem; fixed-length sets sample the problem directly.
        """
        reserved: set[tuple] = set()
        for idx in range(n):
            rng = np.random.default_rng(seed + idx)
            length = int(rng.integers(min_len, max_len + 1))
            reserved.add(self._key(self._sample(rng, length)))
        if fixed is not None:
            for length in fixed.get("lengths", []):
                length = int(length)
                if length > max_len:  # OOD -> disjoint by construction, skip
                    continue
                for idx in range(int(fixed["n"])):
                    rng = np.random.default_rng(int(fixed["seed"]) + idx)
                    reserved.add(self._key(self._sample(rng, length)))
        return reserved

    @staticmethod
    def _assert_index_is_valid(index):
        assert len(index) > 0, "dataset_length must be positive"
