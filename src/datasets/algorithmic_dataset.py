"""On-the-fly dataset for the algorithmic task suite."""

from __future__ import annotations

import numpy as np

from src.datasets.base_dataset import BaseDataset
from src.datasets.tasks import _randint, get_task
from src.datasets.tokenizer import Tokenizer

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class AlgorithmicDataset(BaseDataset):
    def __init__(
        self,
        task_name: str = "addition",
        min_len: int = 1,
        max_len: int = 5,
        dataset_length: int = 100_000,
        split: str = "train",
        fixed_length: int | None = None,
        seed: int = 0,
        name: str = "train",
        *args,
        **kwargs,
    ):
        assert split in {"train", "eval"}, f"unknown split {split!r}"
        if split == "eval" and fixed_length is None:
            assert min_len <= max_len, "eval range requires min_len <= max_len"
        self.task_name = task_name
        self.task = get_task(task_name)
        self.min_len = min_len
        self.max_len = max_len
        self.split = split
        self.fixed_length = fixed_length
        self.seed = seed
        self.name = name
        self.tokenizer = Tokenizer()

        index = [{"id": i} for i in range(dataset_length)]
        super().__init__(index, *args, **kwargs)

    def _rng(self, ind: int):
        if self.split == "train":
            return np.random
        return np.random.default_rng(self.seed + ind)

    def _sample_length(self, rng) -> int:
        if self.fixed_length is not None:
            return self.fixed_length
        return _randint(rng, self.min_len, self.max_len + 1)

    def __getitem__(self, ind: int):
        rng = self._rng(ind)
        length = self._sample_length(rng)
        example = self.task.sample_example(length, rng)
        input_ids, loss_mask = self.tokenizer.make_example_from_symbols(
            example.full_symbols, answer_start=example.answer_start
        )
        instance = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.long),
        }
        return self.preprocess_data(instance)

    @staticmethod
    def _assert_index_is_valid(index):
        assert len(index) > 0, "dataset_length must be positive"
