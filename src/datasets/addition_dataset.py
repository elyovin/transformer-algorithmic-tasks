"""Backward-compatible alias for the generic algorithmic dataset."""

from src.datasets.algorithmic_dataset import AlgorithmicDataset


class AdditionDataset(AlgorithmicDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(task_name="addition", *args, **kwargs)
