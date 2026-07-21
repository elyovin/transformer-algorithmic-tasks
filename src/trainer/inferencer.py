"""Autoregressive-greedy evaluator for the algorithmic task suite."""

import torch

from src.datasets.tokenizer import Tokenizer
from src.evaluation.length_generalization import exact_match_at_length, sweep_lengths


class Inferencer:
    def __init__(
        self,
        model,
        device,
        tokenizer=None,
        from_pretrained=None,
        seed=0,
        batch_size=256,
        task_name="addition",
    ):
        self.model = model.to(device)
        self.device = device
        self.tokenizer = tokenizer or Tokenizer()
        self.seed = seed
        self.batch_size = batch_size
        self.task_name = task_name
        if from_pretrained is not None:
            self._from_pretrained(from_pretrained)

    def _from_pretrained(self, path):
        print(f"Loading model weights from: {path} ...")
        checkpoint = torch.load(str(path), map_location=self.device)
        state = (
            checkpoint["state_dict"]
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint
            else checkpoint
        )
        self.model.load_state_dict(state)

    def exact_match(self, length, n, return_examples=0):
        return exact_match_at_length(
            self.model,
            length,
            n,
            seed=self.seed,
            device=self.device,
            tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            return_examples=return_examples,
            task_name=self.task_name,
        )

    def sweep(self, lengths, n):
        return sweep_lengths(
            self.model,
            lengths,
            n,
            seed=self.seed,
            device=self.device,
            tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            task_name=self.task_name,
        )
