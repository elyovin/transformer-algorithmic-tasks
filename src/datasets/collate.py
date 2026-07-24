"""Collate for the addition task: right-pad variable-length sequences.

``input_ids`` are padded with ``<pad>`` and ``loss_mask`` with ``0`` to the
batch's max length. Because padding is strictly trailing and attention is
causal, real tokens never attend to pad, so no key-padding mask is needed; the
loss/metric simply ignore pad positions via ``loss_mask``.
"""

from functools import partial

import torch

from src.datasets.tokenizer import Tokenizer


def _collate(dataset_items: list[dict], pad_id: int):
    """Right-pad ``input_ids`` with ``pad_id`` and ``loss_mask`` with ``0`` to the
    batch max length. Module-level (not a closure) so it stays picklable for
    multiprocess DataLoader workers."""
    input_ids = [item["input_ids"] for item in dataset_items]
    loss_mask = [item["loss_mask"] for item in dataset_items]

    lengths = torch.tensor([x.size(0) for x in input_ids], dtype=torch.long)
    batch_size = len(input_ids)
    max_len = int(lengths.max())

    padded_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    padded_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for i, (ids, mask) in enumerate(zip(input_ids, loss_mask)):
        length = ids.size(0)
        padded_ids[i, :length] = ids
        padded_mask[i, :length] = mask

    return {
        "input_ids": padded_ids,
        "loss_mask": padded_mask,
        "lengths": lengths,
    }


def make_collate_fn(pad_id: int):
    """Collate that pads ``input_ids`` with the task's ``pad_id`` (vocabularies
    differ across tasks). ``functools.partial`` of a module-level function is
    picklable, unlike a closure."""
    return partial(_collate, pad_id=pad_id)


# Backward-compatible default for the addition task (pad id 13).
collate_fn = make_collate_fn(Tokenizer().pad_id)
