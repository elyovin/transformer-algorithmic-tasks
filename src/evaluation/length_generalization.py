"""Autoregressive exact-match evaluation for all synthetic tasks."""

from __future__ import annotations

import numpy as np
import torch

from src.datasets.tasks import get_task
from src.datasets.tokenizer import EOS, Tokenizer


def make_eval_examples(task_name: str, length: int, n: int, seed: int = 0):
    task = get_task(task_name)
    examples = []
    for idx in range(n):
        rng = np.random.default_rng(seed + idx)
        examples.append(task.sample_example(length, rng))
    return examples


def make_eval_pairs(length: int, n: int, seed: int = 0):
    """Backward-compatible helper for the addition task."""
    examples = make_eval_examples("addition", length, n, seed)
    return [(example.metadata["a"], example.metadata["b"]) for example in examples]


def _answer_match(generated_ids: list[int], target_ids: list[int]) -> bool:
    if len(generated_ids) < len(target_ids):
        return False
    return generated_ids[: len(target_ids)] == target_ids


@torch.no_grad()
def exact_match_at_length(
    model,
    length: int,
    n: int,
    seed: int = 0,
    device: str = "cpu",
    tokenizer: Tokenizer | None = None,
    batch_size: int = 256,
    return_examples: int = 0,
    task_name: str = "addition",
):
    tokenizer = tokenizer or Tokenizer()
    task = get_task(task_name)
    model.eval()

    eval_examples = make_eval_examples(task_name, length, n, seed)
    prompts = [tokenizer.encode(example.prompt_symbols) for example in eval_examples]
    target_ids = [tokenizer.encode(example.answer_symbols) for example in eval_examples]

    n_correct = 0
    examples = []
    max_new = task.max_answer_symbols(length)
    for start in range(0, n, batch_size):
        batch_prompts = prompts[start : start + batch_size]
        prompt_tensor = torch.tensor(batch_prompts, dtype=torch.long, device=device)
        generated = model.generate(
            prompt_tensor, max_new_tokens=max_new, eos_id=tokenizer.eos_id
        ).cpu().tolist()

        for j, gen_ids in enumerate(generated):
            example = eval_examples[start + j]
            expected_ids = target_ids[start + j]
            correct = _answer_match(gen_ids, expected_ids)
            n_correct += int(correct)

            if len(examples) < return_examples:
                pred_symbols = tokenizer.decode(gen_ids, stop_at_eos=True, strip_special=True)
                target_symbols = [s for s in example.answer_symbols if s != EOS]
                row = {
                    "task_name": task_name,
                    "length": length,
                    "case": task.format_case(example.metadata),
                    "prompt": tokenizer.render(example.prompt_symbols),
                    "pred": "".join(pred_symbols),
                    "target": "".join(target_symbols),
                    "correct": correct,
                }
                row.update(example.metadata)
                examples.append(row)

    return n_correct / n, examples


def sweep_lengths(
    model,
    lengths,
    n: int,
    seed: int = 0,
    device: str = "cpu",
    tokenizer: Tokenizer | None = None,
    batch_size: int = 256,
    task_name: str = "addition",
):
    tokenizer = tokenizer or Tokenizer()
    return {
        length: exact_match_at_length(
            model,
            length,
            n,
            seed=seed,
            device=device,
            tokenizer=tokenizer,
            batch_size=batch_size,
            task_name=task_name,
        )[0]
        for length in lengths
    }
