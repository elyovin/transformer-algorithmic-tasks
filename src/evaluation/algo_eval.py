"""Task-generic autoregressive length-generalization evaluation.

Works for any task object exposing the eval interface (``EOS_ID``,
``eval_problem(seed, idx, length)``, ``prompt_ids(problem)``,
``answer_ids(problem)``, ``max_new_tokens(length)``) -- the addition dataset and
every :class:`~src.datasets.base_algo_dataset.BaseAlgoDataset` subclass qualify.

Full-sequence exact match via greedy decoding from the prompt: every answer token
(excluding the trailing ``<eos>``) must be produced correctly. Prompts at a fixed
``length`` can vary in length (DYCK prefixes, INDEX index-digits), so problems are
**bucketed by prompt length** and each equal-length bucket is decoded as one batch
-- keeping ``model.generate``'s equal-length-prompt assumption satisfied.
"""

from __future__ import annotations

from collections import defaultdict

import torch


def _trim_answer(gen_ids, eos_id):
    """Generated id row -> answer ids up to (excluding) the first ``<eos>``."""
    out = []
    for tok in gen_ids:
        if tok == eos_id:
            break
        out.append(int(tok))
    return out


@torch.no_grad()
def exact_match_at_length(
    model,
    task,
    length: int,
    n: int,
    seed: int = 0,
    device: str = "cpu",
    batch_size: int = 256,
    return_examples: int = 0,
):
    """Greedy-decode ``n`` fixed-``length`` problems; return ``(accuracy, examples)``."""
    model.eval()
    problems = [task.eval_problem(seed, idx, length) for idx in range(n)]
    prompts = [task.prompt_ids(p) for p in problems]
    targets = [task.answer_ids(p) for p in problems]
    max_new = task.max_new_tokens(length)
    eos_id = task.EOS_ID

    # Absolute-PE can't represent positions beyond max_len -> score 0 rather than
    # crashing the sweep (matches the addition evaluator's guard).
    max_seq_len = max(len(p) for p in prompts) + max_new
    if getattr(model, "pe_variant", None) == "absolute" and (
        getattr(model, "max_len", None) is not None and max_seq_len > model.max_len
    ):
        return 0.0, []

    buckets = defaultdict(list)
    for j, p in enumerate(prompts):
        buckets[len(p)].append(j)

    n_correct = 0
    examples = []
    for idxs in buckets.values():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            prompt_tensor = torch.tensor(
                [prompts[j] for j in chunk], dtype=torch.long, device=device
            )
            generated = (
                model.generate(prompt_tensor, max_new_tokens=max_new, eos_id=eos_id)
                .cpu()
                .tolist()
            )
            for row, j in zip(generated, chunk):
                pred = _trim_answer(row, eos_id)
                correct = pred == targets[j]
                n_correct += int(correct)
                if len(examples) < return_examples:
                    examples.append(
                        {
                            "prompt": prompts[j],
                            "pred": pred,
                            "target": targets[j],
                            "correct": correct,
                        }
                    )
    return n_correct / n, examples


def sweep_lengths(
    model,
    task,
    lengths,
    n: int,
    seed: int = 0,
    device: str = "cpu",
    batch_size: int = 256,
):
    """Return ``{length: exact_match_accuracy}`` over the given lengths."""
    return {
        length: exact_match_at_length(
            model, task, length, n, seed=seed, device=device, batch_size=batch_size
        )[0]
        for length in lengths
    }
