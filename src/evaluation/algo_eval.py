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


@torch.no_grad()
def token_accuracy_at_length(
    model,
    task,
    length: int,
    n: int,
    seed: int = 0,
    device: str = "cpu",
    batch_size: int = 256,
):
    """Teacher-forced per-token accuracy over the answer + ``<eos>`` positions.

    Unlike :func:`exact_match_at_length` (all-or-nothing greedy decode, which
    falls off like ``p**answer_len``), each answer token is scored independently
    under gold-prefix teacher forcing -- separating genuine per-token robustness
    from the exact-match length threshold. For single-token-answer tasks (e.g. KV)
    it tracks exact match closely; it earns its keep on multi-token answers
    (addition).

    Returns the micro-averaged fraction of correct answer/``<eos>`` predictions.
    """
    model.eval()
    eos_id = task.EOS_ID
    problems = [task.eval_problem(seed, idx, length) for idx in range(n)]
    # full = prompt + answer + <eos>; score the positions that predict answer..eos.
    seqs, prompt_lens = [], []
    for p in problems:
        prompt, answer = task.prompt_ids(p), task.answer_ids(p)
        seqs.append(list(prompt) + list(answer) + [eos_id])
        prompt_lens.append(len(prompt))

    # Absolute-PE guard (mirrors exact_match_at_length): unscorable -> 0.0.
    if getattr(model, "pe_variant", None) == "absolute" and (
        getattr(model, "max_len", None) is not None
        and max(len(s) for s in seqs) > model.max_len
    ):
        return 0.0

    # Bucket equal-length full sequences so each batch is a rectangular tensor.
    buckets = defaultdict(list)
    for j, s in enumerate(seqs):
        buckets[len(s)].append(j)

    tok_correct = tok_total = 0
    for idxs in buckets.values():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            x = torch.tensor([seqs[j] for j in chunk], dtype=torch.long, device=device)
            logits = model(input_ids=x)["logits"]
            correct = logits[:, :-1].argmax(dim=-1) == x[:, 1:]  # predicts x[:, 1:]
            # A shifted position j predicts original position j+1; score it when
            # that position is an answer/<eos> target (i.e. j + 1 >= prompt_len).
            pos = torch.arange(1, x.size(1), device=device)[None, :]
            plen = torch.tensor([prompt_lens[j] for j in chunk], device=device)[:, None]
            mask = pos >= plen
            tok_correct += int((correct & mask).sum().item())
            tok_total += int(mask.sum().item())
    return tok_correct / max(tok_total, 1)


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
