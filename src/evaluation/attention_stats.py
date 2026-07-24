"""Mechanistic attention measurements -- the normalizer-independent evidence.

For a batch of (teacher-forced) OOD inputs at a given ``length`` we capture every
head's normalized attention matrix and report, averaged over valid query
positions / heads / layers:

* ``attn_entropy``  -- mean Shannon entropy (nats) of the per-query attention
  distribution. Softmax must rise toward ``log n`` as length grows (dispersion);
  a sharp/sparse ReLU solution stays low.
* ``attn_maxcoef``  -- mean of the max attention coefficient per query. Softmax
  must decay as ``Theta(1/n)`` (Lemma 2.1); a ReLU escape stays bounded away from 0.
* ``attn_zerofrac`` -- mean fraction of **exactly-zero** coefficients within each
  query's causal support. ~0 for softmax; large for a sparse ReLU solution. High
  values with *low* accuracy are the dead-coefficient / optimization-failure
  signature (H-C).

These are logged each val epoch at the OOD sweep lengths; the curves are the
study's primary confirmatory evidence, independent of task accuracy.
"""

from __future__ import annotations

import torch

_EPS = 1e-9


def _full_input_ids(task, problem):
    return task.prompt_ids(problem) + task.answer_ids(problem) + [task.EOS_ID]


@torch.no_grad()
def measure_attention(
    model, task, length: int, n: int, seed: int = 0, device: str = "cpu"
):
    """Return ``{attn_entropy, attn_maxcoef, attn_zerofrac}`` at ``length``.

    Absolute-PE beyond ``max_len`` can't run; return NaNs so logging stays numeric.
    """
    model.eval()
    problems = [task.eval_problem(seed, idx, length) for idx in range(n)]
    seqs = [_full_input_ids(task, p) for p in problems]
    lengths = torch.tensor([len(s) for s in seqs], device=device)
    T = int(lengths.max())

    if getattr(model, "pe_variant", None) == "absolute" and (
        getattr(model, "max_len", None) is not None and T > model.max_len
    ):
        nan = float("nan")
        return {"attn_entropy": nan, "attn_maxcoef": nan, "attn_zerofrac": nan}

    pad_id = getattr(task, "PAD_ID", 0)
    X = torch.full((len(seqs), T), pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

    model.set_capture_attention(True)
    try:
        model(input_ids=X)
        mats = [m for m in model.collect_attention() if m is not None]
    finally:
        model.set_capture_attention(False)

    causal = torch.ones(T, T, dtype=torch.bool, device=device).tril()  # [T,T]
    support = causal.sum(-1).clamp_min(1).float()  # [T] = i+1
    # Valid query positions: i < true length of that example. [B, T]
    qvalid = torch.arange(T, device=device)[None, :] < lengths[:, None]

    ent_sum = max_sum = zero_sum = 0.0
    count = 0.0
    for A in mats:  # A: [B, H, T, T]
        B, H = A.shape[0], A.shape[1]
        p = A / A.sum(-1, keepdim=True).clamp_min(_EPS)
        entropy = -(p * (p + _EPS).log()).sum(-1)  # [B,H,T]
        maxcoef = A.max(-1).values  # [B,H,T]
        zeros = ((A == 0) & causal[None, None]).sum(-1).float() / support  # [B,H,T]

        m = qvalid[:, None, :].expand(B, H, T).float()  # [B,H,T]
        w = m.sum()
        ent_sum += float((entropy * m).sum())
        max_sum += float((maxcoef * m).sum())
        zero_sum += float((zeros * m).sum())
        count += float(w)

    if count == 0:
        nan = float("nan")
        return {"attn_entropy": nan, "attn_maxcoef": nan, "attn_zerofrac": nan}
    return {
        "attn_entropy": ent_sum / count,
        "attn_maxcoef": max_sum / count,
        "attn_zerofrac": zero_sum / count,
    }
