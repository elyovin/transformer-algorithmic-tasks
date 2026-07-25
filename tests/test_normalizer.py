"""Guardrails for the normalizer-ablation experiment.

Covers the ReLU/L attention path (causality, non-normalization, capture), the 3
new task datasets (format + loss mask + train/val disjointness), and the
task-generic AR evaluator + attention-stats utilities.
"""

import numpy as np
import torch

from src.datasets.dyck_dataset import CLOSE_OF
from src.datasets.dyck_dataset import EOS as DYCK_EOS
from src.datasets.dyck_dataset import EQ as DYCK_EQ
from src.datasets.dyck_dataset import DyckDataset
from src.datasets.index_dataset import IndexDataset
from src.datasets.kv_dataset import KVDataset
from src.evaluation.algo_eval import (
    exact_match_at_length,
    sweep_lengths,
    token_accuracy_at_length,
)
from src.evaluation.attention_stats import measure_attention
from src.model.transformer import DecoderTransformer

NORMALIZERS = ["softmax", "relu", "relu_raw", "relu_clip"]


def _model(vocab_size, pad_id, normalizer, **kw):
    return DecoderTransformer(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=2,
        head_dim=16,
        d_ff=64,
        max_len=128,
        pe_variant="nope",
        attn_normalizer=normalizer,
        qk_layernorm=True,
        pad_id=pad_id,
        **kw,
    ).eval()


# --- model / attention -----------------------------------------------------
def test_forward_shapes_both_normalizers():
    for norm in NORMALIZERS:
        m = _model(14, 13, norm)
        x = torch.randint(0, 14, (3, 17))
        assert m(input_ids=x)["logits"].shape == (3, 17, 14)


def test_relu_is_causal():
    # Changing a future token must not change any earlier-position logits.
    for norm in ["relu", "relu_raw", "relu_clip"]:
        m = _model(14, 13, norm)
        x = torch.randint(0, 14, (2, 16))
        x2 = x.clone()
        x2[:, 10:] = (x2[:, 10:] + 1) % 14
        o1, o2 = m(input_ids=x)["logits"], m(input_ids=x2)["logits"]
        assert torch.allclose(o1[:, :10], o2[:, :10], atol=1e-5)


def test_capture_normalizer_properties():
    x = torch.randint(0, 14, (2, 12))
    fut = torch.triu(torch.ones(12, 12, dtype=torch.bool), 1)  # strictly-future

    m = _model(14, 13, "softmax")
    m.set_capture_attention(True)
    m(input_ids=x)
    A = m.collect_attention()[0]
    assert torch.allclose(
        A.sum(-1), torch.ones_like(A.sum(-1)), atol=1e-5
    )  # sum-to-one
    assert A[..., fut].abs().max() == 0  # causal

    for norm in ["relu", "relu_raw", "relu_clip"]:
        m = _model(14, 13, norm)
        m.set_capture_attention(True)
        m(input_ids=x)
        A = m.collect_attention()[0]
        assert A[..., fut].abs().max() == 0  # causal
        assert (A == 0).any()  # ReLU produces exact zeros (not sum-to-one)
        m.set_capture_attention(False)
        assert m.collect_attention()[0] is None


def _capture(model, x, layer=0):
    model.set_capture_attention(True)
    try:
        model(input_ids=x)
        return model.collect_attention()[layer]
    finally:
        model.set_capture_attention(False)


def test_relu_family_relations():
    """With identical weights the three ReLU arms are exact transforms of the same
    scores: raw = (ReLU/L) * L for alpha=1, and clip = min(raw, attn_clip)."""
    T, clip_at = 12, 0.05
    x = torch.randint(0, 14, (2, T))
    raw = _model(14, 13, "relu_raw")
    per_len = _model(14, 13, "relu")  # alpha defaults to 1.0
    clipped = _model(14, 13, "relu_clip", attn_clip=clip_at)
    per_len.load_state_dict(raw.state_dict())  # normalizer is not a parameter
    clipped.load_state_dict(raw.state_dict())

    A_raw, A_len, A_clip = (_capture(m, x) for m in (raw, per_len, clipped))
    L = torch.arange(1, T + 1, dtype=A_raw.dtype).view(1, 1, T, 1)  # valid keys = i+1
    assert torch.allclose(A_raw, A_len * L, atol=1e-5)
    assert A_clip.max().item() <= clip_at + 1e-6  # ceiling holds
    assert torch.allclose(A_clip, A_raw.clamp_max(clip_at), atol=1e-6)
    assert (
        A_raw.max().item() > clip_at
    )  # the ceiling actually bit (test is not vacuous)


# --- datasets --------------------------------------------------------------
def test_dyck_format_and_mask():
    ds = DyckDataset(min_len=1, max_len=8, split="eval", dataset_length=1)
    for idx in range(200):
        prob = ds.eval_problem(0, idx, length=int(1 + idx % 8))
        ids, mask = ds._encode(prob)
        eq = ids.index(DYCK_EQ)
        prefix, answer = ids[:eq], ids[eq + 1 : -1]  # drop '=' and trailing <eos>
        # loss on answer + <eos> only
        assert mask[: eq + 1] == [0] * (eq + 1)
        assert mask[eq + 1 :] == [1] * (len(ids) - eq - 1)
        assert ids[-1] == DYCK_EOS
        # prefix + answer is a balanced Dyck word (answer closes the stack)
        stack = []
        for t in prefix + answer:
            if t in CLOSE_OF:  # an open bracket
                stack.append(t)
            else:  # a closer -> must match top
                assert stack and CLOSE_OF[stack.pop()] == t
        assert not stack


def test_kv_answer_is_correct_value():
    ds = KVDataset(min_len=1, max_len=8, n_symbols=64, split="eval", dataset_length=1)
    for idx in range(200):
        prob = ds.eval_problem(0, idx, length=int(1 + idx % 8))
        q_key = prob["keys"][prob["qi"]]
        assert ds.answer_ids(prob) == [prob["values"][prob["keys"].index(q_key)]]
        assert len(set(prob["keys"])) == len(prob["keys"])  # distinct keys


def test_index_answer_is_token_at_position():
    ds = IndexDataset(
        min_len=1, max_len=8, n_symbols=32, split="eval", dataset_length=1
    )
    for idx in range(200):
        L = int(1 + idx % 8)
        prob = ds.eval_problem(0, idx, length=L)
        assert ds.answer_ids(prob) == [prob["seq"][prob["i"]]]
        assert 0 <= prob["i"] < L


def test_train_rejects_reserved_val_samples():
    holdout = dict(
        seed=12345,
        n=64,
        min_len=1,
        max_len=8,
        fixed={"seed": 12345, "n": 32, "lengths": [8, 16]},
    )
    train = KVDataset(
        min_len=1,
        max_len=8,
        n_symbols=64,
        split="train",
        dataset_length=10,
        seed=0,
        holdout=holdout,
    )
    reserved = train._reserved
    assert reserved and len(reserved) > 0
    np.random.seed(0)
    for _ in range(3000):
        prob = train._problem(0)
        assert train._key(prob) not in reserved


def test_eval_problem_is_deterministic():
    ds = KVDataset(min_len=1, max_len=8, n_symbols=64, split="eval", dataset_length=1)
    assert ds.eval_problem(12345, 7, 10) == ds.eval_problem(12345, 7, 10)


# --- generic evaluator + attention stats -----------------------------------
def _eval_task(name):
    if name == "dyck":
        return DyckDataset(min_len=1, max_len=8, split="eval", dataset_length=1), 9, 8
    if name == "kv":
        return (
            KVDataset(
                min_len=1, max_len=8, n_symbols=64, split="eval", dataset_length=1
            ),
            67,
            66,
        )
    return (
        IndexDataset(
            min_len=1, max_len=8, n_symbols=32, split="eval", dataset_length=1
        ),
        45,
        44,
    )


def test_generic_evaluator_runs_all_tasks():
    for task_name in ["dyck", "kv", "index"]:
        task, vocab, pad = _eval_task(task_name)
        for norm in NORMALIZERS:
            m = _model(vocab, pad, norm)
            acc, ex = exact_match_at_length(
                m, task, length=10, n=16, seed=0, batch_size=8, return_examples=2
            )
            assert 0.0 <= acc <= 1.0 and len(ex) <= 2
        sw = sweep_lengths(m, task, [8, 12], n=8, seed=0, batch_size=8)
        assert set(sw) == {8, 12} and all(0.0 <= v <= 1.0 for v in sw.values())


def test_token_accuracy_runs_all_tasks():
    # Teacher-forced per-token accuracy is a valid fraction for every task/arm,
    # and (single forward pass) needs no greedy decode.
    for task_name in ["dyck", "kv", "index"]:
        task, vocab, pad = _eval_task(task_name)
        for norm in NORMALIZERS:
            m = _model(vocab, pad, norm)
            ta = token_accuracy_at_length(
                m, task, length=10, n=16, seed=0, batch_size=8
            )
            assert 0.0 <= ta <= 1.0


def test_attention_stats_ranges():
    task, vocab, pad = _eval_task("kv")
    for norm in NORMALIZERS:
        m = _model(vocab, pad, norm)
        s = measure_attention(m, task, length=12, n=16, seed=0)
        assert s["attn_entropy"] >= 0.0
        assert s["attn_maxcoef"] >= 0.0
        assert 0.0 <= s["attn_zerofrac"] <= 1.0
        assert s["attn_masssum"] >= 0.0
        if norm == "softmax":  # sum-to-one by construction
            assert abs(s["attn_masssum"] - 1.0) < 1e-4
        else:  # every ReLU arm leaves the total mass unconstrained
            assert abs(s["attn_masssum"] - 1.0) > 1e-4
