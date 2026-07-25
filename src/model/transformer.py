"""Minimal decoder-only transformer with a swappable positional-encoding flag.

The ``pe_variant`` flag selects the only thing that differs across the ablation:

* ``"absolute"`` -- learned absolute position embeddings added to token
  embeddings. Positions beyond the training range are untrained -> expected to
  **fail** length-generalization (the point of the experiment).
* ``"nope"``     -- no positional encoding; relies on causal masking only.
  Expected to generalize best.
* ``"rope"``     -- rotary embeddings applied to Q/K inside attention. Expected
  to generalize reasonably.

Everything else is identical across variants, so any OOD difference is
attributable to the PE alone. The Small config (defaults below) is ~0.8M params.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.model.positional import apply_rope, build_rope_cache

# The ablation axis. All four share the same scoring path; they differ only in
# what (if anything) bounds the resulting coefficients -- see CausalSelfAttention.
NORMALIZERS = ("softmax", "relu", "relu_raw", "relu_clip")


class CausalSelfAttention(nn.Module):
    """Causal self-attention with a swappable normalizer.

    ``attn_normalizer`` -- the four arms differ only in what bounds the attention
    coefficients, which is exactly the axis the dispersion argument turns on:

    * ``"softmax"``   -- standard sum-to-one attention (total mass 1, so the max
      coefficient must decay like ``Theta(1/n)``). Uses the fused
      ``scaled_dot_product_attention`` fast path unless attention weights are
      being captured for mechanistic analysis.
    * ``"relu"``      -- ReLU/L attention (Wortsman et al.): ``L**(-alpha) * relu``
      of the scaled scores, with **no** softmax and **no** sum-to-one constraint,
      so coefficients can be exactly zero. ``L`` is the number of valid (causal,
      non-pad) keys per query = ``i + 1`` for query position ``i`` (pad is never
      attended under causal masking + trailing padding, so the divisor is
      padding-independent). ``alpha=1`` reproduces the paper's ``L**(-1) * relu``.
      Mass is bounded *on average* per key but grows with the number of active keys.
    * ``"relu_raw"``  -- plain ``relu`` of the scaled scores, no rescaling of any
      kind. Nothing bounds a coefficient or the total mass, so the attention
      output scale is free to grow with sequence length (the control for "is the
      ``1/L`` divisor what hurts, or is it the missing normalization?").
    * ``"relu_clip"`` -- ``min(relu(scores), attn_clip)``: each coefficient gets a
      constant ceiling instead of a length-dependent divisor, so the per-key scale
      is length-independent while the total mass is still unconstrained. Note the
      clamp has zero gradient above the ceiling, so saturated coefficients stop
      learning (a second route to dead coefficients besides ``relu``'s own).

    ``qk_layernorm`` applies a per-head ``LayerNorm(head_dim)`` to Q and K before
    scoring (held ON across all arms in the ablation). Set ``capture_attn`` to
    stash the normalized attention matrix in ``last_attn`` for the entropy /
    max-coefficient / sparsity / total-mass measurements.
    """

    def __init__(
        self,
        d_model,
        n_heads,
        head_dim,
        pe_variant,
        dropout=0.0,
        attn_normalizer="softmax",
        qk_layernorm=False,
        attn_alpha=1.0,
        attn_clip=1.0,
    ):
        super().__init__()
        assert attn_normalizer in NORMALIZERS, attn_normalizer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner = n_heads * head_dim
        self.pe_variant = pe_variant
        self.attn_normalizer = attn_normalizer
        self.attn_alpha = attn_alpha
        self.attn_clip = attn_clip
        self.q_proj = nn.Linear(d_model, self.inner)
        self.k_proj = nn.Linear(d_model, self.inner)
        self.v_proj = nn.Linear(d_model, self.inner)
        self.out_proj = nn.Linear(self.inner, d_model)
        self.dropout_p = dropout
        self.resid_dropout = nn.Dropout(dropout)

        self.qk_layernorm = qk_layernorm
        if qk_layernorm:
            self.q_norm = nn.LayerNorm(head_dim)
            self.k_norm = nn.LayerNorm(head_dim)

        # Mechanistic capture (off by default so training keeps the SDPA fast path).
        self.capture_attn = False
        self.last_attn = None

    def forward(self, x, rope_cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.qk_layernorm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.pe_variant == "rope":
            cos, sin = rope_cache
            q = apply_rope(q, cos[:T], sin[:T])
            k = apply_rope(k, cos[:T], sin[:T])

        if self.attn_normalizer == "softmax" and not self.capture_attn:
            attn = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            attn = self._manual_attention(q, k, v)

        attn = attn.transpose(1, 2).contiguous().view(B, T, self.inner)
        return self.resid_dropout(self.out_proj(attn))

    def _manual_attention(self, q, k, v):
        """Explicit attention, used for every ReLU arm and whenever attention
        weights are captured (SDPA hides its weights)."""
        T = q.size(-2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()

        if self.attn_normalizer == "softmax":
            scores = scores.masked_fill(~causal, float("-inf"))
            weights = torch.softmax(scores, dim=-1)
        else:  # ReLU family: no softmax, no sum-to-one, exact zeros possible
            weights = F.relu(scores).masked_fill(~causal, 0.0)
            if self.attn_normalizer == "relu":  # ReLU/L: length-dependent divisor
                valid = causal.sum(dim=-1).clamp_min(1).to(weights.dtype)  # (T,)=i+1
                weights = weights / valid.pow(self.attn_alpha).view(1, 1, T, 1)
            elif self.attn_normalizer == "relu_clip":  # constant per-coef ceiling
                weights = weights.clamp_max(self.attn_clip)
            # "relu_raw": plain relu(scores), deliberately left unscaled.

        if self.capture_attn:
            self.last_attn = weights.detach()
        if self.training and self.dropout_p > 0.0:
            weights = F.dropout(weights, p=self.dropout_p)
        return torch.matmul(weights, v)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        head_dim,
        d_ff,
        pe_variant,
        dropout=0.0,
        attn_normalizer="softmax",
        qk_layernorm=False,
        attn_alpha=1.0,
        attn_clip=1.0,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model,
            n_heads,
            head_dim,
            pe_variant,
            dropout,
            attn_normalizer=attn_normalizer,
            qk_layernorm=qk_layernorm,
            attn_alpha=attn_alpha,
            attn_clip=attn_clip,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, rope_cache=None):
        x = x + self.attn(self.ln1(x), rope_cache)  # pre-norm
        x = x + self.ffn(self.ln2(x))
        return x


class DecoderTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 2,
        head_dim: int = 64,
        d_ff: int = 512,
        max_len: int = 64,
        pe_variant: str = "absolute",
        dropout: float = 0.0,
        pad_id: int = 13,
        attn_normalizer: str = "softmax",
        qk_layernorm: bool = False,
        attn_alpha: float = 1.0,
        attn_clip: float = 1.0,
    ):
        super().__init__()
        assert pe_variant in {"absolute", "nope", "rope"}, pe_variant
        assert attn_normalizer in NORMALIZERS, attn_normalizer
        self.pe_variant = pe_variant
        self.attn_normalizer = attn_normalizer
        self.attn_alpha = attn_alpha
        self.attn_clip = attn_clip
        self.max_len = max_len
        self.head_dim = head_dim
        self.pad_id = pad_id

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = (
            nn.Embedding(max_len, d_model) if pe_variant == "absolute" else None
        )
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_heads,
                    head_dim,
                    d_ff,
                    pe_variant,
                    dropout,
                    attn_normalizer=attn_normalizer,
                    qk_layernorm=qk_layernorm,
                    attn_alpha=attn_alpha,
                    attn_clip=attn_clip,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)  # untied

        if pe_variant == "rope":
            cos, sin = build_rope_cache(max_len, head_dim, device="cpu")
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            # normal_ overwrote the whole table, including the zeroed padding row;
            # restore it so the pad embedding stays 0 (and frozen via padding_idx).
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def _rope_cache(self, seq_len, device):
        # Rebuild if a sequence longer than the cached table appears (rare; our
        # OOD lengths stay under max_len). Keeps RoPE robust to any length.
        if self.rope_cos.size(0) < seq_len:
            cos, sin = build_rope_cache(seq_len, self.head_dim, device=device)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos.to(device), self.rope_sin.to(device)

    def forward(self, input_ids, **batch):
        B, T = input_ids.shape
        x = self.token_emb(input_ids)

        if self.pe_variant == "absolute":
            assert T <= self.max_len, (
                f"seq len {T} exceeds absolute-PE max_len {self.max_len}; "
                "increase model.max_len"
            )
            pos = torch.arange(T, device=input_ids.device)
            x = x + self.pos_emb(pos)[None]

        x = self.drop(x)

        rope_cache = (
            self._rope_cache(T, x.device) if self.pe_variant == "rope" else None
        )
        for block in self.blocks:
            x = block(x, rope_cache)

        x = self.ln_f(x)
        return {"logits": self.lm_head(x)}

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens, eos_id):
        """Greedy autoregressive decoding.

        Args:
            prompt_ids (LongTensor): ``[B, P]`` prompts (same length within a
                call -- guaranteed for a fixed-length eval set).
            max_new_tokens (int): decoding cap.
            eos_id (int): stop token.
        Returns:
            LongTensor ``[B, steps]`` of generated answer tokens (prompt
            excluded). Sequences that emitted ``<eos>`` are padded with
            ``eos_id`` afterwards.
        """
        was_training = self.training
        self.eval()
        device = prompt_ids.device
        B = prompt_ids.size(0)
        seq = prompt_ids
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated = []
        for _ in range(max_new_tokens):
            logits = self.forward(input_ids=seq)["logits"]
            next_tok = logits[:, -1, :].argmax(dim=-1)
            next_tok = torch.where(
                finished, torch.full_like(next_tok, eos_id), next_tok
            )
            generated.append(next_tok)
            seq = torch.cat([seq, next_tok[:, None]], dim=1)
            finished = finished | (next_tok == eos_id)
            if bool(finished.all()):
                break
        if was_training:
            self.train()
        return torch.stack(generated, dim=1)

    def set_capture_attention(self, flag: bool) -> None:
        """Toggle capture of normalized attention matrices on every head (for the
        mechanistic entropy / max-coefficient / sparsity measurements). Clears the
        stashed matrices when turned off so they are not held across steps."""
        for block in self.blocks:
            block.attn.capture_attn = flag
            if not flag:
                block.attn.last_attn = None

    def collect_attention(self):
        """Return the last captured attention matrix per block (``[B, H, T, T]``),
        or ``None`` for blocks that have not run since capture was enabled."""
        return [block.attn.last_attn for block in self.blocks]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def __str__(self):
        all_p = self.num_parameters()
        train_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        # Spell out the arm's hyperparameter so the console log identifies the run.
        norm = self.attn_normalizer
        if norm == "relu":
            norm += f" (alpha={self.attn_alpha})"
        elif norm == "relu_clip":
            norm += f" (clip={self.attn_clip})"
        return (
            super().__str__()
            + f"\nPE variant: {self.pe_variant}"
            + f"\nAttention normalizer: {norm}"
            + f"\nAll parameters: {all_p:,}"
            + f"\nTrainable parameters: {train_p:,}"
        )
