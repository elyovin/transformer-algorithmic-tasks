import torch

from src.datasets.tokenizer import Tokenizer
from src.model.transformer import DecoderTransformer

PE_VARIANTS = ["absolute", "nope", "rope"]
ATTENTION_MODES = ["full", "k_only_identity", "k_only_random"]


def _make_model(pe_variant, attention_mode):
    tok = Tokenizer()
    return DecoderTransformer(
        vocab_size=tok.vocab_size,
        d_model=128,
        n_layers=4,
        n_heads=2,
        head_dim=64,
        d_ff=512,
        max_len=128,
        pe_variant=pe_variant,
        attention_mode=attention_mode,
        pad_id=tok.pad_id,
    )


def test_full_model_param_count_is_about_0_8m():
    for variant in PE_VARIANTS:
        n = _make_model(variant, "full").num_parameters()
        assert 0.7e6 <= n <= 1.0e6, f"{variant}: {n:,} params outside expected range"


def test_k_only_modes_reduce_trainable_params():
    full_trainable = sum(p.numel() for p in _make_model("nope", "full").parameters() if p.requires_grad)
    for mode in ["k_only_identity", "k_only_random"]:
        trainable = sum(p.numel() for p in _make_model("nope", mode).parameters() if p.requires_grad)
        assert trainable < full_trainable


def test_forward_shape_all_attention_modes():
    tok = Tokenizer()
    x = torch.randint(0, tok.vocab_size, (4, 20))
    for variant in PE_VARIANTS:
        for mode in ATTENTION_MODES:
            model = _make_model(variant, mode)
            assert model(input_ids=x)["logits"].shape == (4, 20, tok.vocab_size)


def test_generate_shape_and_stops():
    tok = Tokenizer()
    model = _make_model("rope", "k_only_random")
    prompt = torch.randint(0, tok.vocab_size, (3, 8))
    gen = model.generate(prompt, max_new_tokens=10, eos_id=tok.eos_id)
    assert gen.shape[0] == 3 and gen.shape[1] <= 10


def test_absolute_pe_survives_ood_length():
    tok = Tokenizer()
    model = _make_model("absolute", "full")
    x = torch.randint(0, tok.vocab_size, (2, 80))
    assert model(input_ids=x)["logits"].shape == (2, 80, tok.vocab_size)


def test_k_only_identity_has_no_trainable_qv_projections():
    model = _make_model("nope", "k_only_identity")
    param_names = [name for name, _ in model.named_parameters()]
    assert not any("q_proj" in name for name in param_names)
    assert not any("v_proj" in name for name in param_names)


def test_runs_on_cpu():
    model = _make_model("nope", "full")
    assert next(model.parameters()).device.type == "cpu"
