"""Tests unitarios para la arquitectura MiniGPT (Transformer Decoder-only)."""

import pytest
import torch

from model.gpt import GPTConfig, MiniGPT


def test_presets_and_parameter_counts() -> None:
    small_cfg = GPTConfig.small(vocab_size=4096)
    assert small_cfg.n_layer == 6
    assert small_cfg.n_head == 6
    assert small_cfg.n_embd == 384
    assert small_cfg.block_size == 256

    small_model = MiniGPT(small_cfg)
    small_params = small_model.num_parameters()
    # Con vocab=4096 y weight tying, ~12.2M parámetros (alrededor de 10M)
    assert 9_000_000 <= small_params <= 15_000_000

    tiny_cfg = GPTConfig.tiny(vocab_size=256)
    tiny_model = MiniGPT(tiny_cfg)
    assert tiny_model.num_parameters() < 200_000


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(vocab_size=128, block_size=32, n_layer=2, n_head=3, n_embd=64)


def test_forward_shapes_loss_and_top_k() -> None:
    torch.manual_seed(42)
    cfg = GPTConfig.tiny(vocab_size=128)
    model = MiniGPT(cfg)
    model.eval()

    batch_size, seq_len = 2, 16
    idx = torch.randint(1, cfg.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    targets[:, -2:] = cfg.pad_token_id

    out = model(idx, targets=targets, top_k=5, return_attentions=True)

    assert out.logits.shape == (batch_size, seq_len, cfg.vocab_size)
    assert out.loss is not None and out.loss.ndim == 0 and torch.isfinite(out.loss)
    assert out.top_k_ids is not None and out.top_k_ids.shape == (batch_size, 5)
    assert out.top_k_probs is not None and out.top_k_probs.shape == (batch_size, 5)

    # Probabilidades válidas y ordenadas de mayor a menor
    assert torch.all(out.top_k_probs >= 0.0)
    assert torch.all(out.top_k_probs <= 1.0)
    assert torch.all(out.top_k_probs.sum(dim=-1) <= 1.0001)
    assert torch.all(out.top_k_probs[:, :-1] >= out.top_k_probs[:, 1:])

    # Pesos de atención: lista de n_layer tensores (B, n_head, T, T)
    assert out.attentions is not None
    assert len(out.attentions) == cfg.n_layer
    for attn in out.attentions:
        assert attn.shape == (batch_size, cfg.n_head, seq_len, seq_len)
        row_sums = attn.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_causal_mask_blocks_future_tokens() -> None:
    torch.manual_seed(7)
    cfg = GPTConfig.tiny(vocab_size=128)
    model = MiniGPT(cfg)
    model.eval()

    seq_len = 12
    idx_a = torch.randint(1, cfg.vocab_size, (1, seq_len))
    idx_b = idx_a.clone()
    # Alteramos únicamente la segunda mitad de la secuencia
    split = 6
    idx_b[:, split:] = (idx_b[:, split:] + 17) % cfg.vocab_size

    out_a = model(idx_a, return_attentions=True)
    out_b = model(idx_b, return_attentions=True)

    # Los logits hasta `split - 1` no deben verse afectados por tokens futuros
    assert torch.allclose(out_a.logits[:, :split, :], out_b.logits[:, :split, :], atol=1e-6)

    # El triángulo superior estricto de todas las matrices de atención debe ser 0 exacto
    upper_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    assert out_a.attentions is not None
    for attn in out_a.attentions:
        upper_values = attn[0, :, upper_mask]
        assert torch.all(upper_values == 0.0)


def test_generate_and_generate_stream() -> None:
    torch.manual_seed(123)
    cfg = GPTConfig.tiny(vocab_size=100)
    model = MiniGPT(cfg)
    model.eval()

    # Prompt más largo que block_size para verificar el recorte automático
    prompt = torch.randint(4, cfg.vocab_size, (1, cfg.block_size + 10))
    stream_steps = list(
        model.generate_stream(
            prompt,
            max_new_tokens=8,
            temperature=0.0,
            top_k=10,
            xray_top_k=5,
        )
    )
    assert len(stream_steps) == 8
    for step in stream_steps:
        assert isinstance(step["token_id"], int)
        assert len(step["top_k_ids"]) == 5
        assert len(step["top_k_probs"]) == 5
        assert len(step["attentions"]) == cfg.n_layer

    # Con temperature=0.0 (greedy), generate debe ser determinista y coincidir con generate_stream
    generated = model.generate(prompt, max_new_tokens=8, temperature=0.0, top_k=10)
    assert generated.shape == (1, prompt.size(1) + 8)
    assert generated[0, -8:].tolist() == [s["token_id"] for s in stream_steps]


def test_generate_stops_on_eos() -> None:
    torch.manual_seed(0)
    cfg = GPTConfig.tiny(vocab_size=64)
    model = MiniGPT(cfg)
    model.eval()

    prompt = torch.tensor([[1, 5, 6]], dtype=torch.long)
    first_step = next(model.generate_stream(prompt, max_new_tokens=5, temperature=0.0))
    forced_eos = first_step["token_id"]

    steps = list(
        model.generate_stream(
            prompt,
            max_new_tokens=10,
            temperature=0.0,
            eos_token_id=forced_eos,
        )
    )
    assert len(steps) == 1
    assert steps[0]["token_id"] == forced_eos
