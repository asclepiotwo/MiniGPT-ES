"""Tests de entrenamiento, loss masking SFT y smoke test en CPU."""

import json
from pathlib import Path

import torch

from model.gpt import MiniGPT
from model.tokenizer import SpanishTokenizer
from training.train import (
    IGNORE_INDEX,
    PretrainDataset,
    SFTDataset,
    TrainConfig,
    build_sft_example,
    get_lr,
    load_checkpoint,
    main as train_cli_main,
    prepare_model_for_training,
    train_model,
)

SPANISH_PRETRAIN_TEXTS = [
    "España es un país diverso con montañas, playas y una historia cultural muy rica.",
    "La paella valenciana, el gazpacho andaluz y la tortilla española son platos tradicionales.",
    "Los niños aprenden matemáticas, lengua española y ciencias naturales en la escuela.",
    "El ñandú corre rápido por la llanura mientras los pingüinos nadan en aguas frías.",
    "¿Sabías que el castellano utiliza tildes y la letra ñ para distinguir significados?",
    "Mañana por la tarde estudiaremos redes neuronales y modelos Transformer desde cero.",
] * 8

SPANISH_SFT_RECORDS = [
    {
        "user": "¿Cuál es la capital de España?",
        "assistant": "La capital de España es Madrid.",
    },
    {
        "user": "Dime una fruta con tilde o ñ.",
        "assistant": "¡Claro! La piña y el melocotón son frutas deliciosas.",
    },
    {
        "user": "¿Qué hace un Transformer?",
        "assistant": "Usa atención causal para predecir el siguiente token en español.",
    },
] * 4


def _train_tiny_tokenizer() -> SpanishTokenizer:
    corpus = SPANISH_PRETRAIN_TEXTS + [
        f"{r['user']} {r['assistant']}" for r in SPANISH_SFT_RECORDS
    ]
    return SpanishTokenizer.train(corpus, vocab_size=384, min_frequency=1)


def test_sft_loss_masking_ignores_user_and_padding() -> None:
    tok = _train_tiny_tokenizer()
    user_text = "¿Cómo estás?"
    assistant_text = "¡Muy bien!"

    block_size = 64
    x, y = build_sft_example([(user_text, assistant_text)], tok, block_size=block_size)

    assert x.shape == (block_size,)
    assert y.shape == (block_size,)

    user_tokens = [tok.user_id] + tok.encode(user_text, add_special_tokens=False) + [tok.assistant_id]
    assistant_tokens = tok.encode(assistant_text, add_special_tokens=False) + [tok.eos_id]

    # Antes de `<|assistant|>`, todos los objetivos deben ser -100
    assistant_pos = len(user_tokens) - 1
    assert int(x[assistant_pos].item()) == tok.assistant_id
    assert torch.all(y[:assistant_pos] == IGNORE_INDEX)

    # Desde `<|assistant|>` hasta el final de la respuesta + `<|eos|>`, los targets son reales
    expected_targets = torch.tensor(assistant_tokens, dtype=torch.long)
    actual_targets = y[assistant_pos : assistant_pos + len(assistant_tokens)]
    assert torch.equal(actual_targets, expected_targets)

    # Todo el relleno posterior debe tener x == pad_id y y == -100
    pad_start = assistant_pos + len(assistant_tokens)
    assert torch.all(x[pad_start:] == tok.pad_id)
    assert torch.all(y[pad_start:] == IGNORE_INDEX)


def test_lr_schedule_warmup_and_cosine_decay() -> None:
    lr0 = get_lr(step=0, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4)
    lr_warmup_end = get_lr(step=9, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4)
    lr_mid = get_lr(step=55, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4)
    lr_end = get_lr(step=100, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4)

    assert 0.0 < lr0 < lr_warmup_end
    assert abs(lr_warmup_end - 1e-3) < 1e-9
    assert 1e-4 < lr_mid < 1e-3
    assert abs(lr_end - 1e-4) < 1e-9


def test_smoke_pretrain_checkpoint_and_sft_cpu(tmp_path: Path) -> None:
    tok = _train_tiny_tokenizer()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    pretrain_ckpt = tmp_path / "pretrain.pt"
    sft_ckpt = tmp_path / "checkpoint.pt"

    # 1. Pretrain: 3 pasos completos en CPU con preset tiny
    pretrain_cfg = TrainConfig(
        stage="pretrain",
        preset="tiny",
        max_steps=3,
        batch_size=2,
        grad_accum_steps=2,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        log_interval=1,
        save_interval=0,
        checkpoint_path=str(pretrain_ckpt),
        use_amp=True,  # debe desactivarse automáticamente en CPU sin fallar
        device="cpu",
    )
    model_pre, start_step, history = prepare_model_for_training(pretrain_cfg, tok)
    assert start_step == 0 and history == []

    pretrain_ds = PretrainDataset(SPANISH_PRETRAIN_TEXTS, tok, block_size=model_pre.config.block_size)
    pre_result = train_model(model_pre, pretrain_ds, pretrain_cfg)

    assert pretrain_ckpt.exists()
    assert pre_result["step"] == 3
    assert pre_result["stage"] == "pretrain"
    assert pre_result["amp_enabled"] is False
    assert len(pre_result["loss_history"]) == 3
    assert all(torch.isfinite(torch.tensor(v)) for v in pre_result["loss_history"])

    # Verificar contenido y recarga del checkpoint de pretrain
    reloaded_pre, ckpt_meta = load_checkpoint(pretrain_ckpt, device="cpu")
    assert ckpt_meta["stage"] == "pretrain"
    assert ckpt_meta["step"] == 3
    assert set(["model_state_dict", "config", "step", "stage", "loss_history"]).issubset(
        ckpt_meta.keys()
    )
    for k, v in model_pre.state_dict().items():
        assert torch.equal(v.cpu(), reloaded_pre.state_dict()[k].cpu())

    # 2. SFT: cargar checkpoint de pretrain y ejecutar 3 pasos de fine-tuning en CPU
    sft_cfg = TrainConfig(
        stage="sft",
        preset="tiny",
        max_steps=3,
        batch_size=2,
        grad_accum_steps=1,
        learning_rate=5e-4,
        min_lr=1e-4,
        warmup_steps=1,
        log_interval=1,
        save_interval=0,
        checkpoint_path=str(sft_ckpt),
        init_from=str(pretrain_ckpt),
        resume=False,
        device="cpu",
    )
    model_sft, sft_start, sft_hist = prepare_model_for_training(sft_cfg, tok)
    assert sft_start == 0 and sft_hist == []

    sft_ds = SFTDataset(SPANISH_SFT_RECORDS, tok, block_size=model_sft.config.block_size)
    sft_result = train_model(model_sft, sft_ds, sft_cfg)

    assert sft_ckpt.exists()
    assert sft_result["step"] == 3
    assert sft_result["stage"] == "sft"
    assert len(sft_result["loss_history"]) == 3
    assert all(torch.isfinite(torch.tensor(v)) for v in sft_result["loss_history"])

    # Recargar en MiniGPT y generar respuesta
    final_model, final_meta = load_checkpoint(sft_ckpt, device="cpu")
    assert isinstance(final_model, MiniGPT)
    assert final_meta["stage"] == "sft"
    assert final_meta["step"] == 3

    final_model.eval()
    prompt_ids = tok.encode(tok.format_chat_turn("¿Cuál es la capital de España?"))
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    out = final_model.generate(idx, max_new_tokens=6, temperature=0.8, top_k=20)
    assert out.shape == (1, len(prompt_ids) + 6)


def test_cli_train_smoke(tmp_path: Path) -> None:
    data_file = tmp_path / "pretrain.txt"
    data_file.write_text("\n".join(SPANISH_PRETRAIN_TEXTS), encoding="utf-8")

    tok_file = tmp_path / "tokenizer.json"
    out_file = tmp_path / "cli_ckpt.pt"

    result = train_cli_main(
        [
            "--stage",
            "pretrain",
            "--preset",
            "tiny",
            "--data",
            str(data_file),
            "--tokenizer",
            str(tok_file),
            "--train-tokenizer",
            "--vocab-size",
            "384",
            "--out",
            str(out_file),
            "--max-steps",
            "2",
            "--batch-size",
            "2",
            "--warmup-steps",
            "1",
            "--log-interval",
            "1",
            "--save-interval",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert tok_file.exists()
    assert out_file.exists()
    assert result["step"] == 2


def test_colab_notebook_structure() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_colab.ipynb"
    assert nb_path.exists(), "Falta notebooks/train_colab.ipynb"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    all_source = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert "training.train" in all_source
    assert "OpenAssistant/oasst1" in all_source
    assert "checkpoint.pt" in all_source
    assert "tokenizer.json" in all_source
    assert "matplotlib" in all_source
