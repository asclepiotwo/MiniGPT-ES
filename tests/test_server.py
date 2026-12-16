"""Tests de integración para el backend FastAPI y el streaming SSE."""

import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from model.gpt import GPTConfig, MiniGPT
from model.tokenizer import SpanishTokenizer
from server.app import create_app
from training.train import save_checkpoint


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_type = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_type = line.slice(6).strip() if hasattr(line, "slice") else line[6:].strip()
            elif line.startswith("data:"):
                data_raw += line[5:].strip()
        if data_raw:
            events.append((event_type, json.loads(data_raw)))
    return events


def test_static_frontend_routes(tmp_path: Path) -> None:
    app = create_app(
        checkpoint_path=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing_tok.json",
    )
    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "MiniGPT-ES Studio" in res_html.text

    res_css = client.get("/styles.css")
    assert res_css.status_code == 200
    assert ".xray-panel" in res_css.text

    res_js = client.get("/app.js")
    assert res_js.status_code == 200
    assert "/api/chat/stream" in res_js.text


def test_status_demo_mode(tmp_path: Path) -> None:
    app = create_app(
        checkpoint_path=tmp_path / "no_ckpt.pt",
        tokenizer_path=tmp_path / "no_tok.json",
    )
    client = TestClient(app)

    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "demo"
    assert data["device"] == "cpu"
    assert data["stage"] == "demo"
    assert data["step"] == 0
    assert data["num_parameters"] > 0
    assert data["loss_history"] == []


def test_reload_transitions_from_demo_to_trained(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "checkpoint.pt"
    tok_path = tmp_path / "tokenizer.json"

    app = create_app(checkpoint_path=ckpt_path, tokenizer_path=tok_path)
    client = TestClient(app)

    assert client.get("/api/status").json()["mode"] == "demo"

    # Crear tokenizador y checkpoint entrenado en caliente
    corpus = [
        "¡Hola! España, paella, piña y pingüino en español.",
        "<|user|>Hola<|assistant|>¡Hola! ¿Cómo estás?<|eos|>",
    ] * 10
    tok = SpanishTokenizer.train(corpus, vocab_size=320, min_frequency=1)
    tok.save(tok_path)

    cfg = GPTConfig.tiny(vocab_size=tok.vocab_size, pad_token_id=tok.pad_id)
    model = MiniGPT(cfg)
    save_checkpoint(
        ckpt_path,
        model=model,
        step=7,
        stage="sft",
        loss_history=[4.2, 3.8, 3.4],
    )

    reload_res = client.post("/api/reload")
    assert reload_res.status_code == 200
    reloaded = reload_res.json()
    assert reloaded["mode"] == "trained"
    assert reloaded["stage"] == "sft"
    assert reloaded["step"] == 7
    assert reloaded["loss_history"] == [4.2, 3.8, 3.4]
    assert reloaded["num_parameters"] == model.num_parameters()

    # Confirmar persistencia en /api/status
    status_after = client.get("/api/status").json()
    assert status_after["mode"] == "trained"
    assert status_after["step"] == 7


def test_chat_stream_sse_and_xray_payload(tmp_path: Path) -> None:
    torch.manual_seed(42)
    app = create_app(
        checkpoint_path=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing_tok.json",
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "messages": [{"role": "user", "content": "¡Hola! ¿Cómo estás?"}],
            "temperature": 0.8,
            "top_k": 20,
            "max_new_tokens": 8,
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(chunk for chunk in response.iter_text())

    events = _parse_sse_events(body)
    assert len(events) >= 2

    token_events = [payload for ev, payload in events if ev == "token"]
    done_events = [payload for ev, payload in events if ev == "done"]

    assert len(done_events) == 1
    done_payload = done_events[0]
    assert done_payload["total_tokens"] == len(token_events)
    assert done_payload["tokens_per_sec"] >= 0.0
    assert done_payload["stopped_reason"] in ("eos", "max_new_tokens")

    for tok_payload in token_events:
        assert isinstance(tok_payload["text"], str)
        assert isinstance(tok_payload["token_id"], int)
        assert tok_payload["latency_ms"] >= 0.0
        top_k = tok_payload["top_k"]
        assert len(top_k) == 5
        probs = [item["prob"] for item in top_k]
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert probs == sorted(probs, reverse=True)
        for item in top_k:
            assert isinstance(item["text"], str)
            assert isinstance(item["token_id"], int)


def test_chat_stream_truncates_long_context(tmp_path: Path) -> None:
    app = create_app(
        checkpoint_path=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing_tok.json",
    )
    client = TestClient(app)

    long_prompt = " ".join(["español"] * 250)
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "messages": [{"role": "user", "content": long_prompt}],
            "temperature": 0.0,
            "top_k": 10,
            "max_new_tokens": 5,
        },
    ) as response:
        assert response.status_code == 200
        body = "".join(chunk for chunk in response.iter_text())

    events = _parse_sse_events(body)
    assert any(ev == "done" for ev, _ in events)
