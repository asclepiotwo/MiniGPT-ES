"""Backend FastAPI en CPU con streaming SSE y telemetría Rayos X para MiniGPT-ES Studio."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model.gpt import GPTConfig, MiniGPT
from model.tokenizer import SpanishTokenizer
from training.train import load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "checkpoint.pt"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "checkpoints" / "tokenizer.json"
DEFAULT_WEB_DIR = PROJECT_ROOT / "web"

DEMO_SEED_CORPUS = [
    "¡Hola! Soy MiniGPT-ES en modo demostración ejecutándose en CPU local.",
    "Puedes entrenarme en Google Colab con GPU T4 y cargar tu checkpoint aquí.",
    "La programación en Python y PyTorch permite construir modelos lingüísticos desde cero.",
    "España, América Latina, café, piña, pingüino, árbol, música, corazón y ñandú.",
    "<|user|>Hola<|assistant|>¡Hola! Estoy en modo demo con pesos aleatorios.<|eos|>",
    "<|user|>¿Qué haces?<|assistant|>Muestro probabilidades Top-5 en tiempo real.<|eos|>",
] * 6


class ChatMessage(BaseModel):
    """Mensaje individual dentro del historial conversacional."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatStreamRequest(BaseModel):
    """Petición de generación con streaming SSE y parámetros de decodificación."""

    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=1, le=500)
    max_new_tokens: int = Field(default=64, ge=1, le=256)


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ModelEngine:
    """Gestor del modelo y tokenizador en CPU con soporte de recarga y Modo Demo."""

    def __init__(
        self,
        checkpoint_path: Path,
        tokenizer_path: Path,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        self._lock = threading.RLock()

        self.device = torch.device("cpu")
        self.model: MiniGPT
        self.tokenizer: SpanishTokenizer
        self.mode: Literal["trained", "demo"] = "demo"
        self.stage: str = "demo"
        self.step: int = 0
        self.loss_history: list[float] = []

        self.load()

    def load(self) -> dict[str, Any]:
        """Carga el checkpoint entrenado o inicializa Modo Demo si no existe."""
        with self._lock:
            if self.checkpoint_path.exists() and self.tokenizer_path.exists():
                tokenizer = SpanishTokenizer.load(self.tokenizer_path)
                model, meta = load_checkpoint(self.checkpoint_path, device=self.device)
                model.eval()
                self.tokenizer = tokenizer
                self.model = model
                self.mode = "trained"
                self.stage = str(meta.get("stage", "pretrain"))
                self.step = int(meta.get("step", 0))
                self.loss_history = [float(x) for x in meta.get("loss_history", [])]
            else:
                tokenizer = SpanishTokenizer.train(
                    DEMO_SEED_CORPUS,
                    vocab_size=320,
                    min_frequency=1,
                )
                cfg = GPTConfig.tiny(
                    vocab_size=tokenizer.vocab_size,
                    pad_token_id=tokenizer.pad_id,
                )
                model = MiniGPT(cfg).to(self.device)
                model.eval()
                self.tokenizer = tokenizer
                self.model = model
                self.mode = "demo"
                self.stage = "demo"
                self.step = 0
                self.loss_history = []

            return self.get_status()

    def get_status(self) -> dict[str, Any]:
        """Devuelve el estado actual del modelo cargado en CPU."""
        with self._lock:
            return {
                "mode": self.mode,
                "num_parameters": self.model.num_parameters(),
                "device": str(self.device),
                "stage": self.stage,
                "step": self.step,
                "loss_history": list(self.loss_history),
                "block_size": self.model.config.block_size,
                "vocab_size": self.model.config.vocab_size,
                "checkpoint_path": str(self.checkpoint_path),
                "tokenizer_path": str(self.tokenizer_path),
            }

    def build_prompt_ids(self, messages: list[ChatMessage]) -> list[int]:
        """Formatea el historial en turnos `<|user|>`/`<|assistant|>` recortado a `block_size`."""
        ids: list[int] = []
        for msg in messages:
            content_ids = self.tokenizer.encode(msg.content.strip(), add_special_tokens=False)
            if msg.role == "user":
                ids.append(self.tokenizer.user_id)
                ids.extend(content_ids)
            else:
                ids.append(self.tokenizer.assistant_id)
                ids.extend(content_ids)
                ids.append(self.tokenizer.eos_id)

        if messages[-1].role != "assistant":
            ids.append(self.tokenizer.assistant_id)

        max_ctx = self.model.config.block_size
        if len(ids) > max_ctx:
            ids = ids[-max_ctx:]
        return ids

    def stream_chat(self, request: ChatStreamRequest) -> Iterator[str]:
        """Genera eventos SSE (`token`, `done`, `error`) durante la inferencia en CPU."""
        try:
            with self._lock:
                prompt_ids = self.build_prompt_ids(request.messages)
                idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
                eos_id = self.tokenizer.eos_id
                model = self.model
                tokenizer = self.tokenizer

            gen_start = time.perf_counter()
            last_t = gen_start
            total_tokens = 0
            stopped_reason = "max_new_tokens"

            for step_data in model.generate_stream(
                idx,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                eos_token_id=eos_id,
                xray_top_k=5,
            ):
                now = time.perf_counter()
                latency_ms = round((now - last_t) * 1000.0, 2)
                last_t = now

                token_id = int(step_data["token_id"])
                if token_id == eos_id:
                    stopped_reason = "eos"
                    break

                token_text = tokenizer.decode_token(token_id)
                top_k_items = [
                    {
                        "text": tokenizer.decode_token(int(cand_id)),
                        "token_id": int(cand_id),
                        "prob": round(float(prob), 6),
                    }
                    for cand_id, prob in zip(
                        step_data["top_k_ids"],
                        step_data["top_k_probs"],
                    )
                ]

                total_tokens += 1
                yield _format_sse(
                    "token",
                    {
                        "text": token_text,
                        "token_id": token_id,
                        "top_k": top_k_items,
                        "latency_ms": latency_ms,
                    },
                )

            total_elapsed = max(1e-6, time.perf_counter() - gen_start)
            tokens_per_sec = round(total_tokens / total_elapsed, 2)
            yield _format_sse(
                "done",
                {
                    "total_tokens": total_tokens,
                    "tokens_per_sec": tokens_per_sec,
                    "stopped_reason": stopped_reason,
                },
            )
        except Exception as exc:  # pragma: no cover - ruta defensiva ante errores inesperados
            yield _format_sse("error", {"message": str(exc)})


def create_app(
    checkpoint_path: Optional[Path | str] = None,
    tokenizer_path: Optional[Path | str] = None,
    web_dir: Optional[Path | str] = None,
) -> FastAPI:
    """Fábrica de la aplicación FastAPI (facilita tests aislados con rutas temporales)."""
    ckpt_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT_PATH
    tok_path = Path(tokenizer_path) if tokenizer_path else DEFAULT_TOKENIZER_PATH
    static_dir = Path(web_dir) if web_dir else DEFAULT_WEB_DIR

    engine = ModelEngine(checkpoint_path=ckpt_path, tokenizer_path=tok_path)

    application = FastAPI(
        title="MiniGPT-ES Studio",
        description="Inferencia local en CPU e inspección Rayos X para MiniGPT-ES.",
        version="0.1.0",
    )
    application.state.engine = engine

    @application.get("/api/status")
    def api_status() -> dict[str, Any]:
        return engine.get_status()

    @application.post("/api/reload")
    def api_reload() -> dict[str, Any]:
        return engine.load()

    @application.post("/api/chat/stream")
    def api_chat_stream(request: ChatStreamRequest) -> StreamingResponse:
        return StreamingResponse(
            engine.stream_chat(request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    if static_dir.exists():
        application.mount(
            "/",
            StaticFiles(directory=str(static_dir), html=True),
            name="web",
        )

    return application


app = create_app()
