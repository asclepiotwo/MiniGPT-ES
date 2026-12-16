"""Motor de entrenamiento (pretrain y SFT) para MiniGPT-ES Studio."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from model.gpt import GPTConfig, MiniGPT
from model.tokenizer import SpanishTokenizer

IGNORE_INDEX = -100


@dataclass
class TrainConfig:
    """Configuración de entrenamiento para pre-entrenamiento y SFT."""

    stage: str = "pretrain"
    preset: str = "small"
    max_steps: int = 1000
    batch_size: int = 16
    grad_accum_steps: int = 1
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    use_amp: bool = True
    log_interval: int = 20
    save_interval: int = 200
    checkpoint_path: str = "checkpoints/checkpoint.pt"
    init_from: Optional[str] = None
    resume: bool = False
    device: Optional[str] = None

    def __post_init__(self) -> None:
        if self.stage not in ("pretrain", "sft"):
            raise ValueError(f"stage debe ser 'pretrain' o 'sft', recibido: {self.stage}")
        if self.preset not in ("small", "tiny"):
            raise ValueError(f"preset debe ser 'small' o 'tiny', recibido: {self.preset}")
        if self.max_steps <= 0:
            raise ValueError("max_steps debe ser mayor que 0.")
        if self.batch_size <= 0:
            raise ValueError("batch_size debe ser mayor que 0.")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps debe ser mayor que 0.")


class PretrainDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset de texto plano troceado en bloques contiguos de longitud `block_size`."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: SpanishTokenizer,
        block_size: int,
    ) -> None:
        self.block_size = block_size
        self.examples: list[tuple[torch.Tensor, torch.Tensor]] = []

        token_stream: list[int] = []
        for text in texts:
            clean = text.strip()
            if not clean:
                continue
            token_stream.extend(tokenizer.encode(clean, add_special_tokens=False))
            token_stream.append(tokenizer.eos_id)

        if len(token_stream) < 2:
            raise ValueError("El corpus de pre-entrenamiento no contiene suficientes tokens.")

        if len(token_stream) < block_size + 1:
            x_ids = token_stream[:-1]
            y_ids = token_stream[1:]
            pad_len = block_size - len(x_ids)
            x_ids = x_ids + [tokenizer.pad_id] * pad_len
            y_ids = y_ids + [IGNORE_INDEX] * pad_len
            self.examples.append(
                (torch.tensor(x_ids, dtype=torch.long), torch.tensor(y_ids, dtype=torch.long))
            )
        else:
            for start in range(0, len(token_stream) - block_size, block_size):
                chunk = token_stream[start : start + block_size + 1]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                self.examples.append((x, y))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[idx]


def _normalize_turns(
    record: Any,
) -> list[tuple[str, str]]:
    """Normaliza distintos formatos de diálogo a pares (user, assistant)."""
    if isinstance(record, tuple) and len(record) == 2:
        return [(str(record[0]), str(record[1]))]
    if isinstance(record, list):
        return [(str(u), str(a)) for u, a in record]
    if isinstance(record, dict):
        if "user" in record and "assistant" in record:
            return [(str(record["user"]), str(record["assistant"]))]
        if "turns" in record:
            turns: list[tuple[str, str]] = []
            for turn in record["turns"]:
                if isinstance(turn, dict):
                    turns.append((str(turn["user"]), str(turn["assistant"])))
                else:
                    turns.append((str(turn[0]), str(turn[1])))
            return turns
        if "messages" in record:
            turns = []
            pending_user: Optional[str] = None
            for msg in record["messages"]:
                role = str(msg.get("role", "")).lower()
                content = str(msg.get("content", ""))
                if role in ("user", "prompter"):
                    pending_user = content
                elif role == "assistant" and pending_user is not None:
                    turns.append((pending_user, content))
                    pending_user = None
            return turns
    raise ValueError(f"Formato de registro SFT no soportado: {type(record).__name__}")


def build_sft_example(
    turns: Sequence[tuple[str, str] | dict[str, str]],
    tokenizer: SpanishTokenizer,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construye `(x, y)` para SFT con loss masking `-100` en usuario y padding."""
    full_ids: list[int] = []
    full_labels: list[int] = []

    for turn in turns:
        if isinstance(turn, dict):
            user_text = str(turn["user"])
            assistant_text = str(turn["assistant"])
        else:
            user_text, assistant_text = str(turn[0]), str(turn[1])

        user_tokens = (
            [tokenizer.user_id]
            + tokenizer.encode(user_text, add_special_tokens=False)
            + [tokenizer.assistant_id]
        )
        assistant_tokens = tokenizer.encode(assistant_text, add_special_tokens=False) + [
            tokenizer.eos_id
        ]

        full_ids.extend(user_tokens)
        full_labels.extend([IGNORE_INDEX] * len(user_tokens))

        full_ids.extend(assistant_tokens)
        full_labels.extend(assistant_tokens)

    if len(full_ids) < 2:
        raise ValueError("El ejemplo SFT debe contener al menos 2 tokens.")

    x_ids = full_ids[:-1][:block_size]
    y_ids = full_labels[1:][:block_size]

    pad_len = block_size - len(x_ids)
    if pad_len > 0:
        x_ids = x_ids + [tokenizer.pad_id] * pad_len
        y_ids = y_ids + [IGNORE_INDEX] * pad_len

    return torch.tensor(x_ids, dtype=torch.long), torch.tensor(y_ids, dtype=torch.long)


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset supervisado de diálogos `<|user|> ... <|assistant|> ... <|eos|>`."""

    def __init__(
        self,
        records: Sequence[Any],
        tokenizer: SpanishTokenizer,
        block_size: int,
    ) -> None:
        self.block_size = block_size
        self.examples: list[tuple[torch.Tensor, torch.Tensor]] = []

        for record in records:
            turns = _normalize_turns(record)
            if not turns:
                continue
            x, y = build_sft_example(turns, tokenizer, block_size)
            # Evita ejemplos donde todo el objetivo quedó en -100 (ej. prompt mayor que block_size).
            if int((y != IGNORE_INDEX).sum().item()) == 0:
                continue
            self.examples.append((x, y))

        if not self.examples:
            raise ValueError("El dataset SFT no produjo ningún ejemplo válido tras el filtrado.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[idx]


def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Calcula el learning rate con warmup lineal y decaimiento coseno."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    if max_steps <= warmup_steps:
        return max_lr
    decay_ratio = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def create_optimizer(
    model: MiniGPT,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Crea AdamW aplicando weight decay solo a matrices 2D+ (sin biases ni LayerNorm)."""
    decay_params = [
        p for _, p in model.named_parameters() if p.requires_grad and p.dim() >= 2
    ]
    nodecay_params = [
        p for _, p in model.named_parameters() if p.requires_grad and p.dim() < 2
    ]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95))


def save_checkpoint(
    path: str | Path,
    model: MiniGPT,
    step: int,
    stage: str,
    loss_history: Sequence[float],
) -> Path:
    """Guarda el checkpoint con pesos, configuración, paso actual, etapa e historial de loss."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": model.config.to_dict(),
        "step": int(step),
        "stage": str(stage),
        "loss_history": [float(v) for v in loss_history],
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[MiniGPT, dict[str, Any]]:
    """Carga un checkpoint desde disco reconstruyendo `MiniGPT` y sus metadatos."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint: {source}")

    ckpt = torch.load(source, map_location=device, weights_only=True)
    config = GPTConfig.from_dict(ckpt["config"])
    model = MiniGPT(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    return model, ckpt


def build_model_from_preset(preset: str, vocab_size: int, pad_token_id: int = 0) -> MiniGPT:
    """Instancia `MiniGPT` usando uno de los presets (`small` o `tiny`)."""
    if preset == "small":
        cfg = GPTConfig.small(vocab_size=vocab_size, pad_token_id=pad_token_id)
    elif preset == "tiny":
        cfg = GPTConfig.tiny(vocab_size=vocab_size, pad_token_id=pad_token_id)
    else:
        raise ValueError(f"Preset desconocido: {preset}")
    return MiniGPT(cfg)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    model: MiniGPT,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    config: TrainConfig,
    start_step: int = 0,
    initial_loss_history: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Ejecuta el bucle completo de entrenamiento en CPU o CUDA con soporte AMP."""
    _set_seed(config.seed)
    device = (
        torch.device(config.device)
        if config.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_enabled = bool(config.use_amp and device.type == "cuda")

    model.to(device)
    model.train()

    effective_batch = min(config.batch_size, len(dataset))
    loader = DataLoader(dataset, batch_size=effective_batch, shuffle=True, drop_last=False)
    data_iter = iter(loader)

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            return next(data_iter)

    optimizer = create_optimizer(model, lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    loss_history: list[float] = list(initial_loss_history) if initial_loss_history else []
    current_step = start_step
    t0 = time.perf_counter()

    for step_idx in range(start_step, config.max_steps):
        lr = get_lr(
            step=step_idx,
            warmup_steps=config.warmup_steps,
            max_steps=config.max_steps,
            max_lr=config.learning_rate,
            min_lr=config.min_lr,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(config.grad_accum_steps):
            x, y = next_batch()
            x = x.to(device)
            y = y.to(device)

            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else nullcontext()
            )
            with autocast_ctx:
                out = model(
                    x,
                    targets=y,
                    return_attentions=False,
                    return_top_k=False,
                    ignore_index=IGNORE_INDEX,
                )
                assert out.loss is not None
                scaled_loss = out.loss / float(config.grad_accum_steps)

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(out.loss.detach().item()) / float(config.grad_accum_steps)

        if scaler is not None:
            scaler.unscale_(optimizer)

        if config.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        current_step = step_idx + 1
        loss_history.append(accum_loss)

        if config.log_interval > 0 and (
            current_step % config.log_interval == 0 or current_step == config.max_steps
        ):
            elapsed = time.perf_counter() - t0
            print(
                f"[{config.stage}] step {current_step}/{config.max_steps} "
                f"| loss={accum_loss:.4f} | lr={lr:.2e} | {elapsed:.1f}s"
            )

        if config.save_interval > 0 and current_step % config.save_interval == 0:
            save_checkpoint(
                config.checkpoint_path,
                model=model,
                step=current_step,
                stage=config.stage,
                loss_history=loss_history,
            )

    saved_path = save_checkpoint(
        config.checkpoint_path,
        model=model,
        step=current_step,
        stage=config.stage,
        loss_history=loss_history,
    )

    return {
        "step": current_step,
        "stage": config.stage,
        "loss_history": loss_history,
        "checkpoint_path": str(saved_path),
        "device": str(device),
        "amp_enabled": amp_enabled,
    }


def prepare_model_for_training(
    config: TrainConfig,
    tokenizer: SpanishTokenizer,
) -> tuple[MiniGPT, int, list[float]]:
    """Inicializa un modelo nuevo o carga un checkpoint base/reanudado."""
    source_ckpt = config.init_from
    if source_ckpt is None and config.resume and Path(config.checkpoint_path).exists():
        source_ckpt = config.checkpoint_path

    if source_ckpt is not None:
        model, ckpt = load_checkpoint(source_ckpt, device="cpu")
        if model.config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                f"El vocabulario del checkpoint ({model.config.vocab_size}) no coincide "
                f"con el tokenizador ({tokenizer.vocab_size})."
            )
        if config.resume:
            return model, int(ckpt["step"]), list(ckpt.get("loss_history", []))
        return model, 0, []

    model = build_model_from_preset(
        preset=config.preset,
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_id,
    )
    return model, 0, []


def load_pretrain_texts(path: str | Path) -> list[str]:
    """Lee un archivo `.txt` (un documento/párrafo por línea) o `.jsonl` con clave `text`."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos: {source}")

    texts: list[str] = []
    if source.suffix == ".jsonl":
        with source.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" in obj and str(obj["text"]).strip():
                    texts.append(str(obj["text"]))
    else:
        with source.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    texts.append(line.strip())
    return texts


def load_sft_records(path: str | Path) -> list[dict[str, Any]]:
    """Lee un archivo `.jsonl` o `.json` con ejemplos conversacionales para SFT."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No se encontró el archivo SFT: {source}")

    if source.suffix == ".json":
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("El archivo JSON SFT debe contener una lista de registros.")
        return data

    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrenamiento de MiniGPT-ES (pretrain y SFT en español)."
    )
    parser.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--preset", choices=("small", "tiny"), default="small")
    parser.add_argument("--data", required=True, help="Ruta a datos (.txt o .jsonl).")
    parser.add_argument(
        "--tokenizer",
        default="checkpoints/tokenizer.json",
        help="Ruta del tokenizador JSON.",
    )
    parser.add_argument(
        "--train-tokenizer",
        action="store_true",
        help="Entrena un tokenizador nuevo desde --data si aún no existe.",
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--init-from", default=None, help="Checkpoint inicial opcional.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reanuda step y loss_history desde --init-from o --out.",
    )
    parser.add_argument("--out", default="checkpoints/checkpoint.pt")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> dict[str, Any]:
    args = _parse_args(argv)
    tok_path = Path(args.tokenizer)

    if args.train_tokenizer and not tok_path.exists():
        if args.stage != "pretrain":
            raise ValueError("--train-tokenizer solo se admite en etapa pretrain.")
        texts = load_pretrain_texts(args.data)
        tokenizer = SpanishTokenizer.train(texts, vocab_size=args.vocab_size)
        tokenizer.save(tok_path)
    else:
        tokenizer = SpanishTokenizer.load(tok_path)

    train_cfg = TrainConfig(
        stage=args.stage,
        preset=args.preset,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        use_amp=not args.no_amp,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        checkpoint_path=args.out,
        init_from=args.init_from,
        resume=args.resume,
        device=args.device,
    )

    model, start_step, history = prepare_model_for_training(train_cfg, tokenizer)
    block_size = model.config.block_size

    if args.stage == "pretrain":
        texts = load_pretrain_texts(args.data)
        dataset: Dataset[tuple[torch.Tensor, torch.Tensor]] = PretrainDataset(
            texts, tokenizer, block_size
        )
    else:
        records = load_sft_records(args.data)
        dataset = SFTDataset(records, tokenizer, block_size)

    return train_model(
        model=model,
        dataset=dataset,
        config=train_cfg,
        start_step=start_step,
        initial_loss_history=history,
    )


if __name__ == "__main__":
    main()
