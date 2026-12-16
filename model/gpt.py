"""Arquitectura Transformer Decoder-only (MiniGPT) desde cero en PyTorch."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    """Configuración hiperparamétrica del modelo MiniGPT."""

    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = True
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size debe ser mayor que 0.")
        if self.block_size <= 0:
            raise ValueError("block_size debe ser mayor que 0.")
        if self.n_layer <= 0:
            raise ValueError("n_layer debe ser mayor que 0.")
        if self.n_head <= 0:
            raise ValueError("n_head debe ser mayor que 0.")
        if self.n_embd <= 0:
            raise ValueError("n_embd debe ser mayor que 0.")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) debe ser divisible por n_head ({self.n_head})."
            )

    @classmethod
    def small(cls, vocab_size: int = 4096, pad_token_id: int = 0) -> GPTConfig:
        """Preset ~12M parámetros para entrenamiento en Google Colab (GPU T4)."""
        return cls(
            vocab_size=vocab_size,
            block_size=256,
            n_layer=6,
            n_head=6,
            n_embd=384,
            dropout=0.1,
            bias=True,
            pad_token_id=pad_token_id,
        )

    @classmethod
    def tiny(cls, vocab_size: int = 256, pad_token_id: int = 0) -> GPTConfig:
        """Preset diminuto para pruebas instantáneas y smoke tests en CPU."""
        return cls(
            vocab_size=vocab_size,
            block_size=64,
            n_layer=2,
            n_head=2,
            n_embd=64,
            dropout=0.0,
            bias=True,
            pad_token_id=pad_token_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GPTConfig:
        return cls(**data)


@dataclass
class GPTOutput:
    """Salida estructurada de `MiniGPT.forward` con datos para inspección."""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    top_k_ids: Optional[torch.Tensor] = None
    top_k_probs: Optional[torch.Tensor] = None
    attentions: Optional[list[torch.Tensor]] = None


class CausalSelfAttention(nn.Module):
    """Atención multi-cabeza causal implementada manualmente para exponer los pesos."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.tril(
            torch.ones(config.block_size, config.block_size, dtype=torch.bool)
        ).view(1, 1, config.block_size, config.block_size)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(
        self, x: torch.Tensor, return_attention: bool = True
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len, embed_dim = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)

        y = self.attn_dropout(attn_weights) @ v
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        y = self.resid_dropout(self.c_proj(y))

        return y, (attn_weights if return_attention else None)


class MLP(nn.Module):
    """Red feed-forward por posición con activación GELU."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class Block(nn.Module):
    """Bloque Transformer Decoder-only con Pre-LayerNorm y conexiones residuales."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, return_attention: bool = True
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.attn(self.ln_1(x), return_attention=return_attention)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, attn_weights


class MiniGPT(nn.Module):
    """Modelo de lenguaje Transformer Decoder-only entrenable desde cero."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying entre embeddings de entrada y cabeza de salida.
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # Escalado residual de GPT-2 para las proyecciones de salida.
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Devuelve el número de parámetros únicos (restando `wpe` si `non_embedding=True`)."""
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.wpe.weight.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        top_k: int = 5,
        return_attentions: bool = True,
        return_top_k: bool = True,
        ignore_index: Optional[int] = None,
    ) -> GPTOutput:
        """Ejecuta el paso hacia adelante devolviendo logits, Top-K y pesos de atención."""
        _, seq_len = idx.size()
        if seq_len > self.config.block_size:
            raise ValueError(
                f"La longitud de secuencia ({seq_len}) excede block_size ({self.config.block_size})."
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(positions)
        x = self.drop(tok_emb + pos_emb)

        attentions: Optional[list[torch.Tensor]] = [] if return_attentions else None
        for block in self.blocks:
            x, attn_weights = block(x, return_attention=return_attentions)
            if attentions is not None and attn_weights is not None:
                attentions.append(attn_weights)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            effective_ignore_index = (
                self.config.pad_token_id if ignore_index is None else ignore_index
            )
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=effective_ignore_index,
            )

        top_k_ids: Optional[torch.Tensor] = None
        top_k_probs: Optional[torch.Tensor] = None
        if return_top_k:
            k = min(max(1, top_k), self.config.vocab_size)
            last_probs = F.softmax(logits[:, -1, :], dim=-1)
            top_k_probs, top_k_ids = torch.topk(last_probs, k=k, dim=-1)

        return GPTOutput(
            logits=logits,
            loss=loss,
            top_k_ids=top_k_ids,
            top_k_probs=top_k_probs,
            attentions=attentions,
        )

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_token_id: Optional[int] = None,
        xray_top_k: int = 5,
    ) -> Iterator[dict[str, Any]]:
        """Genera tokens uno a uno exponiendo Top-K candidatos y pesos de atención."""
        if idx.size(0) != 1:
            raise ValueError("generate_stream requiere batch_size == 1.")

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            output = self.forward(
                idx_cond,
                top_k=xray_top_k,
                return_attentions=True,
                return_top_k=True,
            )
            next_logits = output.logits[:, -1, :]

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / temperature
                if top_k > 0 and top_k < scaled_logits.size(-1):
                    top_vals, _ = torch.topk(scaled_logits, top_k, dim=-1)
                    cutoff = top_vals[:, [-1]]
                    scaled_logits = scaled_logits.masked_fill(
                        scaled_logits < cutoff, float("-inf")
                    )
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            next_token_id = int(next_token.item())
            idx = torch.cat((idx, next_token), dim=1)

            assert output.top_k_ids is not None and output.top_k_probs is not None
            assert output.attentions is not None
            yield {
                "token_id": next_token_id,
                "top_k_ids": [int(t) for t in output.top_k_ids[0].tolist()],
                "top_k_probs": [float(p) for p in output.top_k_probs[0].tolist()],
                "attentions": [attn.detach() for attn in output.attentions],
            }

            if eos_token_id is not None and next_token_id == eos_token_id:
                break

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Genera una secuencia completa de tokens nuevos concatenados al prompt."""
        for step in self.generate_stream(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=eos_token_id,
        ):
            next_token = torch.tensor(
                [[step["token_id"]]], dtype=idx.dtype, device=idx.device
            )
            idx = torch.cat((idx, next_token), dim=1)
        return idx
