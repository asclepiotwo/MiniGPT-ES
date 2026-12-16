"""Tokenizador BPE en español para MiniGPT-ES Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

PAD_TOKEN = "<|pad|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
EOS_TOKEN = "<|eos|>"

SPECIAL_TOKENS: list[str] = [
    PAD_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    EOS_TOKEN,
]


class SpanishTokenizer:
    """Wrapper limpio alrededor de Hugging Face `tokenizers` BPE para español."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self._validate_special_tokens()

    def _validate_special_tokens(self) -> None:
        for token in SPECIAL_TOKENS:
            if self._tokenizer.token_to_id(token) is None:
                raise ValueError(
                    f"El token especial requerido '{token}' no existe en el vocabulario."
                )

    @classmethod
    def _build_base_tokenizer(cls) -> Tokenizer:
        tokenizer = Tokenizer(models.BPE())
        # NFC conserva tildes (áéíóúü) y ñ/Ñ en su forma canónica Unicode.
        tokenizer.normalizer = normalizers.NFC()
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        return tokenizer

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> SpanishTokenizer:
        """Entrena un tokenizador BPE en español desde un iterable de textos."""
        if vocab_size < len(SPECIAL_TOKENS) + len(pre_tokenizers.ByteLevel.alphabet()):
            raise ValueError(
                f"vocab_size ({vocab_size}) es demasiado pequeño para ByteLevel + tokens especiales."
            )

        tokenizer = cls._build_base_tokenizer()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def train_from_files(
        cls,
        files: Sequence[str | Path],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> SpanishTokenizer:
        """Entrena un tokenizador BPE en español desde uno o varios archivos de texto."""
        file_paths = [str(Path(f)) for f in files]
        if not file_paths:
            raise ValueError("Se requiere al menos un archivo para entrenar el tokenizador.")

        tokenizer = cls._build_base_tokenizer()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tokenizer.train(file_paths, trainer=trainer)
        return cls(tokenizer)

    def save(self, path: str | Path) -> None:
        """Guarda el tokenizador en formato JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(target))

    @classmethod
    def load(cls, path: str | Path) -> SpanishTokenizer:
        """Carga un tokenizador previamente guardado desde disco."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"No se encontró el archivo del tokenizador: {source}")
        tokenizer = Tokenizer.from_file(str(source))
        return cls(tokenizer)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Codifica texto en español a una lista de IDs de tokens."""
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decodifica una secuencia de IDs a texto UTF-8."""
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def decode_token(self, token_id: int) -> str:
        """Decodifica un único token ID a texto legible para inspección en Rayos X."""
        return self._tokenizer.decode([int(token_id)], skip_special_tokens=False)

    def format_chat_turn(self, user_text: str, assistant_text: str | None = None) -> str:
        """Formatea un turno de conversación con las etiquetas especiales del modelo."""
        prompt = f"{USER_TOKEN}{user_text}{ASSISTANT_TOKEN}"
        if assistant_text is not None:
            return f"{prompt}{assistant_text}{EOS_TOKEN}"
        return prompt

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        token_id = self._tokenizer.token_to_id(PAD_TOKEN)
        assert token_id is not None
        return token_id

    @property
    def user_id(self) -> int:
        token_id = self._tokenizer.token_to_id(USER_TOKEN)
        assert token_id is not None
        return token_id

    @property
    def assistant_id(self) -> int:
        token_id = self._tokenizer.token_to_id(ASSISTANT_TOKEN)
        assert token_id is not None
        return token_id

    @property
    def eos_id(self) -> int:
        token_id = self._tokenizer.token_to_id(EOS_TOKEN)
        assert token_id is not None
        return token_id
