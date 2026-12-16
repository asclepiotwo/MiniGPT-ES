"""Tests unitarios para el tokenizador BPE en español."""

from pathlib import Path

from model.tokenizer import (
    ASSISTANT_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    USER_TOKEN,
    SpanishTokenizer,
)

SPANISH_CORPUS = [
    "¡Hola! ¿Cómo estás hoy? Espero que tengas un excelente día en España.",
    "La programación en Python y PyTorch permite entrenar modelos lingüísticos pequeños.",
    "El niño comió piña, jamón y paella bajo el cálido sol de Andalucía.",
    "Los pingüinos, las cigüeñas y los ñandúes tienen nombres con diéresis y eñe.",
    "¿Qué hora es? Son las tres y cuarto; mañana habrá reunión en la universidad.",
    "Árbol, camión, corazón, música, rápido, útil, pingüino, Ñandú, Ávila, León.",
    "<|user|>¿Cuál es la capital de España?<|assistant|>La capital de España es Madrid.<|eos|>",
    "<|user|>Explícame qué es la atención causal.<|assistant|>Permite mirar solo tokens pasados.<|eos|>",
] * 12


def test_special_tokens_have_fixed_ids() -> None:
    tok = SpanishTokenizer.train(SPANISH_CORPUS, vocab_size=512, min_frequency=1)

    assert tok.pad_id == 0
    assert tok.user_id == 1
    assert tok.assistant_id == 2
    assert tok.eos_id == 3
    assert tok.vocab_size <= 512

    for expected_id, special_tok in enumerate(SPECIAL_TOKENS):
        encoded = tok.encode(special_tok, add_special_tokens=False)
        assert encoded == [expected_id]
        assert tok.decode_token(expected_id) == special_tok


def test_spanish_roundtrip_preserves_accents_ene_and_punctuation() -> None:
    tok = SpanishTokenizer.train(SPANISH_CORPUS, vocab_size=512, min_frequency=1)

    samples = [
        "¡Qué alegría verte, niño! ¿Tomamos un café con pingüinos?",
        "Árboles, canciones, corazones, Ñandúes y cigüeñas.",
        "¿Por qué la lingüística española usa tildes y signos ¿¡?",
    ]
    for text in samples:
        ids = tok.encode(text)
        assert len(ids) > 0
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert decoded == text


def test_chat_turn_formatting_and_skip_special_tokens() -> None:
    tok = SpanishTokenizer.train(SPANISH_CORPUS, vocab_size=512, min_frequency=1)

    prompt = tok.format_chat_turn("¿Cómo te llamas?")
    assert prompt == f"{USER_TOKEN}¿Cómo te llamas?{ASSISTANT_TOKEN}"
    prompt_ids = tok.encode(prompt)
    assert prompt_ids[0] == tok.user_id
    assert prompt_ids[-1] == tok.assistant_id

    full_turn = tok.format_chat_turn("Hola", "¡Hola! ¿En qué te ayudo?")
    assert full_turn == f"{USER_TOKEN}Hola{ASSISTANT_TOKEN}¡Hola! ¿En qué te ayudo?{EOS_TOKEN}"
    full_ids = tok.encode(full_turn)
    assert full_ids[0] == tok.user_id
    assert full_ids[-1] == tok.eos_id
    assert tok.decode(full_ids, skip_special_tokens=True) == "Hola¡Hola! ¿En qué te ayudo?"
    assert tok.decode(full_ids, skip_special_tokens=False) == full_turn


def test_save_and_load_tokenizer(tmp_path: Path) -> None:
    tok = SpanishTokenizer.train(SPANISH_CORPUS, vocab_size=512, min_frequency=1)
    save_path = tmp_path / "nested" / "tokenizer.json"
    tok.save(save_path)
    assert save_path.exists()

    reloaded = SpanishTokenizer.load(save_path)
    text = f"{USER_TOKEN}¿Año nuevo en España?{ASSISTANT_TOKEN}¡Sí, feliz año!{EOS_TOKEN}"
    assert reloaded.encode(text) == tok.encode(text)
    assert reloaded.decode(reloaded.encode(text)) == text
    assert reloaded.pad_id == tok.pad_id
    assert reloaded.eos_id == tok.eos_id
