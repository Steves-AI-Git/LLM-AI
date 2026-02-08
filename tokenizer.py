"""
JARVIS-Core LLM - Character-level tokenizer
Builds vocab from dataset. No external tokenizers.
"""
import json


def build_vocab(text: str) -> dict[str, int]:
    """Build character-level vocab from text. Returns char_to_id mapping."""
    chars = sorted(set(text))
    return {c: i for i, c in enumerate(chars)}


def build_vocab_from_file(path: str) -> tuple[dict[str, int], dict[int, str]]:
    """
    Load text from file and build vocab.
    Returns (char_to_id, id_to_char).
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    char_to_id = build_vocab(text)
    id_to_char = {i: c for c, i in char_to_id.items()}
    return char_to_id, id_to_char


def encode(text: str, char_to_id: dict[str, int]) -> list[int]:
    """Encode text to list of token ids."""
    return [char_to_id[c] for c in text]


def decode(ids: list[int], id_to_char: dict[int, str]) -> str:
    """Decode list of token ids to text."""
    return "".join(id_to_char.get(i, "") for i in ids)


def vocab_to_dict(char_to_id: dict[str, int]) -> dict[str, int]:
    """Serialize vocab for checkpoint (JSON-safe)."""
    return {c: i for c, i in char_to_id.items()}


def dict_to_vocab(d: dict[str, int]) -> tuple[dict[str, int], dict[int, str]]:
    """Deserialize vocab from checkpoint."""
    char_to_id = {c: int(i) for c, i in d.items()}
    id_to_char = {i: c for c, i in char_to_id.items()}
    return char_to_id, id_to_char
