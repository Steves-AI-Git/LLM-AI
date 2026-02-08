"""
JARVIS-Core LLM - Save/load checkpoints as JSON
Deterministic, no numpy.
"""
import json
from tokenizer import vocab_to_dict, dict_to_vocab


def _tensor_to_list(t: list) -> list:
    """Recursively convert nested lists (float) to JSON-serializable form."""
    if isinstance(t[0], (int, float)):
        return [float(x) for x in t]
    return [_tensor_to_list(x) for x in t]


def _list_to_tensor(l: list) -> list:
    """Recursively ensure floats."""
    if isinstance(l[0], (int, float)):
        return [float(x) for x in l]
    return [_list_to_tensor(x) for x in l]


def save_checkpoint(
    model_params: dict[str, list],
    optimizer_state: dict | None,
    char_to_id: dict[str, int],
    config: dict,
    path: str,
) -> None:
    """
    Save checkpoint as JSON.
    config: dict with vocab_size, block_size, n_layer, n_head, n_embd, etc.
    """
    data = {
        "config": config,
        "vocab": vocab_to_dict(char_to_id),
        "model": {k: _tensor_to_list(v) for k, v in model_params.items()},
        "optimizer": None,
    }
    if optimizer_state is not None:
        data["optimizer"] = {
            "t": optimizer_state.get("t", 0),
            "m": {k: _tensor_to_list(v) for k, v in optimizer_state.get("m", {}).items()},
            "v": {k: _tensor_to_list(v) for k, v in optimizer_state.get("v", {}).items()},
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))


def load_checkpoint(path: str) -> tuple[dict, dict, dict[str, int], dict[int, str], dict]:
    """
    Load checkpoint from JSON.
    Returns: (model_params, optimizer_state, char_to_id, id_to_char, config)
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    config = data["config"]
    char_to_id, id_to_char = dict_to_vocab(data["vocab"])
    model_params = {k: _list_to_tensor(v) for k, v in data["model"].items()}
    opt_data = data.get("optimizer")
    optimizer_state = {}
    if opt_data:
        optimizer_state["t"] = opt_data.get("t", 0)
        optimizer_state["m"] = {k: _list_to_tensor(v) for k, v in opt_data.get("m", {}).items()}
        optimizer_state["v"] = {k: _list_to_tensor(v) for k, v in opt_data.get("v", {}).items()}
    return model_params, optimizer_state, char_to_id, id_to_char, config
