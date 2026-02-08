"""
JARVIS-Core LLM - Load checkpoint, generate with greedy/temperature/top-k
"""
import math
import random
import sys
from checkpoint import load_checkpoint
from model import GPTModel


FOOTER = "\n\nGenerated text is model output, not verified facts."


def softmax_sample(logits: list[float], temperature: float = 1.0) -> int:
    """Sample from logits using temperature."""
    if temperature <= 0:
        return logits.index(max(logits))
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    probs = [math.exp(x - m) for x in scaled]
    s = sum(probs)
    probs = [p / s for p in probs]
    r = random.random()
    cum = 0.0
    for i, p in enumerate(probs):
        cum += p
        if r <= cum:
            return i
    return len(probs) - 1


def top_k_filter(logits: list[float], k: int) -> list[float]:
    """Zero out logits not in top-k, preserve others."""
    if k <= 0:
        return logits
    indexed = [(i, logits[i]) for i in range(len(logits))]
    indexed.sort(key=lambda x: x[1], reverse=True)
    threshold = indexed[min(k - 1, len(indexed) - 1)][1]
    return [logits[i] if logits[i] >= threshold else -1e9 for i in range(len(logits))]


def generate(
    model: GPTModel,
    input_ids: list[int],
    max_new_tokens: int,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    temperature: float = 1.0,
    top_k: int = 0,
    greedy: bool = False,
) -> str:
    """
    Generate text autoregressively.
    greedy: use argmax. Else use temperature/top-k sampling.
    """
    ids = list(input_ids)
    block_size = model.block_size
    for _ in range(max_new_tokens):
        context = ids[-block_size:] if len(ids) >= block_size else ids
        # Pad to block_size if needed
        if len(context) < block_size:
            pad_len = block_size - len(context)
            context = [0] * pad_len + context
        batch = [context]
        logits, _ = model.forward(batch, targets=None)
        next_logits = logits[0][-1]
        if greedy:
            next_id = next_logits.index(max(next_logits))
        else:
            if top_k > 0:
                next_logits = top_k_filter(next_logits, top_k)
            next_id = softmax_sample(next_logits, temperature)
        ids.append(next_id)
    return "".join(id_to_char.get(i, "") for i in ids[len(input_ids) :])


def main():
    if len(sys.argv) < 2:
        print("Usage: python infer.py <checkpoint_path> [prompt] [--greedy] [--temp T] [--topk K] [--max N]")
        sys.exit(1)
    ckpt_path = sys.argv[1]
    args = sys.argv[2:]
    prompt = ""
    greedy = False
    temp = 0.8
    top_k = 40
    max_tokens = 100
    i = 0
    while i < len(args):
        if args[i] == "--greedy":
            greedy = True
        elif args[i] == "--temp" and i + 1 < len(args):
            temp = float(args[i + 1])
            i += 1
        elif args[i] == "--topk" and i + 1 < len(args):
            top_k = int(args[i + 1])
            i += 1
        elif args[i] == "--max" and i + 1 < len(args):
            max_tokens = int(args[i + 1])
            i += 1
        elif not args[i].startswith("--"):
            prompt = args[i]
        i += 1
    if not prompt:
        prompt = "The "
    model_params, _, char_to_id, id_to_char, config = load_checkpoint(ckpt_path)
    model = GPTModel(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        n_layer=config["n_layer"],
        n_head=config["n_head"],
        n_embd=config["n_embd"],
    )
    model.params = model_params
    input_ids = [char_to_id[c] for c in prompt if c in char_to_id]
    if not input_ids:
        input_ids = [0]
    out = generate(
        model,
        input_ids,
        max_new_tokens=max_tokens,
        char_to_id=char_to_id,
        id_to_char=id_to_char,
        temperature=temp,
        top_k=top_k,
        greedy=greedy,
    )
    print(prompt + out + FOOTER)


if __name__ == "__main__":
    main()
