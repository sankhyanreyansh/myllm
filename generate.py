from pathlib import Path

import torch
import torch.nn.functional as F

from config import GPTConfig, TrainConfig
from data import DEFAULT_TOKENIZER_PATH, Tokenizer, load_tokenizer
from model import GPT


def latest_checkpoint(runs_dir: str | Path = TrainConfig.runs_dir) -> str:
    """Return the most recently modified runs/<run_id>/checkpoints/best.pt path."""
    candidates = list(Path(runs_dir).glob("*/checkpoints/best.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoints found under {runs_dir}/*/checkpoints/best.pt. "
            "Run train.py or pass ckpt_path explicitly."
        )
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return str(newest)


def load_model(ckpt_path: str) -> tuple[GPT, GPTConfig, torch.device]:
    """Safely load a checkpoint with weights_only=True and return model on its device in eval mode."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ckpt["model_cfg"])
    device = torch.device(cfg.device)
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, cfg, device


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    max_seq_len: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
) -> list[int]:
    """Autoregressively sample max_new_tokens from model, cropping context to max_seq_len."""
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -max_seq_len:]
        logits, _ = model(idx_cond)
        next_logits = logits[:, -1, :]

        if temperature == 0:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, next_logits.size(-1))
                top_vals, _ = torch.topk(next_logits, k)
                next_logits = next_logits.masked_fill(
                    next_logits < top_vals[:, [-1]], float("-inf")
                )
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, next_id), dim=1)

    return idx[0].tolist()


def generate_text(
    model: GPT,
    tok: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int | None = 40,
) -> str:
    """Encode a prompt, generate max_new_tokens, and decode back to text."""
    prompt_ids = tok.encode(prompt) or [tok.eot_token_id]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids = generate(
        model=model,
        idx=idx,
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        temperature=temperature,
        top_k=top_k if top_k and top_k > 0 else None,
    )
    return tok.decode(out_ids)


def main(
    prompt: str = "Once upon a time",
    max_new_tokens: int = 150,
    temperature: float = 0.8,
    top_k: int | None = 40,
    ckpt_path: str | None = None,
    tokenizer_path: str = str(DEFAULT_TOKENIZER_PATH),
) -> None:
    resolved_ckpt = ckpt_path or latest_checkpoint()
    model, cfg, device = load_model(resolved_ckpt)
    tok = load_tokenizer(tokenizer_path)
    print(
        generate_text(
            model=model,
            tok=tok,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            max_seq_len=cfg.sequence_length,
            device=device,
            temperature=temperature,
            top_k=top_k,
        )
    )


if __name__ == "__main__":
    main(
        prompt="The god of stories",
        max_new_tokens=150,
        temperature=0.8,
        top_k=40,
    )
