import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from config import GPTConfig, TrainConfig
from data import DEFAULT_TOKENIZER_PATH, get_batch, load_manifest, load_tokenizer, open_shard
from generate import generate_text
from model import GPT
from plot_runs import plot_run

INDEX_COLUMNS = (
    "run_id",
    "variant",
    "params",
    "dataset",
    "vocab_size",
    "best_val_loss",
    "final_train_loss",
    "total_pretrain_seconds",
    "tokens_seen",
    "tokens_per_sec",
    "ms_per_step",
    "device",
    "precision",
    "checkpoint_path",
)


def make_run_id(variant: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    safe_variant = "".join(c if c.isalnum() or c in "-_" else "_" for c in variant).strip("_")
    return f"{ts}_{safe_variant or 'run'}"


def collect_hardware_info(model_cfg: GPTConfig, train_cfg: TrainConfig) -> dict[str, object]:
    return {
        "device": model_cfg.device,
        "precision": train_cfg.precision,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
    }


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def save_checkpoint_atomic(payload: dict[str, object], path: Path) -> None:
    """Write checkpoint to a sibling temp file and atomically replace path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def upsert_index_row(index_path: Path, row: dict[str, object]) -> None:
    """Insert or update a leaderboard row keyed by run_id to avoid duplicate entries on resume."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    if index_path.is_file() and index_path.stat().st_size > 0:
        with index_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    replaced = False
    for idx, existing in enumerate(rows):
        if existing.get("run_id") == row["run_id"]:
            rows[idx] = row
            replaced = True
            break
    if not replaced:
        rows.append(row)

    tmp_path = index_path.with_suffix(index_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, index_path)


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by optional cosine decay to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    if not cfg.decay_lr:
        return cfg.learning_rate
    if step >= cfg.max_steps:
        return cfg.min_lr
    decay_ratio = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_val_loss(
    model: GPT,
    val_data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_iters: int,
) -> float:
    """Estimate average validation loss over eval_iters random batches."""
    model.eval()
    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch(val_data, batch_size, seq_len, device)
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def configure_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    """Create AdamW with weight decay only on 2D+ weights."""
    decay_params, nodecay_params = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
    )


def save_fixed_prompt_samples(
    model: GPT,
    model_cfg: GPTConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    out_path: Path,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
) -> None:
    """Generate deterministic fixed-prompt completions into runs/<run_id>/samples/."""
    tok = load_tokenizer(tokenizer_path)
    model.eval()
    chunks = []
    for prompt in train_cfg.fixed_prompts:
        text = generate_text(
            model=model,
            tok=tok,
            prompt=prompt,
            max_new_tokens=train_cfg.sample_max_new_tokens,
            max_seq_len=model_cfg.sequence_length,
            device=device,
            temperature=train_cfg.sample_temperature,
            top_k=train_cfg.sample_top_k,
        )
        chunks.append(f"=== PROMPT: {prompt!r} ===\n{text}\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(chunks), encoding="utf-8")


def main(
    model_cfg: GPTConfig | None = None,
    train_cfg: TrainConfig | None = None,
) -> Path:
    model_cfg = model_cfg or GPTConfig()
    train_cfg = train_cfg or TrainConfig()
    device = torch.device(model_cfg.device)
    torch.manual_seed(train_cfg.seed)

    manifest = load_manifest(train_cfg.data_dir)
    dataset_name = str(manifest["dataset"]["name"])
    manifest_vocab_size = int(manifest["tokenizer"]["vocab_size"])
    if manifest_vocab_size != model_cfg.vocab_size:
        raise ValueError(
            f"Model vocab_size ({model_cfg.vocab_size}) != dataset manifest vocab_size "
            f"({manifest_vocab_size}). Re-run `python data.py --vocab-size {model_cfg.vocab_size}`."
        )

    resume_ckpt = None
    if train_cfg.resume_from is not None:
        resume_path = Path(train_cfg.resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        saved_model_cfg = GPTConfig(**resume_ckpt["model_cfg"])
        if saved_model_cfg != model_cfg:
            raise ValueError(
                f"Resume model_cfg mismatch:\n  saved: {saved_model_cfg}\n  given: {model_cfg}"
            )
        run_id = str(resume_ckpt["run_id"])
    else:
        run_id = train_cfg.run_id or make_run_id(train_cfg.variant)

    runs_dir = Path(train_cfg.runs_dir)
    run_dir = runs_dir / run_id
    ckpt_dir = run_dir / "checkpoints"
    samples_dir = run_dir / "samples"
    (runs_dir / "plots").mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / "best.pt"
    last_ckpt_path = ckpt_dir / "last.pt"
    metrics_path = run_dir / "metrics.jsonl"

    train_data = open_shard("train", train_cfg.data_dir)
    val_data = open_shard("val", train_cfg.data_dir)

    model = GPT(model_cfg).to(device)
    model.train()
    optimizer = configure_optimizer(model, train_cfg)

    counts = model.param_counts()
    total_params = counts["total"]

    start_step = 0
    best_val_loss = float("inf")
    final_train_loss = float("nan")
    elapsed_s = 0.0

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        start_step = int(resume_ckpt["step"]) + 1
        best_val_loss = float(resume_ckpt["best_val_loss"])
        final_train_loss = float(resume_ckpt["final_train_loss"])
        elapsed_s = float(resume_ckpt["elapsed_s"])
        if "cpu_rng_state" in resume_ckpt:
            torch.set_rng_state(resume_ckpt["cpu_rng_state"])
        if device.type == "mps" and resume_ckpt.get("mps_rng_state") is not None:
            torch.mps.set_rng_state(resume_ckpt["mps_rng_state"])
        print(
            f"Resumed run '{run_id}' from {train_cfg.resume_from} "
            f"(next step={start_step}/{train_cfg.max_steps}, "
            f"best_val_loss={best_val_loss:.4f}, elapsed_s={elapsed_s:.1f}s)",
            flush=True,
        )
    else:
        run_config = {
            "run_id": run_id,
            "variant": train_cfg.variant,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
            "params_total": total_params,
            "params_non_embedding": counts["non_embedding"],
            "dataset_manifest": manifest,
            "hardware": collect_hardware_info(model_cfg, train_cfg),
        }
        (run_dir / "config.json").write_text(
            json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
        )

    tokens_per_step = train_cfg.batch_size * model_cfg.sequence_length
    interval_steps = 0
    t0 = time.time()

    for step in range(start_step, train_cfg.max_steps):
        lr = get_lr(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch(train_data, train_cfg.batch_size, model_cfg.sequence_length, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()
        interval_steps += 1

        is_last_step = step == train_cfg.max_steps - 1
        is_log = step % train_cfg.log_interval == 0 or is_last_step
        is_eval = (step > 0 and step % train_cfg.eval_interval == 0) or is_last_step
        is_save = (
            train_cfg.save_interval > 0 and step > 0 and step % train_cfg.save_interval == 0
        ) or is_last_step

        if not (is_log or is_eval or is_save):
            continue

        if device.type == "mps":
            torch.mps.synchronize()
        interval_s = time.time() - t0
        elapsed_s += interval_s
        step_time_s = interval_s / interval_steps
        tokens_seen = (step + 1) * tokens_per_step
        tokens_per_sec = (interval_steps * tokens_per_step) / max(interval_s, 1e-9)
        interval_steps = 0

        train_loss = loss.item()
        final_train_loss = train_loss
        if is_log:
            print(
                f"step {step:5d} | loss {train_loss:.4f} | lr {lr:.2e} | "
                f"{step_time_s * 1000:.1f} ms/step | {tokens_per_sec:,.0f} tok/s",
                flush=True,
            )

        val_loss = None
        if is_eval:
            val_loss = estimate_val_loss(
                model,
                val_data,
                train_cfg.batch_size,
                model_cfg.sequence_length,
                device,
                train_cfg.eval_iters,
            )
            print(f"--- val loss @ step {step}: {val_loss:.4f} ---", flush=True)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint_atomic(
                    {
                        "model": model.state_dict(),
                        "model_cfg": asdict(model_cfg),
                        "train_cfg": asdict(train_cfg),
                        "run_id": run_id,
                        "variant": train_cfg.variant,
                        "dataset": dataset_name,
                        "vocab_size": model_cfg.vocab_size,
                        "step": step,
                        "val_loss": val_loss,
                        "tokens_seen": tokens_seen,
                    },
                    ckpt_path,
                )

        if is_save:
            save_checkpoint_atomic(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_cfg": asdict(model_cfg),
                    "train_cfg": asdict(train_cfg),
                    "run_id": run_id,
                    "variant": train_cfg.variant,
                    "dataset": dataset_name,
                    "vocab_size": model_cfg.vocab_size,
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "final_train_loss": final_train_loss,
                    "elapsed_s": elapsed_s,
                    "tokens_seen": tokens_seen,
                    "cpu_rng_state": torch.get_rng_state(),
                    "mps_rng_state": torch.mps.get_rng_state() if device.type == "mps" else None,
                },
                last_ckpt_path,
            )

        if is_log or is_eval:
            append_jsonl(
                metrics_path,
                {
                    "step": step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": lr,
                    "step_time_s": step_time_s,
                    "elapsed_s": elapsed_s,
                    "tokens_seen": tokens_seen,
                    "tokens_per_sec": tokens_per_sec,
                },
            )
        # Restart training timer after logging/eval/checkpoint I/O completes.
        t0 = time.time()

    total_tokens_seen = max(start_step, train_cfg.max_steps) * tokens_per_step
    overall_tok_s = total_tokens_seen / max(elapsed_s, 1e-9)
    ms_per_step = 1000.0 * elapsed_s / max(1, max(start_step, train_cfg.max_steps))

    upsert_index_row(
        runs_dir / "index.csv",
        {
            "run_id": run_id,
            "variant": train_cfg.variant,
            "params": total_params,
            "dataset": dataset_name,
            "vocab_size": model_cfg.vocab_size,
            "best_val_loss": f"{best_val_loss:.6f}",
            "final_train_loss": f"{final_train_loss:.6f}",
            "total_pretrain_seconds": f"{elapsed_s:.3f}",
            "tokens_seen": total_tokens_seen,
            "tokens_per_sec": f"{overall_tok_s:.2f}",
            "ms_per_step": f"{ms_per_step:.3f}",
            "device": model_cfg.device,
            "precision": train_cfg.precision,
            "checkpoint_path": str(ckpt_path),
        },
    )

    if ckpt_path.is_file():
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["model"])
    save_fixed_prompt_samples(model, model_cfg, train_cfg, device, samples_dir / "best.txt")
    plot_run(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
