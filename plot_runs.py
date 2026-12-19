import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(run_dir: Path) -> list[dict]:
    """Load append-only metrics.jsonl records for a run."""
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        return []
    rows = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def iter_run_dirs(runs_dir: Path) -> list[Path]:
    """Return sorted run subdirectories under runs_dir, excluding plots/."""
    if not runs_dir.is_dir():
        return []
    return [p for p in sorted(runs_dir.iterdir()) if p.is_dir() and p.name != "plots"]


def load_index(runs_dir: Path) -> list[dict]:
    """Load top-level runs/index.csv leaderboard rows."""
    index_path = runs_dir / "index.csv"
    if not index_path.is_file():
        return []
    with index_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_run(run_dir: Path) -> Path | None:
    """Plot per-run loss curve and throughput into runs/<run_id>/loss_curve.png."""
    rows = load_metrics(run_dir)
    if not rows:
        return None

    train_pts = [(r["step"], r["train_loss"]) for r in rows if r.get("train_loss") is not None]
    val_pts = [(r["step"], r["val_loss"]) for r in rows if r.get("val_loss") is not None]
    spd_pts = [(r["step"], r["tokens_per_sec"]) for r in rows if r.get("tokens_per_sec") is not None]

    fig, (ax_loss, ax_spd) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(run_dir.name)

    if train_pts:
        xs, ys = zip(*train_pts)
        ax_loss.plot(xs, ys, label="train loss", alpha=0.85)
    if val_pts:
        xs, ys = zip(*val_pts)
        ax_loss.plot(xs, ys, marker="o", markersize=4, label="val loss")
        best_step, best_val = min(val_pts, key=lambda p: p[1])
        ax_loss.axhline(best_val, linestyle="--", linewidth=0.8, alpha=0.5)
        ax_loss.set_title(f"Loss (best val {best_val:.4f} @ step {best_step})")
    else:
        ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    if spd_pts:
        xs, ys = zip(*spd_pts)
        ax_spd.plot(xs, ys, color="tab:green", label="tokens/sec")
        ax_spd.legend()
    ax_spd.set_title("Pre-training throughput")
    ax_spd.set_xlabel("Step")
    ax_spd.set_ylabel("Tokens / sec")
    ax_spd.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = run_dir / "loss_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_val_overlay(
    run_metrics: dict[str, list[dict]],
    x_key: str,
    x_label: str,
    title: str,
    out_path: Path,
) -> Path | None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for run_id, rows in run_metrics.items():
        val_pts = [
            (r[x_key], r["val_loss"])
            for r in rows
            if r.get("val_loss") is not None and r.get(x_key) is not None
        ]
        if val_pts:
            xs, ys = zip(*val_pts)
            ax.plot(xs, ys, marker="o", markersize=3.5, label=run_id)
            plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Validation loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_speed_comparison(index_rows: list[dict], out_path: Path) -> Path | None:
    valid = []
    for row in index_rows:
        try:
            valid.append(
                {
                    "label": row["run_id"],
                    "variant": row.get("variant", ""),
                    "tok_s": float(row["tokens_per_sec"]),
                    "ms_step": float(row["ms_per_step"]),
                    "val_loss": float(row["best_val_loss"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not valid:
        return None

    labels = [r["label"] for r in valid]
    tok_s = [r["tok_s"] for r in valid]
    val_losses = [r["val_loss"] for r in valid]
    ms_step = [r["ms_step"] for r in valid]

    fig, (ax_bar, ax_scatter) = plt.subplots(1, 2, figsize=(13, 5))

    x_pos = range(len(labels))
    bars = ax_bar.bar(x_pos, tok_s, color="tab:blue", alpha=0.85)
    ax_bar.set_xticks(list(x_pos))
    ax_bar.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax_bar.set_ylabel("Tokens / sec")
    ax_bar.set_title("Throughput by run (ms/step annotated)")
    ax_bar.grid(True, axis="y", alpha=0.3)
    for bar, ms in zip(bars, ms_step):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{ms:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax_scatter.scatter(tok_s, val_losses, s=60, color="tab:orange")
    for r in valid:
        ax_scatter.annotate(
            r["variant"] or r["label"],
            (r["tok_s"], r["val_loss"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    ax_scatter.set_xlabel("Tokens / sec (higher is faster)")
    ax_scatter.set_ylabel("Best validation loss (lower is better)")
    ax_scatter.set_title("Quality vs. Pre-training Speed")
    ax_scatter.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_comparisons(runs_dir: Path = Path("runs")) -> list[Path]:
    """Generate cross-run comparison plots under runs/plots/."""
    plots_dir = runs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    run_metrics: dict[str, list[dict]] = {}
    for child in iter_run_dirs(runs_dir):
        rows = load_metrics(child)
        if rows:
            run_metrics[child.name] = rows

    outputs: list[Path] = []
    for x_key, x_label, title, filename in (
        ("step", "Step", "Validation Loss vs. Step", "loss_vs_step.png"),
        ("tokens_seen", "Tokens seen", "Validation Loss vs. Tokens Seen", "loss_vs_tokens.png"),
        ("elapsed_s", "Elapsed pre-train seconds", "Validation Loss vs. Wall-Clock Time", "loss_vs_time.png"),
    ):
        path = _plot_val_overlay(run_metrics, x_key, x_label, title, plots_dir / filename)
        if path is not None:
            outputs.append(path)

    speed_path = _plot_speed_comparison(load_index(runs_dir), plots_dir / "speed_vs_loss.png")
    if speed_path is not None:
        outputs.append(speed_path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-run and cross-run experiment plots.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    if args.run_id is not None:
        out = plot_run(args.runs_dir / args.run_id)
        if out is None:
            print(f"No metrics found for run '{args.run_id}'.")
        else:
            print(f"Wrote {out}")
        return

    per_run = []
    for child in iter_run_dirs(args.runs_dir):
        out = plot_run(child)
        if out is not None:
            per_run.append(out)
    cross_run = plot_comparisons(args.runs_dir)

    if not per_run and not cross_run:
        print(f"No completed run metrics found under {args.runs_dir}/.")
        return
    for path in [*per_run, *cross_run]:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
