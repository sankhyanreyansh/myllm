from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Model architecture configuration (Option 1: Balanced 8k, ~10.18M tied)."""

    n_embd: int = 320
    n_head: int = 5
    n_layer: int = 6
    sequence_length: int = 512
    dropout: float = 0.1
    vocab_size: int = 8192
    device: str = "mps"

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )


@dataclass
class TrainConfig:
    """Training, evaluation, and experiment-tracking hyperparameters.

    Token budget reference at batch_size=16, sequence_length=512 (8,192 tok/step):
    - max_steps=4000   -> ~32.8M tokens (fast A/B screening run)
    - max_steps=24400  -> ~200M tokens  (Chinchilla 20:1 for ~10M params)
    - max_steps=30500  -> ~250M tokens  (full local train shard pass)
    """

    # Experiment metadata
    variant: str = "gpt2_baseline"
    run_id: str | None = None
    runs_dir: str = "runs"
    data_dir: str = "data"
    precision: str = "float32"
    seed: int = 42

    # Optimization & schedule (fast repeatable A/B screening defaults)
    batch_size: int = 16
    max_steps: int = 4000
    warmup_steps: int = 150
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    decay_lr: bool = True
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # Logging, eval & fixed-prompt sampling
    eval_interval: int = 250
    eval_iters: int = 20
    log_interval: int = 50
    fixed_prompts: tuple[str, ...] = (
        "Once upon a time",
        "One sunny morning",
        "In a small village",
    )
    sample_max_new_tokens: int = 120
    sample_temperature: float = 0.8
    sample_top_k: int = 40
