from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Model architecture configuration (v2: RMSNorm, RoPE, SwiGLU, QK-Norm, GQA)."""

    n_embd: int = 320
    n_head: int = 10
    n_kv_head: int = 2
    n_layer: int = 6
    sequence_length: int = 512
    ffn_hidden_dim: int = 1024
    dropout: float = 0.1
    vocab_size: int = 8192
    norm_eps: float = 1e-5
    rope_base: float = 10000.0
    device: str = "mps"

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError(
                f"head_dim ({self.n_embd // self.n_head}) must be even for RoPE"
            )
        if self.n_kv_head <= 0:
            raise ValueError(f"n_kv_head must be > 0, got {self.n_kv_head}")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.ffn_hidden_dim <= 0:
            raise ValueError(f"ffn_hidden_dim must be > 0, got {self.ffn_hidden_dim}")
        if self.norm_eps <= 0:
            raise ValueError(f"norm_eps must be > 0, got {self.norm_eps}")
        if self.rope_base <= 0:
            raise ValueError(f"rope_base must be > 0, got {self.rope_base}")


@dataclass
class TrainConfig:
    """Training, evaluation, and experiment-tracking hyperparameters.

    Token budget reference at batch_size=16, sequence_length=512 (8,192 tok/step):
    - max_steps=4000   -> ~32.8M tokens (fast A/B screening run)
    - max_steps=24400  -> ~200M tokens  (Chinchilla 20:1 for ~10M params)
    - max_steps=30500  -> ~250M tokens  (25 tok/param)
    - max_steps=61035  -> ~500M tokens  (50 tok/param for ~10M v2)
    """

    # Experiment metadata
    variant: str = "v2"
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

    # Logging, eval, checkpointing & fixed-prompt sampling
    eval_interval: int = 250
    eval_iters: int = 20
    log_interval: int = 50
    save_interval: int = 2000
    resume_from: str | None = None
    fixed_prompts: tuple[str, ...] = (
        "Once upon a time",
        "One sunny morning",
        "In a small village",
    )
    sample_max_new_tokens: int = 120
    sample_temperature: float = 0.8
    sample_top_k: int = 40
