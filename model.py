import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply real-valued half-split RoPE to x of shape (B, n_head, T, head_dim)."""
    T = x.size(2)
    half = x.size(-1) // 2
    cos = cos[:, :, :T, :].to(x.dtype)
    sin = sin[:, :, :T, :].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    """Grouped-query causal self-attention with per-head QK-Norm and RoPE."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = self.n_head // self.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        kv_dim = self.n_kv_head * self.head_dim

        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.k_proj = nn.Linear(cfg.n_embd, kv_dim)
        self.v_proj = nn.Linear(cfg.n_embd, kv_dim)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)

        causal_mask = torch.tril(
            torch.ones(cfg.sequence_length, cfg.sequence_length, dtype=torch.bool)
        ).view(1, 1, cfg.sequence_length, cfg.sequence_length)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), rope_cos, rope_sin)
        k = apply_rope(self.k_norm(k), rope_cos, rope_sin)

        if self.n_rep > 1:
            k = (
                k[:, :, None, :, :]
                .expand(B, self.n_kv_head, self.n_rep, T, self.head_dim)
                .reshape(B, self.n_head, T, self.head_dim)
            )
            v = (
                v[:, :, None, :, :]
                .expand(B, self.n_kv_head, self.n_rep, T, self.head_dim)
                .reshape(B, self.n_head, T, self.head_dim)
            )

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network with fused gate/up projection."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(cfg.n_embd, 2 * cfg.ffn_hidden_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden_dim, cfg.n_embd, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


class Block(nn.Module):
    """Pre-norm Transformer decoder block (RMSNorm -> GQA Attention -> residual, RMSNorm -> SwiGLU -> residual)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.RMSNorm(cfg.n_embd, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.RMSNorm(cfg.n_embd, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), rope_cos, rope_sin)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """Decoder-only Transformer LM (RMSNorm, RoPE, SwiGLU, QK-Norm, GQA, tied lm_head)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        head_dim = cfg.n_embd // cfg.n_head
        inv_freq = 1.0 / (
            cfg.rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        freqs = torch.outer(torch.arange(cfg.sequence_length, dtype=torch.float32), inv_freq)
        self.register_buffer(
            "rope_cos",
            freqs.cos().view(1, 1, cfg.sequence_length, head_dim // 2),
            persistent=False,
        )
        self.register_buffer(
            "rope_sin",
            freqs.sin().view(1, 1, cfg.sequence_length, head_dim // 2),
            persistent=False,
        )

        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.RMSNorm(cfg.n_embd, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying between token embedding and output projection
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith(("out_proj.weight", "w_down.weight")):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        if T > self.cfg.sequence_length:
            raise ValueError(
                f"Sequence length T={T} exceeds maximum sequence_length={self.cfg.sequence_length}"
            )

        x = self.drop(self.wte(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def param_counts(self) -> dict[str, int]:
        """Return tied total, embedding, non-embedding, and untied equivalent parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        emb = self.wte.weight.numel()
        return {
            "total": total,
            "embedding": emb,
            "non_embedding": total - emb,
            "untied_equivalent": total + self.cfg.vocab_size * self.cfg.n_embd,
        }


if __name__ == "__main__":
    counts = GPT(GPTConfig()).param_counts()
    print(
        f"Total parameters (tied lm_head): {counts['total']:,}\n"
        f"  Embeddings (wte):              {counts['embedding']:,}\n"
        f"  Non-embedding (blocks + ln_f): {counts['non_embedding']:,}\n"
        f"  Untied equivalent:             {counts['untied_equivalent']:,}"
    )
