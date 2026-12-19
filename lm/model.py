"""Decoder-only GPT: RoPE, RMSNorm (pre-norm), SwiGLU, no biases, tied embeddings, SDPA attention."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    d_model: int = 384
    n_layers: int = 10
    n_heads: int = 6
    ctx_len: int = 1024
    dropout: float = 0.0
    rope_base: float = 10000.0
    ffn_mult: float = 8 / 3

    @property
    def d_ff(self) -> int:
        return int(math.ceil(self.ffn_mult * self.d_model / 64) * 64)

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(seq_len: int, head_dim: int, base: float, device=None):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)  # (T, hd/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd); rotate pairs (even, odd) as two halves
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads, self.hd = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv_cache is not None:
            if kv_cache.get("k") is not None:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"], kv_cache["v"] = k, v
        # causal only needed when queries span multiple positions; with a cache and T==1 attend to all
        is_causal = T > 1
        if kv_cache is not None and T > 1 and k.shape[2] != T:
            raise ValueError("multi-token decode with a non-empty cache is not supported")
        y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.proj(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.attn = RMSNorm(cfg.d_model), Attention(cfg)
        self.ln2, self.mlp = RMSNorm(cfg.d_model), MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, kv_cache=None):
        x = x + self.drop(self.attn(self.ln1(x), cos, sin, kv_cache))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied
        cos, sin = rope_cache(cfg.ctx_len, cfg.d_model // cfg.n_heads, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):  # residual projections
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.tok_emb.weight.numel() if non_embedding else n

    def forward(self, idx, targets=None, kv_caches=None, start_pos: int = 0):
        B, T = idx.shape
        assert start_pos + T <= self.cfg.ctx_len, f"sequence length {start_pos + T} > ctx_len"
        cos = self.rope_cos[start_pos:start_pos + T]
        sin = self.rope_sin[start_pos:start_pos + T]
        x = self.tok_emb(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, None if kv_caches is None else kv_caches[i])
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, -1:] if kv_caches is not None else x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1),
                               ignore_index=-100)
        return logits, loss

    def flops_per_token(self) -> float:
        """Approx training FLOPs/token: 6N + attention term (PaLM appendix B)."""
        c = self.cfg
        return 6 * self.num_params(non_embedding=True) + 6 * c.vocab_size * c.d_model \
            + 12 * c.n_layers * c.d_model * c.ctx_len

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.0,
                 top_p: float = 1.0, stop_ids: set[int] | None = None, stop_fn=None,
                 generator: torch.Generator | None = None, repetition_penalty: float = 1.0) -> torch.Tensor:
        """Batch-1 or batched generation with a KV cache. temperature 0 => greedy.

        stop_fn(new_token_ids: list[int]) -> bool is checked per sequence (batch size 1 only).
        repetition_penalty > 1 (CTRL-style: positive logits / p, negative * p) applies to tokens this call
        has already generated, not to the prompt: code must be free to reuse the prompt's names.
        """
        self.eval()
        B = idx.shape[0]
        max_new_tokens = min(max_new_tokens, self.cfg.ctx_len - idx.shape[1])
        if max_new_tokens <= 0:
            return idx[:, :0]
        caches = [dict() for _ in self.blocks]
        logits = self(idx, kv_caches=caches, start_pos=0)
        pos = idx.shape[1]
        out = []
        done = torch.zeros(B, dtype=torch.bool, device=idx.device)
        seen = torch.zeros(B, logits.shape[-1], dtype=torch.bool, device=idx.device) if repetition_penalty != 1.0 else None
        for _ in range(max_new_tokens):
            lg = logits[:, -1].float()
            if seen is not None:
                lg = torch.where(seen, torch.where(lg > 0, lg / repetition_penalty, lg * repetition_penalty), lg)
            if temperature <= 0:
                nxt = lg.argmax(-1)
            else:
                probs = F.softmax(lg / temperature, -1)
                if top_p < 1.0:
                    sp, si = probs.sort(-1, descending=True)
                    keep = sp.cumsum(-1) - sp < top_p
                    sp = sp * keep
                    probs = torch.zeros_like(probs).scatter_(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            out.append(nxt)
            if seen is not None:
                seen[torch.arange(B, device=nxt.device), nxt] = True
            if stop_ids:
                done |= torch.isin(nxt, torch.tensor(sorted(stop_ids), device=nxt.device))
            if stop_fn is not None and B == 1 and stop_fn(torch.stack(out, 1)[0].tolist()):
                break
            if done.all() or pos >= self.cfg.ctx_len:
                break
            logits = self(nxt[:, None], kv_caches=caches, start_pos=pos)
            pos += 1
        return torch.stack(out, 1)
