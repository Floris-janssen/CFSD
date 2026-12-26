"""Unconditional 1D Spectral Flow Matching DiT and ODE integrators (explicit amp_dtype)."""
import math
import torch
import torch.nn as nn


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        args = t[:, None] * freqs[None, :] * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class DiT1DBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sh1, g1, s2, sh2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1[:, None, :]) + sh1[:, None, :]
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1[:, None, :] * a
        h = self.norm2(x) * (1.0 + s2[:, None, :]) + sh2[:, None, :]
        x = x + g2[:, None, :] * self.mlp(h)
        return x


class UncondSpectralDiT1D(nn.Module):
    """Unconditional 1D Flow Matching DiT over n_tokens x tok_dim energy-ordered tokens (no QK-norm)."""
    def __init__(self, n_tokens: int = 16, tok_dim: int = 32, dim: int = 384, depth: int = 12, heads: int = 6):
        super().__init__()
        self.n_tokens = n_tokens
        self.tok_dim = tok_dim
        self.in_proj = nn.Linear(tok_dim, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.t_emb = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList([DiT1DBlock(dim, heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out_proj = nn.Linear(dim, tok_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        x = self.in_proj(z.view(B, self.n_tokens, self.tok_dim)) + self.pos_emb
        c = self.t_emb(t)
        for blk in self.blocks:
            x = blk(x, c)
        s, sh = self.final_ada(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + s[:, None, :]) + sh[:, None, :]
        return self.out_proj(x).reshape(B, self.n_tokens * self.tok_dim)


@torch.no_grad()
def sample_heun_ode(model: nn.Module, z0: torch.Tensor, steps: int = 30, amp_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Heun 2nd-order ODE sampler from t=0 (noise) to t=1 (data). steps=30 -> NFE=59."""
    z = z0.clone()
    B = z.shape[0]
    ts = torch.linspace(0.0, 1.0, steps + 1, device=z.device)
    use_amp = (z.is_cuda and amp_dtype in (torch.float16, torch.bfloat16))
    for i in range(steps):
        t0 = ts[i].expand(B)
        t1 = ts[i + 1].expand(B)
        dt = ts[i + 1] - ts[i]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            v0 = model(z, t0).float()
        z_pred = z + dt * v0
        if i < steps - 1:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                v1 = model(z_pred, t1).float()
            z = z + 0.5 * dt * (v0 + v1)
        else:
            z = z_pred
    return z


@torch.no_grad()
def sample_euler_ode(model: nn.Module, z0: torch.Tensor, steps: int = 4, amp_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Euler 1st-order ODE sampler from t=0 (noise) to t=1 (data)."""
    z = z0.clone()
    B = z.shape[0]
    ts = torch.linspace(0.0, 1.0, steps + 1, device=z.device)
    use_amp = (z.is_cuda and amp_dtype in (torch.float16, torch.bfloat16))
    for i in range(steps):
        t0 = ts[i].expand(B)
        dt = ts[i + 1] - ts[i]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            v0 = model(z, t0).float()
        z = z + dt * v0
    return z
