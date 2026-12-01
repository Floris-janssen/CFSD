"""Phase 4 v4: 16x32 Spectral Flow Matching DiT with 8-Query Perceiver Resampler and EMA."""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(nn.Linear(self.freq_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class PerceiverResampler(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_size: int = 384, num_queries: int = 8, num_heads: int = 6, dropout: float = 0.10):
        super().__init__()
        self.num_queries, self.num_heads, self.head_dim = int(num_queries), int(num_heads), hidden_size // num_heads
        norm_cls = nn.RMSNorm if hasattr(nn, "RMSNorm") else nn.LayerNorm
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.queries = nn.Parameter(torch.randn(1, self.num_queries, hidden_size) * 0.02)
        self.norm_q, self.norm_kv = nn.LayerNorm(hidden_size, eps=1e-6), nn.LayerNorm(hidden_size, eps=1e-6)
        self.to_q, self.to_kv = nn.Linear(hidden_size, hidden_size), nn.Linear(hidden_size, hidden_size * 2)
        self.q_norm, self.k_norm = norm_cls(self.head_dim, eps=1e-6), norm_cls(self.head_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size, eps=1e-6), nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(approximate="tanh"), nn.Dropout(dropout), nn.Linear(hidden_size * 2, hidden_size),
        )

    def forward(self, t5_seq: torch.Tensor, t5_mask: torch.Tensor = None) -> torch.Tensor:
        B, S, _ = t5_seq.shape
        kv_in = self.norm_kv(self.in_proj(t5_seq.float()))
        q_in = self.norm_q(self.queries.expand(B, -1, -1))
        q = self.to_q(q_in).reshape(B, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.to_kv(kv_in).reshape(B, S, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_mask = None
        if t5_mask is not None:
            m = t5_mask.bool().clone()
            m[:, 0] = True
            attn_mask = m.view(B, 1, 1, S)
        out = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(kv[0]), kv[1], attn_mask=attn_mask)
        h = self.queries.expand(B, -1, -1) + self.out_proj(out.transpose(1, 2).reshape(B, self.num_queries, -1))
        return h + self.ffn(h)


class CondDiTBlock1D(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.10, use_cross_attn: bool = True, ca_gate_init: float = 0.05):
        super().__init__()
        self.num_heads, self.head_dim, self.use_cross_attn = int(num_heads), hidden_size // num_heads, bool(use_cross_attn)
        norm_cls = nn.RMSNorm if hasattr(nn, "RMSNorm") else nn.LayerNorm
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.q_norm, self.k_norm = norm_cls(self.head_dim, eps=1e-6), norm_cls(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        if self.use_cross_attn:
            self.norm_ca_q, self.norm_ca_kv = nn.LayerNorm(hidden_size, eps=1e-6), nn.LayerNorm(hidden_size, eps=1e-6)
            self.ca_q, self.ca_kv = nn.Linear(hidden_size, hidden_size, bias=True), nn.Linear(hidden_size, hidden_size * 2, bias=True)
            self.ca_q_norm, self.ca_k_norm = norm_cls(self.head_dim, eps=1e-6), norm_cls(self.head_dim, eps=1e-6)
            self.ca_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            self.ca_gate = nn.Parameter(torch.full((1, 1, hidden_size), float(ca_gate_init)))
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_dim), nn.GELU(approximate="tanh"),
            nn.Dropout(dropout), nn.Linear(mlp_dim, hidden_size), nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, ctx: torch.Tensor = None) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        B, T, D = h.shape
        qkv = self.qkv(h).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2])
        x = x + g1.unsqueeze(1) * self.proj(sa.transpose(1, 2).reshape(B, T, D))
        if self.use_cross_attn and ctx is not None:
            hq, hkv = self.norm_ca_q(x), self.norm_ca_kv(ctx)
            S = hkv.shape[1]
            q = self.ca_q(hq).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            kv = self.ca_kv(hkv).reshape(B, S, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            ca = F.scaled_dot_product_attention(self.ca_q_norm(q), self.ca_k_norm(kv[0]), kv[1])
            x = x + torch.tanh(self.ca_gate) * self.ca_proj(ca.transpose(1, 2).reshape(B, T, D))
        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        return x + g2.unsqueeze(1) * self.mlp(h2)


class TextCondLatentDiT1D_V4(nn.Module):
    def __init__(
        self,
        num_tokens: int = 16,
        token_dim: int = 32,
        clip_dim: int = 512,
        t5_dim: int = 768,
        hidden_size: int = 384,
        depth: int = 10,
        num_heads: int = 6,
        dropout: float = 0.10,
        use_clip: bool = True,
        use_t5: bool = True,
        perceiver_queries: int = 8,
        ca_gate_init: float = 0.05,
    ):
        super().__init__()
        self.cfg = dict(
            num_tokens=num_tokens, token_dim=token_dim, clip_dim=clip_dim, t5_dim=t5_dim,
            hidden_size=hidden_size, depth=depth, num_heads=num_heads, dropout=dropout,
            use_clip=use_clip, use_t5=use_t5, perceiver_queries=perceiver_queries, ca_gate_init=ca_gate_init,
        )
        self.num_tokens, self.token_dim = int(num_tokens), int(token_dim)
        self.use_clip, self.use_t5 = bool(use_clip), bool(use_t5)
        self.in_proj = nn.Linear(self.token_dim, hidden_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, hidden_size) * 0.02)
        self.t_embedder = SinusoidalTimeEmbedder(hidden_size)
        if self.use_clip:
            self.clip_proj = nn.Sequential(nn.LayerNorm(clip_dim), nn.Linear(clip_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
            self.null_clip = nn.Parameter(torch.randn(1, hidden_size) * 0.02)
        if self.use_t5:
            self.perceiver = PerceiverResampler(t5_dim, hidden_size, num_queries=perceiver_queries, num_heads=num_heads, dropout=dropout)
            self.null_t5 = nn.Parameter(torch.randn(1, perceiver_queries, hidden_size) * 0.02)
        self.blocks = nn.ModuleList([
            CondDiTBlock1D(hidden_size, num_heads, dropout=dropout, use_cross_attn=self.use_t5, ca_gate_init=ca_gate_init)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.out_proj = nn.Linear(hidden_size, self.token_dim)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t, clip_emb=None, t5_seq=None, t5_mask=None, drop_mask=None):
        B = x.shape[0]
        h = self.in_proj(x) + self.pos_embed
        c = self.t_embedder(t)
        if self.use_clip:
            c_txt = self.null_clip.expand(B, -1) if clip_emb is None else self.clip_proj(clip_emb.float())
            if clip_emb is not None and drop_mask is not None and drop_mask.any():
                c_txt = torch.where(drop_mask.view(B, 1), self.null_clip.expand(B, -1), c_txt)
            c = c + c_txt
        ctx = None
        if self.use_t5:
            ctx = self.null_t5.expand(B, -1, -1) if t5_seq is None else self.perceiver(t5_seq, t5_mask)
            if t5_seq is not None and drop_mask is not None and drop_mask.any():
                ctx = torch.where(drop_mask.view(B, 1, 1), self.null_t5.expand(B, -1, -1), ctx)
        for blk in self.blocks:
            h = blk(h, c, ctx=ctx)
        sh, sc = self.final_adaLN(c).chunk(2, dim=-1)
        return self.out_proj(self.final_norm(h) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1))


class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int = None):
        d = min(self.decay, (1.0 + step) / (10.0 + step)) if step is not None else self.decay
        for pe, ps in zip(self.ema.parameters(), model.parameters()):
            pe.data.mul_(d).add_(ps.data, alpha=1.0 - d)
        for be, bs in zip(self.ema.buffers(), model.buffers()):
            be.data.copy_(bs.data)
