"""Phase 3 v4: Semi-Whitened Fisher-SVD Skip KL-VAE with VA-VAE Semantic Alignment Head."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.06):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SVDSkipFisherKLVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_tokens: int = 32,
        latent_ch: int = 16,
        hidden_dim: int = 768,
        use_svd_skip: bool = True,
        logvar_min: float = -7.0,
        clip_dim: int = 512,
        W_enc_init: torch.Tensor = None,
        W_dec_init: torch.Tensor = None,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_tokens = int(latent_tokens)
        self.latent_ch = int(latent_ch)
        self.latent_dim = self.latent_tokens * self.latent_ch
        self.use_svd_skip = bool(use_svd_skip)
        self.logvar_min = float(logvar_min)

        self.enc_lin = nn.Linear(self.input_dim, self.latent_dim, bias=True)
        self.dec_lin = nn.Linear(self.latent_dim, self.input_dim, bias=True)
        with torch.no_grad():
            if W_enc_init is not None:
                self.enc_lin.weight.copy_(W_enc_init)
            if W_dec_init is not None:
                self.dec_lin.weight.copy_(W_dec_init)
            self.enc_lin.bias.zero_()
            self.dec_lin.bias.zero_()

        self.enc_res_trunk = nn.Sequential(
            nn.Dropout(0.06),
            nn.Linear(self.input_dim, hidden_dim),
            ResidualMLPBlock(hidden_dim, dropout=0.06),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.enc_dmu = nn.Linear(hidden_dim, self.latent_dim)
        self.enc_logvar = nn.Linear(hidden_dim, self.latent_dim)
        nn.init.zeros_(self.enc_dmu.weight)
        nn.init.zeros_(self.enc_dmu.bias)
        nn.init.zeros_(self.enc_logvar.weight)
        nn.init.constant_(self.enc_logvar.bias, -4.0)

        self.dec_res_trunk = nn.Sequential(
            nn.Linear(self.latent_dim, hidden_dim),
            ResidualMLPBlock(hidden_dim, dropout=0.05),
            ResidualMLPBlock(hidden_dim, dropout=0.05),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.dec_res_out = nn.Linear(hidden_dim, self.input_dim)
        nn.init.zeros_(self.dec_res_out.weight)
        nn.init.zeros_(self.dec_res_out.bias)

        # VA-VAE Semantic Alignment Head: maps coarse 128-D spectral tokens (first 8 VAE tokens) -> CLIP
        self.coarse_dim = min(128, self.latent_dim)
        self.sem_head = nn.Sequential(
            nn.LayerNorm(self.coarse_dim),
            nn.Linear(self.coarse_dim, 256),
            nn.SiLU(),
            nn.Linear(256, clip_dim),
        )

    def encode(self, flat_norm: torch.Tensor):
        B = flat_norm.shape[0]
        h = self.enc_res_trunk(flat_norm)
        mu = (self.enc_lin(flat_norm) if self.use_svd_skip else 0.0) + self.enc_dmu(h)
        lv = torch.clamp(self.enc_logvar(h), min=self.logvar_min, max=2.0)
        return mu.view(B, self.latent_tokens, self.latent_ch), lv.view(B, self.latent_tokens, self.latent_ch)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.reshape(z.shape[0], self.latent_dim)
        res = self.dec_res_out(self.dec_res_trunk(zf))
        return (self.dec_lin(zf) + res) if self.use_svd_skip else res

    def predict_clip(self, mu: torch.Tensor) -> torch.Tensor:
        coarse = mu.reshape(mu.shape[0], self.latent_dim)[:, : self.coarse_dim]
        return F.normalize(self.sem_head(coarse), dim=-1)

    def forward(self, flat_norm: torch.Tensor, deterministic: bool = False, input_noise_std: float = 0.0):
        x_in = (
            flat_norm + torch.randn_like(flat_norm) * input_noise_std
            if (self.training and input_noise_std > 0.0)
            else flat_norm
        )
        mu, lv = self.encode(x_in)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if (self.training and not deterministic) else mu
        rec = self.decode(z)
        kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
        return rec, z, {"kl": kl, "mu": mu, "logvar": lv}
