"""
Phase 1 v4: Spatially-Localized Gabor/Anchor Canonical INR (Gauge-Free + Part-Localized).
Supports three ablatable core modes:
  - "weight_atoms": Frobenius-Isometric Orthonormal Weight-Atom Frame (1,024-D coords -> 5,929 dense weights)
  - "dense":      Full dense r_global x r_global + M * (r_local x r_local) cores
  - "svd_diag":   Diagonal singular-value modulation in orthonormal (U_l, V_l) frames
Also includes FastFrozenCanonicalINR_V3 for Gate 0 audits of saved v3 checkpoints.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from cfsd.io_utils import safe_load


def _default_octant_anchors(num_anchors: int = 8, spread: float = 0.36) -> torch.Tensor:
    """Category-agnostic 3D octant initialization (automatically spans lower/upper/left/right parts)."""
    if num_anchors == 8:
        coords = [
            (sx * spread, sy * spread, sz * spread)
            for sy in (-1.0, 1.0)
            for sx in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
        return torch.tensor(coords, dtype=torch.float32)
    g = torch.Generator().manual_seed(42)
    return (torch.rand(num_anchors, 3, generator=g) * 2.0 - 1.0) * spread


class LocalizedCanonicalINR_V4(nn.Module):
    """
    Spatially-Localized Canonical Frame INR:
      - Shared mutually-orthogonal reduced-QR basis (U_l, V_l) of rank r_global + M * r_local <= D
      - Global coarse core R_global (low-frequency global silhouette)
      - M learned 3D Gaussian anchor envelopes g_m(x) gating local cores R_local (parts/wheels/slats)
      - In "weight_atoms" mode, per-shape coordinates (a_global, a_local) linearly combine QR-orthonormal
        weight-matrix atoms Q_glob, Q_loc[m] to generate the full dense (R_in, R_global, R_local, dw_out).
      - Strictly linear in per-shape parameters -> exact convex midpoints, zero gauge freedom.
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_hidden: int = 3,
        r_in: int = 32,
        r_global: int = 24,
        num_anchors: int = 8,
        r_local: int = 12,
        omega_global=(2.0, 6.0),
        omega_local=(6.0, 12.0),
        r_prior: float = 0.45,
        init_anchors_mu: torch.Tensor = None,
        core_mode: str = "weight_atoms",
        k_global: int = 256,
        k_local: int = 96,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_hidden = int(num_hidden)
        self.r_in = int(r_in)
        self.r_global = int(r_global)
        self.num_anchors = int(num_anchors)
        self.r_local = int(r_local)
        self.r_tot = self.r_global + self.num_anchors * self.r_local
        assert self.r_tot <= self.hidden_dim, f"r_global + M*r_local ({self.r_tot}) must be <= hidden_dim ({self.hidden_dim})"
        self.r_prior = float(r_prior)
        self.omega_global = [float(x) for x in omega_global]
        self.omega_local = [float(x) for x in omega_local]
        assert core_mode in ("weight_atoms", "svd_diag", "dense"), f"Unsupported core_mode: {core_mode}"
        self.core_mode = str(core_mode)

        # Raw dense block shapes (used directly in "dense", or as projection target in "atom_basis")
        self.raw_glob_shapes = [
            (self.r_in, 3),                                  # R_in
            (self.r_in,),                                    # c_in
            (self.num_hidden, self.r_global, self.r_global), # R_global
            (self.num_hidden, self.r_global),                # c_global
            (1, self.hidden_dim),                            # dw_out
            (1,),                                            # db_out
        ]
        self.raw_glob_sizes = [int(math.prod(s)) for s in self.raw_glob_shapes]
        self.d_glob_raw = int(sum(self.raw_glob_sizes))

        self.raw_loc_shapes = [
            (self.num_hidden, self.r_local, self.r_local),   # R_local per anchor
            (self.num_hidden, self.r_local),                 # c_local per anchor
        ]
        self.raw_loc_sizes = [int(math.prod(s)) for s in self.raw_loc_shapes]
        self.d_loc_raw = int(sum(self.raw_loc_sizes))

        if self.core_mode == "weight_atoms":
            self.k_global = min(int(k_global), self.d_glob_raw)
            self.k_local = min(int(k_local), self.d_loc_raw)
            self.part_names = ["a_global", "a_local"]
            self.part_shapes = [
                (self.k_global,),
                (self.num_anchors, self.k_local),
            ]
            self.q_glob_raw = nn.Parameter(torch.randn(self.d_glob_raw, self.k_global) / math.sqrt(self.d_glob_raw))
            self.q_loc_raw = nn.Parameter(torch.randn(self.num_anchors, self.d_loc_raw, self.k_local) / math.sqrt(self.d_loc_raw))
        elif self.core_mode == "svd_diag":
            self.k_global = 0
            self.k_local = 0
            self.part_names = ["R_in", "c_in", "s_global", "c_global", "s_local", "c_local", "dw_out", "db_out"]
            self.part_shapes = [
                (self.r_in, 3),
                (self.r_in,),
                (self.num_hidden, self.r_global),
                (self.num_hidden, self.r_global),
                (self.num_hidden, self.num_anchors, self.r_local),
                (self.num_hidden, self.num_anchors, self.r_local),
                (1, self.hidden_dim),
                (1,),
            ]
        else:
            self.k_global = 0
            self.k_local = 0
            self.part_names = ["R_in", "c_in", "R_global", "c_global", "R_local", "c_local", "dw_out", "db_out"]
            self.part_shapes = [
                (self.r_in, 3),
                (self.r_in,),
                (self.num_hidden, self.r_global, self.r_global),
                (self.num_hidden, self.r_global),
                (self.num_hidden, self.num_anchors, self.r_local, self.r_local),
                (self.num_hidden, self.num_anchors, self.r_local),
                (1, self.hidden_dim),
                (1,),
            ]
        self.part_sizes = [int(math.prod(s)) for s in self.part_shapes]
        self.code_dim = int(sum(self.part_sizes))

        # Dual-band smooth sinusoidal input layer
        self.w_in = nn.Parameter(torch.empty(self.hidden_dim, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        self.b_in = nn.Parameter(torch.empty(self.hidden_dim).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        half = self.hidden_dim // 2
        om_g = torch.linspace(self.omega_global[0], self.omega_global[1], half)
        om_l = torch.linspace(self.omega_local[0], self.omega_local[1], self.hidden_dim - half)
        self.register_buffer("omega_vec", torch.cat([om_g, om_l], dim=0))
        self.u_in_raw = nn.Parameter(torch.randn(self.hidden_dim, self.r_in) / math.sqrt(self.hidden_dim))

        # Learned 3D spatial anchor envelopes (shared across dataset; frozen after Phase 1)
        mu0 = init_anchors_mu.float().clone() if init_anchors_mu is not None else _default_octant_anchors(self.num_anchors)
        self.anchors_mu = nn.Parameter(mu0)
        self.anchors_log_sigma = nn.Parameter(torch.full((self.num_anchors, 3), math.log(0.32)))

        # Low-Lipschitz tapering hidden bases + mutually orthogonal (U_l, V_l) raw frames
        self.w_bases, self.b_bases, self.u_raws, self.v_raws = (
            nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        )
        for l in range(self.num_hidden):
            std_l = 0.035 * (0.82 ** l)
            self.w_bases.append(nn.Parameter(torch.randn(self.hidden_dim, self.hidden_dim) * std_l))
            self.b_bases.append(nn.Parameter(torch.zeros(self.hidden_dim)))
            self.u_raws.append(nn.Parameter(torch.randn(self.hidden_dim, self.r_tot) / math.sqrt(self.hidden_dim)))
            self.v_raws.append(nn.Parameter(torch.randn(self.hidden_dim, self.r_tot) / math.sqrt(self.hidden_dim)))

        self.w_out_base = nn.Parameter(torch.randn(1, self.hidden_dim) * 0.01)
        self.b_out_base = nn.Parameter(torch.zeros(1))

    def unpack_codes(self, flat_codes: torch.Tensor):
        B, parts, ptr = flat_codes.shape[0], [], 0
        for sz, shp in zip(self.part_sizes, self.part_shapes):
            parts.append(flat_codes[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        return parts

    def get_ortho_bases(self):
        U_in, _ = torch.linalg.qr(self.u_in_raw, mode="reduced")
        Us, Vs = [], []
        for l in range(self.num_hidden):
            U, _ = torch.linalg.qr(self.u_raws[l], mode="reduced")
            V, _ = torch.linalg.qr(self.v_raws[l], mode="reduced")
            Us.append(U)
            Vs.append(V)
        return U_in, Us, Vs

    def get_atom_bases(self):
        if self.core_mode != "weight_atoms":
            return None, None
        Q_glob, _ = torch.linalg.qr(self.q_glob_raw, mode="reduced")
        Q_loc, _ = torch.linalg.qr(self.q_loc_raw, mode="reduced")  # (M, d_loc_raw, k_local)
        return Q_glob, Q_loc

    def _expand_atom_codes(self, flat_codes: torch.Tensor, Q_glob: torch.Tensor, Q_loc: torch.Tensor):
        B = flat_codes.shape[0]
        a_glob, a_loc = self.unpack_codes(flat_codes)
        raw_g = torch.matmul(a_glob, Q_glob.T)  # (B, d_glob_raw)
        g_parts, ptr = [], 0
        for sz, shp in zip(self.raw_glob_sizes, self.raw_glob_shapes):
            g_parts.append(raw_g[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        R_in, c_in, R_g, c_g, dw_out, db_out = g_parts

        raw_l = torch.einsum("bmk,mdk->bmd", a_loc, Q_loc)  # (B, M, d_loc_raw)
        sz_rl = self.raw_loc_sizes[0]
        R_loc = raw_l[:, :, :sz_rl].view(B, self.num_anchors, self.num_hidden, self.r_local, self.r_local).permute(0, 2, 1, 3, 4)
        c_loc = raw_l[:, :, sz_rl:].view(B, self.num_anchors, self.num_hidden, self.r_local).permute(0, 2, 1, 3)
        return R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out

    def compute_anchor_weights(self, pts: torch.Tensor) -> torch.Tensor:
        """Bounded unnormalized Gaussian spatial routing weights g(x) in (0, 1] (decays to 0 off-surface)."""
        mu = self.anchors_mu.clamp(-0.90, 0.90).view(1, 1, self.num_anchors, 3)
        sigma = self.anchors_log_sigma.exp().clamp(0.16, 0.36).view(1, 1, self.num_anchors, 3)
        diff = (pts.float().unsqueeze(2) - mu) / sigma
        return torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def forward(self, pts: torch.Tensor, flat_codes: torch.Tensor, cached_bases=None, cached_atoms=None) -> torch.Tensor:
        U_in, Us, Vs = self.get_ortho_bases() if cached_bases is None else cached_bases
        if self.core_mode == "weight_atoms":
            Q_glob, Q_loc = self.get_atom_bases() if cached_atoms is None else cached_atoms
            R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out = self._expand_atom_codes(flat_codes, Q_glob, Q_loc)
        else:
            R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out = self.unpack_codes(flat_codes)
        B, N, _ = pts.shape
        M = self.num_anchors

        g = self.compute_anchor_weights(pts).to(pts.dtype)  # (B, N, M)
        y_in = F.linear(pts, self.w_in, self.b_in) + torch.matmul(
            0.20 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), U_in.T
        )
        h = torch.sin(self.omega_vec * y_in)

        for l in range(self.num_hidden):
            base = F.linear(h, self.w_bases[l], self.b_bases[l])
            hv = torch.matmul(h, Vs[l])  # (B, N, r_tot)
            hv_g = hv[:, :, : self.r_global]
            hv_loc = hv[:, :, self.r_global :].view(B, N, M, self.r_local)

            if self.core_mode == "svd_diag":
                hr_g = hv_g * R_g[:, l].unsqueeze(1) + c_g[:, l].unsqueeze(1)
                hr_loc = hv_loc * R_loc[:, l].unsqueeze(1) + c_loc[:, l].unsqueeze(1)
            else:
                hr_g = torch.bmm(hv_g, R_g[:, l].transpose(1, 2)) + c_g[:, l].unsqueeze(1)
                hr_loc = torch.einsum("bnmi,bmji->bnmj", hv_loc, R_loc[:, l]) + c_loc[:, l].unsqueeze(1)
            hr_loc = (hr_loc * g.unsqueeze(-1)).reshape(B, N, M * self.r_local)

            hr_all = torch.cat([hr_g, hr_loc], dim=-1)
            h = 0.70710678 * (h + F.silu(base + torch.matmul(hr_all, Us[l].T)))

        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + 0.10 * dw_out).transpose(1, 2)) + (
            self.b_out_base.view(1, 1, 1) + 0.10 * db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()

    @torch.no_grad()
    def export_frozen_checkpoint(self, extra=None) -> dict:
        U_in, Us, Vs = self.get_ortho_bases()
        sd = {
            "w_in": self.w_in.detach().cpu(),
            "b_in": self.b_in.detach().cpu(),
            "omega_vec": self.omega_vec.detach().cpu(),
            "U_in_T": U_in.T.contiguous().detach().cpu(),
            "anchors_mu": self.anchors_mu.detach().clamp(-0.90, 0.90).cpu(),
            "anchors_sigma": self.anchors_log_sigma.detach().exp().clamp(0.16, 0.36).cpu(),
            "w_out_base": self.w_out_base.detach().cpu(),
            "b_out_base": self.b_out_base.detach().cpu(),
        }
        if self.core_mode == "weight_atoms":
            Q_glob, Q_loc = self.get_atom_bases()
            sd["Q_glob"] = Q_glob.contiguous().detach().cpu()
            sd["Q_loc"] = Q_loc.contiguous().detach().cpu()
        for l in range(self.num_hidden):
            sd[f"w_base_{l}"] = self.w_bases[l].detach().cpu()
            sd[f"b_base_{l}"] = self.b_bases[l].detach().cpu()
            sd[f"U_T_{l}"] = Us[l].T.contiguous().detach().cpu()
            sd[f"V_{l}"] = Vs[l].contiguous().detach().cpu()
        out = {
            "model_state_dict": sd,
            "trainable_state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "model_config": {
                "arch": "LocalizedCanonicalINR_V4",
                "hidden_dim": self.hidden_dim,
                "num_hidden": self.num_hidden,
                "r_in": self.r_in,
                "r_global": self.r_global,
                "num_anchors": self.num_anchors,
                "r_local": self.r_local,
                "omega_global": self.omega_global,
                "omega_local": self.omega_local,
                "r_prior": self.r_prior,
                "core_mode": self.core_mode,
                "k_global": self.k_global,
                "k_local": self.k_local,
                "code_dim": self.code_dim,
            },
        }
        if extra:
            out.update(extra)
        return out


class FastLocalizedINR_V4(nn.Module):
    """Frozen buffer-only evaluator for Phase 2 fitting, Stage 3 distillation, and Phase 4 decoding."""
    def __init__(self, state_d: dict, cfg: dict):
        super().__init__()
        self.D = int(cfg["hidden_dim"])
        self.num_hidden = int(cfg["num_hidden"])
        self.r_in = int(cfg["r_in"])
        self.r_global = int(cfg["r_global"])
        self.num_anchors = int(cfg["num_anchors"])
        self.r_local = int(cfg["r_local"])
        self.r_prior = float(cfg.get("r_prior", 0.45))
        self.core_mode = str(cfg.get("core_mode", "dense"))

        self.raw_glob_shapes = [
            (self.r_in, 3),
            (self.r_in,),
            (self.num_hidden, self.r_global, self.r_global),
            (self.num_hidden, self.r_global),
            (1, self.D),
            (1,),
        ]
        self.raw_glob_sizes = [int(math.prod(s)) for s in self.raw_glob_shapes]
        self.raw_loc_shapes = [
            (self.num_hidden, self.r_local, self.r_local),
            (self.num_hidden, self.r_local),
        ]
        self.raw_loc_sizes = [int(math.prod(s)) for s in self.raw_loc_shapes]

        if self.core_mode == "weight_atoms":
            self.k_global = int(cfg["k_global"])
            self.k_local = int(cfg["k_local"])
            self.part_names = ["a_global", "a_local"]
            self.part_shapes = [
                (self.k_global,),
                (self.num_anchors, self.k_local),
            ]
        elif self.core_mode == "svd_diag":
            self.k_global = 0
            self.k_local = 0
            self.part_names = ["R_in", "c_in", "s_global", "c_global", "s_local", "c_local", "dw_out", "db_out"]
            self.part_shapes = [
                (self.r_in, 3),
                (self.r_in,),
                (self.num_hidden, self.r_global),
                (self.num_hidden, self.r_global),
                (self.num_hidden, self.num_anchors, self.r_local),
                (self.num_hidden, self.num_anchors, self.r_local),
                (1, self.D),
                (1,),
            ]
        else:
            self.k_global = 0
            self.k_local = 0
            self.part_names = ["R_in", "c_in", "R_global", "c_global", "R_local", "c_local", "dw_out", "db_out"]
            self.part_shapes = [
                (self.r_in, 3),
                (self.r_in,),
                (self.num_hidden, self.r_global, self.r_global),
                (self.num_hidden, self.r_global),
                (self.num_hidden, self.num_anchors, self.r_local, self.r_local),
                (self.num_hidden, self.num_anchors, self.r_local),
                (1, self.D),
                (1,),
            ]
        self.part_sizes = [int(math.prod(s)) for s in self.part_shapes]
        self.code_dim = int(sum(self.part_sizes))
        for k, v in state_d.items():
            self.register_buffer(k, v.float().contiguous())

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device="cuda"):
        ck = safe_load(ckpt_path, map_location="cpu")
        return cls(ck["model_state_dict"], ck["model_config"]).to(device).eval()

    def unpack_codes(self, flat_codes: torch.Tensor):
        B, parts, ptr = flat_codes.shape[0], [], 0
        for sz, shp in zip(self.part_sizes, self.part_shapes):
            parts.append(flat_codes[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        return parts

    def pack_codes(self, parts) -> torch.Tensor:
        B = parts[0].shape[0]
        return torch.cat([p.reshape(B, -1) for p in parts], dim=1)

    def _expand_atom_codes(self, flat_codes: torch.Tensor):
        B = flat_codes.shape[0]
        a_glob, a_loc = self.unpack_codes(flat_codes)
        raw_g = torch.matmul(a_glob, self.Q_glob.T)
        g_parts, ptr = [], 0
        for sz, shp in zip(self.raw_glob_sizes, self.raw_glob_shapes):
            g_parts.append(raw_g[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        R_in, c_in, R_g, c_g, dw_out, db_out = g_parts

        raw_l = torch.einsum("bmk,mdk->bmd", a_loc, self.Q_loc)
        sz_rl = self.raw_loc_sizes[0]
        R_loc = raw_l[:, :, :sz_rl].view(B, self.num_anchors, self.num_hidden, self.r_local, self.r_local).permute(0, 2, 1, 3, 4)
        c_loc = raw_l[:, :, sz_rl:].view(B, self.num_anchors, self.num_hidden, self.r_local).permute(0, 2, 1, 3)
        return R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out

    def forward(self, pts: torch.Tensor, flat_codes: torch.Tensor) -> torch.Tensor:
        if self.core_mode == "weight_atoms":
            R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out = self._expand_atom_codes(flat_codes)
        else:
            R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out = self.unpack_codes(flat_codes)
        B, N, _ = pts.shape
        M = self.num_anchors

        diff = (pts.float().unsqueeze(2) - self.anchors_mu.view(1, 1, M, 3)) / self.anchors_sigma.view(1, 1, M, 3)
        g = torch.exp(-0.5 * (diff ** 2).sum(dim=-1)).to(pts.dtype)

        y_in = F.linear(pts, self.w_in, self.b_in) + torch.matmul(
            0.20 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), self.U_in_T
        )
        h = torch.sin(self.omega_vec * y_in)

        for l in range(self.num_hidden):
            base = F.linear(h, getattr(self, f"w_base_{l}"), getattr(self, f"b_base_{l}"))
            hv = torch.matmul(h, getattr(self, f"V_{l}"))
            hv_g = hv[:, :, : self.r_global]
            hv_loc = hv[:, :, self.r_global :].view(B, N, M, self.r_local)

            if self.core_mode == "svd_diag":
                hr_g = hv_g * R_g[:, l].unsqueeze(1) + c_g[:, l].unsqueeze(1)
                hr_loc = hv_loc * R_loc[:, l].unsqueeze(1) + c_loc[:, l].unsqueeze(1)
            else:
                hr_g = torch.bmm(hv_g, R_g[:, l].transpose(1, 2)) + c_g[:, l].unsqueeze(1)
                hr_loc = torch.einsum("bnmi,bmji->bnmj", hv_loc, R_loc[:, l]) + c_loc[:, l].unsqueeze(1)
            hr_loc = (hr_loc * g.unsqueeze(-1)).reshape(B, N, M * self.r_local)

            h = 0.70710678 * (h + F.silu(base + torch.matmul(torch.cat([hr_g, hr_loc], dim=-1), getattr(self, f"U_T_{l}"))))

        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + 0.10 * dw_out).transpose(1, 2)) + (
            self.b_out_base.view(1, 1, 1) + 0.10 * db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()


class FastFrozenCanonicalINR_V3(nn.Module):
    """Legacy v3 global INR loader (used strictly by Gate 0 to render/audit saved v3 checkpoints)."""
    def __init__(self, state_d: dict, cfg: dict):
        super().__init__()
        self.r_prior = float(cfg.get("r_prior", 0.45))
        self.D = int(state_d["w_in"].shape[0])
        self.r_in = int(state_d["U_in_T"].shape[0])
        self.num_hidden = sum(1 for k in state_d if k.startswith("w_base_"))
        self.r_hid = int(state_d["V_0"].shape[1])
        self.part_shapes = [(self.r_in, 3), (self.r_in,), (self.num_hidden, self.r_hid, self.r_hid), (self.num_hidden, self.r_hid), (1, self.D), (1,)]
        self.part_sizes = [int(math.prod(s)) for s in self.part_shapes]
        self.code_dim = int(sum(self.part_sizes))
        for k, v in state_d.items():
            self.register_buffer(k, v.float().contiguous())

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device="cuda"):
        ck = safe_load(ckpt_path, map_location="cpu")
        return cls(ck["model_state_dict"], ck.get("model_config", {})).to(device).eval()

    def forward(self, pts: torch.Tensor, fc: torch.Tensor) -> torch.Tensor:
        B, parts, ptr = fc.shape[0], [], 0
        for sz, shp in zip(self.part_sizes, self.part_shapes):
            parts.append(fc[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        R_in, c_in, R, c, dwo, dbo = parts
        y = F.linear(pts, self.w_in, self.b_in) + torch.matmul(0.25 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), self.U_in_T)
        h = torch.sin(self.omega_vec * y)
        for l in range(self.num_hidden):
            base = F.linear(h, getattr(self, f"w_base_{l}"), getattr(self, f"b_base_{l}"))
            hr = torch.bmm(torch.matmul(h, getattr(self, f"V_{l}")), R[:, l].transpose(1, 2)) + c[:, l].unsqueeze(1)
            h = F.silu(base + torch.matmul(hr, getattr(self, f"U_T_{l}")))
        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + dwo).transpose(1, 2)) + (self.b_out_base.view(1, 1, 1) + dbo.view(-1, 1, 1))
        return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior + res.float()
