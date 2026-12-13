"""Phase 10 (`v14`) 100% Commercial-Safe MIT `SylvaOmni-v2` Dual-Resolution (`v0=0.05m`, 12-Bit) Foundation + 3D Panoptic + Cliff Adapter Architecture.

Key upgrades over frozen `sylva_omni_v13.py`:
- Fine `v0 = 0.05 m` metric voxels with 12-bit `[0, 4095]^3` Morton + Hilbert 4-curve serialization (`204.8 m` tile span).
- `O(N)` multi-scale voxel eigen-geometry (`0.05 m` fine 8-ch + `0.25 m / 0.75 m / 2.0 m` 18-ch = `26` channels -> `58`-ch stem)
  so thin overhead powerlines, poles, wood stems, roofs, and cars vs trucks separate cleanly at layer 0.
- 10-class internal semantic schema (`{0:Ground, 1:TreeWood, 2:TreeLeaf, 3:LowVeg, 4:Building, 5:Tower, 6:Powerline, 7:Pole,
  8:Car, 9:TruckBridge}`) with `sem10_logits_to_sem9_probs()` for clean 9-class CLI interoperability.
- `PanopticTreeDecoderV14` (`Q = 256` queries) with true **3D** ISA-guided shifted FPS (`(x, y, 0.85*z)`), separating stacked
  understory saplings directly beneath overstory crowns (`BlueCat`-class stands) for One-to-One + One-to-Many matching.
- Decoupled `CliffAdapterV14` (`< 2.5 MB`) for zero-interference prompted steep-cliff height/base/stem/wood specialization.
- Static opset-17 ONNX student `SylvaOmniLiteV14` & `SylvaOmniLiteOnnxWrapperV14`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

try:
    import spconv.pytorch as _spconv
    HAS_SPCONV = True
except Exception:
    _spconv = None
    HAS_SPCONV = False

from stemtrace.models.sylva_ptv3 import (
    _AXIAL_7_CPU,
    _OFFSETS_27_CPU,
    PromptBridge,
    SubM3DConv,
    _compute_multiscale_agl_and_slope,
    _eigh_3x3_symmetric,
)

OMNI_CLASSES_V14: tuple[str, ...] = (
    'Ground',
    'TreeWood',
    'TreeLeaf',
    'LowVeg',
    'Building',
    'Tower',
    'Powerline',
    'Pole',
    'Car',
    'TruckBridge',
)
NUM_CLASSES_V14: int = len(OMNI_CLASSES_V14)  # 10
UNSPLIT_TREE_SEM_V14: int = 10  # Sentinel for unlabeled-wood/leaf tree points (never collides with TruckBridge=9)


def build_phys_7ch_np(
    n: int,
    *,
    ret_num: Any = None,
    num_ret: Any = None,
    inten_pct: Any = None,
    inten_raw: Any = None,
) -> tuple[Any, Any]:
    """Build canonical 7-channel LiDAR return/intensity tensor + `[has_ret, has_inten]` flags."""
    import numpy as np

    has_r = 0.0
    if ret_num is not None and num_ret is not None and len(num_ret) == n and float(np.max(num_ret)) > 1.01:
        has_r = 1.0
        nr_f = np.maximum(np.asarray(num_ret, dtype=np.float32), 1.0)
        rn_f = np.clip(np.asarray(ret_num, dtype=np.float32), 1.0, nr_f)
    else:
        rn_f = np.ones(n, dtype=np.float32)
        nr_f = np.ones(n, dtype=np.float32)

    has_i = 0.0
    if inten_pct is not None and len(inten_pct) == n:
        ip = np.clip(np.asarray(inten_pct, dtype=np.float32), 0.0, 1.0)
        has_i = 1.0 if float(ip.max() - ip.min()) > 1e-4 else 0.0
    elif inten_raw is not None and len(inten_raw) == n:
        iv = np.asarray(inten_raw, dtype=np.float64)
        fin = np.isfinite(iv)
        if fin.any():
            p2, p98 = np.percentile(iv[fin], [2.0, 98.0])
            if p98 - p2 > 1e-4:
                ip = np.clip((np.where(fin, iv, p2) - p2) / (p98 - p2), 0.0, 1.0).astype(np.float32)
                has_i = 1.0
            else:
                ip = np.full(n, 0.5, dtype=np.float32)
        else:
            ip = np.full(n, 0.5, dtype=np.float32)
    else:
        ip = np.full(n, 0.5, dtype=np.float32)

    phys = np.column_stack((
        np.clip(rn_f / nr_f, 0.0, 1.0),
        np.clip(nr_f / 6.0, 0.0, 1.0),
        (rn_f >= nr_f).astype(np.float32),
        ip,
        np.full(n, 0.5, dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        (rn_f <= 1.01).astype(np.float32),
    )).astype(np.float32)
    return phys, np.array([has_r, has_i], dtype=np.float32)


def build_phys_7ch_from_npz_v14(d: Any) -> tuple[Any, Any, Any]:
    """Decode `xyz`, canonical 7-ch `phys`, and `[has_ret, has_inten]` flags from a Stage 0 `.npz` tile."""
    import numpy as np

    xyz = np.asarray(d['xyz'], dtype=np.float32)
    n = len(xyz)
    rn = d['ret_num'] if 'ret_num' in d.files else None
    nr = d['num_ret'] if 'num_ret' in d.files else None
    ip = d['inten_pct'] if 'inten_pct' in d.files else None
    phys, flags = build_phys_7ch_np(n, ret_num=rn, num_ret=nr, inten_pct=ip)
    if 'attr_flags' in d.files:
        af = np.asarray(d['attr_flags'], dtype=np.float32).ravel()[:2]
        if len(af) == 2:
            flags = af.copy()
    return xyz, phys, flags


def sem10_logits_to_sem9_probs(sem10_logits: torch.Tensor) -> torch.Tensor:
    """Collapse 10-class logits cleanly into the public 9-class probability schema (`{Car, TruckBridge} -> VehicleBridge`)."""
    p10 = F.softmax(sem10_logits.float(), dim=-1)
    p_vb = (p10[..., 8] + p10[..., 9]).unsqueeze(-1)
    return torch.cat((p10[..., :8], p_vb), dim=-1)


@torch.no_grad()
def _morton_3d_v14(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor, order_id: int = 0) -> torch.Tensor:
    """Exact 12-bit 3D Morton code supporting `[0, 4095]^3` (`204.8 m` span at `v0=0.05 m`, fits in 36 bits)."""
    c = (ix.clamp(0, 4095).long(), iy.clamp(0, 4095).long(), iz.clamp(0, 4095).long())
    perms = ((0, 1, 2), (1, 0, 2), (2, 0, 1), (1, 2, 0))
    px, py, pz = perms[order_id % 4]
    x, y, z = c[px], c[py], c[pz]

    def _split12(v: torch.Tensor) -> torch.Tensor:
        v = v & 0xFFF
        v = (v | (v << 16)) & 0x0F0000FF
        v = (v | (v << 8)) & 0x0F00F00F
        v = (v | (v << 4)) & 0xC30C30C3
        v = (v | (v << 2)) & 0x249249249
        return v

    return _split12(x) | (_split12(y) << 1) | (_split12(z) << 2)


@torch.no_grad()
def _hilbert_3d_codes_v14(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor, *, transpose_xy: bool = False) -> torch.Tensor:
    """Vectorized Skilling 3D Hilbert space-filling curve index for 12-bit coordinates in `[0, 4095]^3`."""
    c0 = (iy if transpose_xy else ix).clamp(0, 4095).long()
    c1 = (ix if transpose_xy else iy).clamp(0, 4095).long()
    c2 = iz.clamp(0, 4095).long()
    x0, x1, x2 = c0.clone(), c1.clone(), c2.clone()

    bits = 12
    q = 1 << (bits - 1)
    while q > 1:
        p = q - 1
        for xs_idx in (0, 1, 2):
            cur = x0 if xs_idx == 0 else (x1 if xs_idx == 1 else x2)
            m = (cur & q) != 0
            x0 = torch.where(m, x0 ^ p, x0)
            if xs_idx == 1:
                t = (x0 ^ x1) & p
                x0 = torch.where(~m, x0 ^ t, x0)
                x1 = torch.where(~m, x1 ^ t, x1)
            elif xs_idx == 2:
                t = (x0 ^ x2) & p
                x0 = torch.where(~m, x0 ^ t, x0)
                x2 = torch.where(~m, x2 ^ t, x2)
        q >>= 1

    x1 = x1 ^ x0
    x2 = x2 ^ x1
    t = torch.zeros_like(x0)
    q = 1 << (bits - 1)
    while q > 1:
        t = torch.where((x2 & q) != 0, t ^ (q - 1), t)
        q >>= 1
    x0 = x0 ^ t
    x1 = x1 ^ t
    x2 = x2 ^ t

    code = torch.zeros_like(x0)
    for b in range(bits - 1, -1, -1):
        bit0 = (x0 >> b) & 1
        bit1 = (x1 >> b) & 1
        bit2 = (x2 >> b) & 1
        code = (code << 3) | (bit0 << 2) | (bit1 << 1) | bit2
    return code


@torch.no_grad()
def _encode_curve_3d_v14(q: torch.Tensor, order_id: int) -> torch.Tensor:
    oid = order_id % 4
    if oid < 2:
        return _morton_3d_v14(q[:, 0], q[:, 1], q[:, 2], oid)
    return _hilbert_3d_codes_v14(q[:, 0], q[:, 1], q[:, 2], transpose_xy=(oid == 3))


def _voxel_pool_v14(
    xyz: torch.Tensor,
    feat: torch.Tensor,
    b_idx: torch.Tensor,
    q_coords: torch.Tensor,
    *,
    v_size_for_geo: float | None = None,
):
    """Voxel pool supporting 12-bit coordinates `[0, 4090]` (`204.5 m` span at `0.05 m` voxels)."""
    q = q_coords.clamp(0, 4090)
    keys = (b_idx.long() << 36) | (q[:, 0] << 24) | (q[:, 1] << 12) | q[:, 2]
    uniq, inv = torch.unique(keys, sorted=True, return_inverse=True)
    m = len(uniq)
    b_out = uniq >> 36
    q_out = torch.stack(((uniq >> 24) & 0xFFF, (uniq >> 12) & 0xFFF, uniq & 0xFFF), dim=1)

    cnt = torch.bincount(inv, minlength=m).float().clamp_min(1.0).unsqueeze(-1)
    xyz_f = xyz.float()
    xyz_out = torch.zeros((m, 3), device=xyz.device, dtype=torch.float32)
    xyz_out.index_add_(0, inv, xyz_f)
    xyz_out = xyz_out / cnt

    feat_out = torch.zeros((m, feat.shape[1]), device=xyz.device, dtype=torch.float32)
    feat_out.index_add_(0, inv, feat.float())
    feat_out = feat_out / cnt

    geo_stats = None
    if v_size_for_geo is not None:
        with torch.no_grad():
            d_xyz = (xyz_f - xyz_out[inv]).float()
            outer = d_xyz.unsqueeze(2) * d_xyz.unsqueeze(1)
            cov = torch.zeros((m, 3, 3), device=xyz.device, dtype=torch.float32)
            cov.index_add_(0, inv, outer)
            cov = cov / cnt.unsqueeze(-1).float()
            std_xyz = torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1).clamp_min(0.0) + 1e-6)
            std_norm = (std_xyz / float(v_size_for_geo)).clamp(0.0, 1.5)

            linearity = torch.zeros((m, 1), device=xyz.device, dtype=torch.float32)
            planarity = torch.zeros((m, 1), device=xyz.device, dtype=torch.float32)
            sphericity = torch.ones((m, 1), device=xyz.device, dtype=torch.float32)
            vert_e1z = torch.zeros((m, 1), device=xyz.device, dtype=torch.float32)
            norm_e3z = torch.zeros((m, 1), device=xyz.device, dtype=torch.float32)

            idx_multi = torch.nonzero(cnt.squeeze(-1) >= 2.0, as_tuple=False).squeeze(-1)
            if idx_multi.numel() > 0:
                reg3 = torch.diag(torch.tensor([1.00e-5, 1.25e-5, 1.75e-5], device=xyz.device, dtype=torch.float32)).unsqueeze(0)
                evals, evecs = _eigh_3x3_symmetric(cov[idx_multi] + reg3)
                evals = evals.clamp_min(1e-6)
                l3, l2, l1 = evals[:, 0:1], evals[:, 1:2], evals[:, 2:3].clamp_min(1e-5)
                linearity[idx_multi] = ((l1 - l2) / l1).clamp(0.0, 1.0)
                planarity[idx_multi] = ((l2 - l3) / l1).clamp(0.0, 1.0)
                sphericity[idx_multi] = (l3 / l1).clamp(0.0, 1.0)
                vert_e1z[idx_multi] = evecs[:, 2, 2:3].abs()
                norm_e3z[idx_multi] = evecs[:, 2, 0:1].abs()
            geo_stats = torch.cat((std_norm, linearity, planarity, sphericity, vert_e1z, norm_e3z), dim=-1)

    return xyz_out, feat_out, b_out, q_out, inv, cnt.squeeze(-1), uniq, geo_stats


@torch.no_grad()
def compute_multiscale_voxel_geo_v14(
    v_xyz0: torch.Tensor,
    b0: torch.Tensor,
    q0: torch.Tensor,
    geo0: torch.Tensor,
    *,
    v0: float = 0.05,
    macro_scales_m: tuple[float, float, float] = (0.25, 0.75, 2.0),
) -> torch.Tensor:
    """Compute O(N) 26-channel multi-scale voxel eigen-geometry (`8 fine + 3*6 macro`) aligned to `v0` voxels."""
    chunks: list[torch.Tensor] = [geo0.float()]
    dummy = torch.empty((len(v_xyz0), 0), device=v_xyz0.device, dtype=torch.float32)
    for r_m in macro_scales_m:
        stride = max(2, int(round(float(r_m) / float(v0))))
        _, _, _, _, inv_s, _, _, g_s = _voxel_pool_v14(
            v_xyz0, dummy, b0, q0 // stride, v_size_for_geo=float(r_m),
        )
        # g_s has [std_x, std_y, std_z, lin, pla, sph, vert_e1z, norm_e3z] -> pick (lin, pla, sph, vert, norm, std_z)
        g6 = torch.cat((g_s[:, 3:8], g_s[:, 2:3]), dim=-1)
        chunks.append(g6[inv_s])
    return torch.cat(chunks, dim=-1)


def _build_3x3x3_neighbors_v14(uniq_keys: torch.Tensor, b_idx: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M = len(uniq_keys)
    if M == 0:
        return (
            torch.empty((0, 27), device=q.device, dtype=torch.long),
            torch.empty((0, 7), device=q.device, dtype=torch.long),
        )
    offs = _OFFSETS_27_CPU.to(q.device)
    qn = q[:, None, :] + offs[None, :, :]
    in_b = (qn >= 0).all(dim=-1) & (qn <= 4090).all(dim=-1)
    qc = qn.clamp(0, 4090)
    q_keys = (b_idx[:, None].long() << 36) | (qc[:, :, 0] << 24) | (qc[:, :, 1] << 12) | qc[:, :, 2]
    pos = torch.clamp(torch.searchsorted(uniq_keys, q_keys.reshape(-1)), 0, M - 1).view(M, 27)
    valid = in_b & (uniq_keys[pos] == q_keys)
    nbr27 = torch.where(valid, pos, M)
    nbr7 = nbr27[:, _AXIAL_7_CPU.to(q.device)].contiguous()
    return nbr27, nbr7


def build_point_features_v14(
    pts_list: list[torch.Tensor],
    phys_list: list[torch.Tensor],
    flags_list: list[torch.Tensor],
    apex_list: list[torch.Tensor],
    has_prompt_list: list[float] | torch.Tensor,
    *,
    fixed_zero_origin: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct exact 31-ch metric forestry+structure point features (+1 log_cnt +26 ms_geo = 58-ch stem)."""
    device = pts_list[0].device
    pt_in_l, xyz_norm_l, b_l = [], [], []
    for b in range(len(pts_list)):
        pts = pts_list[b].float()
        phys = phys_list[b].float()
        if phys.shape[1] < 7:
            phys = torch.cat((phys, torch.zeros((len(pts), 7 - phys.shape[1]), device=device, dtype=torch.float32)), dim=-1)
        elif phys.shape[1] > 7:
            phys = phys[:, :7]
        flg = flags_list[b].float().unsqueeze(0).expand(len(pts), -1)[:, :2]
        apx = apex_list[b].float()
        hp = float(has_prompt_list[b])

        xyz_c = (pts - pts.mean(dim=0, keepdim=True)) / 25.0
        z_min = pts[:, 2:3].min()
        z_span = (pts[:, 2:3].max() - z_min).clamp_min(2.0)
        z_rel = ((pts[:, 2:3] - z_min) / z_span).clamp(0.0, 1.0)
        z_norm = ((pts[:, 2:3] - z_min) / 50.0).clamp(0.0, 2.5)
        agl_3m, z_agl_low, grad_3m = _compute_multiscale_agl_and_slope(pts, cell=3.0)
        agl_10m, _, grad_10m = _compute_multiscale_agl_and_slope(pts, cell=10.0)
        agl_24m, _, _ = _compute_multiscale_agl_and_slope(pts, cell=24.0)
        slope_mag = torch.linalg.norm(grad_10m, dim=-1, keepdim=True).clamp(0.0, 2.0)

        dx = pts[:, 0:1] - apx[0]
        dy = pts[:, 1:2] - apx[1]
        dz_down = apx[2] - pts[:, 2:3]
        r_xy = torch.hypot(dx, dy)
        sig_g1 = 3.0 + 0.14 * torch.clamp(dz_down, min=0.0)
        sig_g2 = 1.8 + 0.08 * torch.clamp(dz_down, min=0.0)
        cone1 = torch.exp(-0.5 * (r_xy / sig_g1) ** 2)
        cone2 = torch.exp(-0.5 * (r_xy / sig_g2) ** 2)
        above_apx = torch.sigmoid((pts[:, 2:3] - apx[2]) * 2.0)
        prompt_feats = torch.cat((
            dx / 25.0, dy / 25.0, dz_down / 50.0, (r_xy / 25.0).clamp_max(2.5),
            cone1, cone2, above_apx,
        ), dim=-1) * hp
        hp_col = torch.full((len(pts), 1), hp, device=device, dtype=torch.float32)

        pt_in_l.append(torch.cat((
            xyz_c, z_rel, z_norm, agl_3m, z_agl_low, grad_3m, agl_10m, grad_10m,
            agl_24m, slope_mag, phys, flg, prompt_feats, hp_col,
        ), dim=-1))
        xyz_norm_l.append(pts.clamp_min(0.0) if fixed_zero_origin else (pts - pts.min(dim=0, keepdim=True).values))
        b_l.append(torch.full((len(pts),), b, device=device, dtype=torch.long))

    return (
        torch.cat(pts_list, dim=0).float(),
        torch.cat(xyz_norm_l, dim=0).float(),
        torch.cat(pt_in_l, dim=0).float(),
        torch.cat(b_l, dim=0),
        torch.stack([a.float() for a in apex_list], dim=0),
        torch.as_tensor(has_prompt_list, device=device, dtype=torch.float32),
    )


class _MLP_PTv3(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, out_ch: int):
        super().__init__()
        self.fc1 = nn.Linear(in_ch, hid_ch)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hid_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Attn_PTv3(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)


class OmniPTv3BlockV14(nn.Module):
    """Point Transformer V3 block matching MIT `Pointcept` weights with 12-bit 4-curve serialization."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        patch_size: int = 1024,
        order_id: int = 0,
        mlp_ratio: float = 4.0,
        *,
        use_spconv: bool = True,
        indice_key: str = 'ptv3',
        onnx_pure: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.patch_size = int(patch_size)
        self.order_id = int(order_id)
        self.use_spconv = bool(use_spconv and HAS_SPCONV and not onnx_pure)
        self.onnx_pure = bool(onnx_pure)

        if self.use_spconv:
            self.cpe = nn.ModuleList([
                _spconv.SubMConv3d(self.dim, self.dim, kernel_size=3, padding=1, bias=True, indice_key=indice_key),
                nn.Linear(self.dim, self.dim),
                nn.LayerNorm(self.dim),
            ])
        else:
            self.subm_cpe = SubM3DConv(self.dim, onnx_pure=onnx_pure)

        self.pos_proj = nn.Linear(3, self.dim)
        self.norm1 = nn.ModuleList([nn.LayerNorm(self.dim)])
        self.attn = _Attn_PTv3(self.dim, self.num_heads)
        self.norm2 = nn.ModuleList([nn.LayerNorm(self.dim)])
        hid = int(self.dim * mlp_ratio)
        self.mlp = nn.ModuleList([_MLP_PTv3(self.dim, hid, self.dim)])

    def _apply_cpe(
        self,
        feat: torch.Tensor,
        sp_meta: dict[str, Any] | None,
        nbr_idx: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        if self.use_spconv:
            assert sp_meta is not None
            c_out = _run_spconv_subm_v14(self.cpe[0], feat, sp_meta)
            x_cpe = self.cpe[2](self.cpe[1](c_out))
            return feat + x_cpe
        assert nbr_idx is not None
        return self.subm_cpe(feat, nbr_idx)

    def forward_patched_onnx(
        self,
        feat: torch.Tensor,
        nbr_pair: tuple[torch.Tensor, torch.Tensor],
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        px_rel_patched: torch.Tensor,
        attn_bias_mask: torch.Tensor,
        valid_flat: torch.Tensor,
    ) -> torch.Tensor:
        feat = self.subm_cpe(feat, nbr_pair)
        f_pad_in = torch.cat((feat[perm], torch.zeros((self.patch_size, self.dim), device=feat.device, dtype=feat.dtype)), dim=0)
        pf = f_pad_in[valid_flat].view(-1, self.patch_size, self.dim)
        pf = pf + self.pos_proj(px_rel_patched)

        h = self.norm1[0](pf)
        Np = h.shape[0]
        qkv = self.attn.qkv(h).view(Np, self.patch_size, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q_t, k_t, v_t = qkv[0], qkv[1], qkv[2]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale + attn_bias_mask
        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v_t).transpose(1, 2).reshape(Np, self.patch_size, self.dim)
        pf = pf + self.attn.proj(attn_out)
        pf = pf + self.mlp[0](self.norm2[0](pf))
        flat = pf.reshape(-1, self.dim)
        return flat[:perm.shape[0]][inv_perm]

    def forward(
        self,
        feat: torch.Tensor,
        xyz: torch.Tensor,
        q: torch.Tensor,
        b_idx: torch.Tensor,
        batch_size: int,
        *,
        sp_meta: dict[str, Any] | None = None,
        nbr_idx: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_sort: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if len(feat) == 0:
            return feat
        feat = self._apply_cpe(feat, sp_meta, nbr_idx)

        if precomputed_sort is not None:
            perm, inv_perm = precomputed_sort
        else:
            with torch.no_grad():
                code = _encode_curve_3d_v14(q, self.order_id)
                sort_k = (b_idx.long() << 36) | code
                perm = torch.argsort(sort_k)
                inv_perm = torch.empty_like(perm)
                inv_perm[perm] = torch.arange(len(perm), device=perm.device)

        f_s, x_s, b_s = feat[perm], xyz[perm], b_idx[perm]
        counts = torch.bincount(b_s, minlength=batch_size).tolist()
        P, C, H, D = self.patch_size, self.dim, self.num_heads, self.head_dim
        patches_f, patches_x, patches_m = [], [], []
        off = 0
        for nb in counts:
            if nb == 0:
                continue
            n_pad = (-nb) % P
            fb, xb = f_s[off:off + nb], x_s[off:off + nb]
            mb = torch.ones(nb + n_pad, device=feat.device, dtype=torch.bool)
            if n_pad > 0:
                fb = F.pad(fb, (0, 0, 0, n_pad))
                xb = F.pad(xb, (0, 0, 0, n_pad))
                mb[nb:] = False
            patches_f.append(fb.view(-1, P, C))
            patches_x.append(xb.view(-1, P, 3))
            patches_m.append(mb.view(-1, P))
            off += nb
        if not patches_f:
            return feat

        pf = torch.cat(patches_f, dim=0)
        px = torch.cat(patches_x, dim=0)
        pm = torch.cat(patches_m, dim=0)
        Np = pf.shape[0]
        pm_f = pm.unsqueeze(-1).to(pf.dtype)
        pf = pf * pm_f
        pm_cnt = pm.sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
        px_mean = (px * pm.unsqueeze(-1).float()).sum(dim=1, keepdim=True) / pm_cnt
        px_rel = (px - px_mean) * pm.unsqueeze(-1).float()
        pf = pf + self.pos_proj(px_rel.to(pf.dtype)) * pm_f

        h = self.norm1[0](pf)
        qkv = self.attn.qkv(h).view(Np, P, 3, H, D).permute(2, 0, 3, 1, 4)
        q_t, k_t, v_t = qkv[0], qkv[1], qkv[2]
        full_mask = pm.all(dim=1)
        if bool(full_mask.all()):
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t)
        else:
            full_idx = torch.nonzero(full_mask, as_tuple=False).squeeze(-1)
            part_idx = torch.nonzero(~full_mask, as_tuple=False).squeeze(-1)
            out_chunks, idx_chunks = [], []
            if full_idx.numel() > 0:
                out_chunks.append(F.scaled_dot_product_attention(q_t[full_idx], k_t[full_idx], v_t[full_idx]))
                idx_chunks.append(full_idx)
            if part_idx.numel() > 0:
                out_chunks.append(F.scaled_dot_product_attention(q_t[part_idx], k_t[part_idx], v_t[part_idx], attn_mask=pm[part_idx, None, None, :]))
                idx_chunks.append(part_idx)
            if len(out_chunks) == 1:
                attn_out = out_chunks[0]
            else:
                cat_idx = torch.cat(idx_chunks, dim=0)
                inv_patch = torch.empty_like(cat_idx)
                inv_patch[cat_idx] = torch.arange(cat_idx.numel(), device=cat_idx.device)
                attn_out = torch.cat(out_chunks, dim=0)[inv_patch]

        pf = pf + self.attn.proj(attn_out.transpose(1, 2).reshape(Np, P, C))
        pf = pf + self.mlp[0](self.norm2[0](pf))
        return pf[pm][inv_perm]


def _run_spconv_subm_v14(conv_layer: nn.Module, feat: torch.Tensor, sp_meta: dict[str, Any]) -> torch.Tensor:
    with torch.amp.autocast('cuda', enabled=False):
        f_in = feat.to(conv_layer.weight.dtype)
        st_cached = sp_meta.get('st')
        if st_cached is None:
            st = _spconv.SparseConvTensor(
                features=f_in,
                indices=sp_meta['indices'],
                spatial_shape=sp_meta['spatial_shape'],
                batch_size=sp_meta['batch_size'],
                grid=sp_meta.get('grid'),
            )
            st_out = conv_layer(st)
            sp_meta['grid'] = st_out.grid
            sp_meta['st'] = st_out.replace_feature(st_out.features.detach())
        else:
            st_out = conv_layer(st_cached.replace_feature(f_in))
        return st_out.features.to(feat.dtype)


def _make_sp_meta_v14(b_idx: torch.Tensor, q: torch.Tensor, batch_size: int) -> dict[str, Any]:
    qc = q.clamp(0, 4090).to(torch.int32)
    indices = torch.stack((b_idx.to(torch.int32), qc[:, 2], qc[:, 1], qc[:, 0]), dim=1).contiguous()
    if len(qc) == 0:
        sp_shape = [8, 8, 8]
    else:
        mx = qc.max(dim=0).values
        sp_shape = [max(int(mx[2].item()) + 4, 8), max(int(mx[1].item()) + 4, 8), max(int(mx[0].item()) + 4, 8)]
    return {'indices': indices, 'spatial_shape': sp_shape, 'batch_size': int(batch_size), 'grid': None, 'st': None}


def _make_sort_cache_v14(q: torch.Tensor, b_idx: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    cache = {}
    with torch.no_grad():
        for oid in range(4):
            code = _encode_curve_3d_v14(q, oid)
            sort_k = (b_idx.long() << 36) | code
            perm = torch.argsort(sort_k)
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(len(perm), device=perm.device)
            cache[oid] = (perm, inv)
    return cache


def _get_sort_perm_v14(
    q: torch.Tensor,
    b_idx: torch.Tensor,
    oid: int,
    sort_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    oid_m = oid % 4
    cached = sort_cache.get(oid_m)
    if cached is not None:
        return cached
    with torch.no_grad():
        code = _encode_curve_3d_v14(q, oid_m)
        sort_k = (b_idx.long() << 36) | code
        perm = torch.argsort(sort_k)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(len(perm), device=perm.device)
        sort_cache[oid_m] = (perm, inv)
    return perm, inv


class SylvaOmniEncoderV14(nn.Module):
    """5-stage official MIT PTv3-aligned encoder (`v0=0.05 m`, 12-bit 4-curve, 58-ch multiscale eigen stem)."""

    def __init__(self, v0: float = 0.05, *, use_spconv: bool = True, patch_size: int = 1024):
        super().__init__()
        self.v0 = float(v0)
        self.use_grad_ckpt = False
        self.use_spconv = bool(use_spconv and HAS_SPCONV)
        self.patch_size = int(patch_size)
        dims = (32, 64, 128, 256, 512)
        heads = (2, 4, 8, 16, 32)
        patches = (patch_size, patch_size, patch_size, patch_size, min(patch_size, 512))
        depths = (2, 2, 2, 6, 2)

        # 31 point feats + 1 log_cnt + 26 multiscale eigen-geometry channels = 58
        self.stem_in = nn.Sequential(nn.Linear(58, dims[0]), nn.LayerNorm(dims[0]), nn.GELU())
        if self.use_spconv:
            self.stem_conv = _spconv.SubMConv3d(dims[0], dims[0], kernel_size=3, padding=1, bias=True, indice_key='enc0')
        else:
            self.subm_stem = SubM3DConv(dims[0])

        self.enc0 = nn.ModuleList([OmniPTv3BlockV14(dims[0], heads[0], patches[0], order_id=(0, 2)[i], use_spconv=self.use_spconv, indice_key='enc0') for i in range(depths[0])])
        self.down0 = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.LayerNorm(dims[1]), nn.GELU())
        self.enc1 = nn.ModuleList([OmniPTv3BlockV14(dims[1], heads[1], patches[1], order_id=(1, 3)[i], use_spconv=self.use_spconv, indice_key='enc1') for i in range(depths[1])])
        self.down1 = nn.Sequential(nn.Linear(dims[1], dims[2]), nn.LayerNorm(dims[2]), nn.GELU())
        self.enc2 = nn.ModuleList([OmniPTv3BlockV14(dims[2], heads[2], patches[2], order_id=(2, 0)[i], use_spconv=self.use_spconv, indice_key='enc2') for i in range(depths[2])])
        self.prompt2 = PromptBridge(dims[2])
        self.down2 = nn.Sequential(nn.Linear(dims[2], dims[3]), nn.LayerNorm(dims[3]), nn.GELU())
        self.enc3 = nn.ModuleList([OmniPTv3BlockV14(dims[3], heads[3], patches[3], order_id=i % 4, use_spconv=self.use_spconv, indice_key='enc3') for i in range(depths[3])])
        self.prompt3 = PromptBridge(dims[3])
        self.down3 = nn.Sequential(nn.Linear(dims[3], dims[4]), nn.LayerNorm(dims[4]), nn.GELU())
        self.enc4 = nn.ModuleList([OmniPTv3BlockV14(dims[4], heads[4], patches[4], order_id=(1, 3)[i], use_spconv=self.use_spconv, indice_key='enc4') for i in range(depths[4])])

    def _run_blk(self, blk: OmniPTv3BlockV14, feat: torch.Tensor, xyz: torch.Tensor, q: torch.Tensor, b: torch.Tensor, B: int, sp_m, nbr, sort_cache) -> torch.Tensor:
        ps = _get_sort_perm_v14(q, b, blk.order_id, sort_cache)
        if self.use_grad_ckpt and self.training and torch.is_grad_enabled():
            return _grad_ckpt(lambda f, _blk=blk: _blk(f, xyz, q, b, B, sp_meta=sp_m, nbr_idx=nbr, precomputed_sort=ps), feat, use_reentrant=False)
        return blk(feat, xyz, q, b, B, sp_meta=sp_m, nbr_idx=nbr, precomputed_sort=ps)

    def _stage_geom(self, b_s: torch.Tensor, q_s: torch.Tensor, uniq_s: torch.Tensor, B: int):
        sp_m = _make_sp_meta_v14(b_s, q_s, B) if self.use_spconv else None
        nbr = None if self.use_spconv else _build_3x3x3_neighbors_v14(uniq_s, b_s, q_s)
        sc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        return sp_m, nbr, sc

    def forward_hierarchy(
        self,
        pts_list: list[torch.Tensor],
        phys_list: list[torch.Tensor],
        flags_list: list[torch.Tensor],
        apex_list: list[torch.Tensor],
        has_prompt_list: list[float] | torch.Tensor,
        *,
        fixed_zero_origin: bool = False,
    ) -> dict[str, Any]:
        B = len(pts_list)
        pts_raw, xyz_pos, pt_in, b_pt, apex_b, hp_b = build_point_features_v14(
            pts_list, phys_list, flags_list, apex_list, has_prompt_list, fixed_zero_origin=fixed_zero_origin,
        )
        q_pt = torch.floor(xyz_pos / self.v0).long()
        v_xyz0, v_in0, b0, q0, inv_pt_v0, cnt0, uniq0, geo0 = _voxel_pool_v14(
            pts_raw, pt_in, b_pt, q_pt, v_size_for_geo=self.v0,
        )
        geo_ms0 = compute_multiscale_voxel_geo_v14(v_xyz0, b0, q0, geo0, v0=self.v0)
        sp0, nbr0, sc0 = self._stage_geom(b0, q0, uniq0, B)
        log_cnt = (torch.log1p(cnt0).unsqueeze(-1) / 4.0).clamp(0.0, 2.0)
        f0_in = self.stem_in(torch.cat((v_in0, log_cnt, geo_ms0), dim=-1))
        if self.use_spconv:
            f0 = f0_in + _run_spconv_subm_v14(self.stem_conv, f0_in, sp0)
        else:
            f0 = self.subm_stem(f0_in, nbr0)
        for blk in self.enc0:
            f0 = self._run_blk(blk, f0, v_xyz0, q0, b0, B, sp0, nbr0, sc0)

        v_xyz1, f1, b1, q1, inv_0to1, _, uniq1, _ = _voxel_pool_v14(v_xyz0, self.down0(f0), b0, q0 // 2)
        sp1, nbr1, sc1 = self._stage_geom(b1, q1, uniq1, B)
        for blk in self.enc1:
            f1 = self._run_blk(blk, f1, v_xyz1, q1, b1, B, sp1, nbr1, sc1)

        v_xyz2, f2, b2, q2, inv_1to2, _, uniq2, _ = _voxel_pool_v14(v_xyz1, self.down1(f1), b1, q1 // 2)
        sp2, nbr2, sc2 = self._stage_geom(b2, q2, uniq2, B)
        for blk in self.enc2:
            f2 = self._run_blk(blk, f2, v_xyz2, q2, b2, B, sp2, nbr2, sc2)
        f2, _ = self.prompt2(f2, v_xyz2, b2, apex_b, hp_b)

        v_xyz3, f3, b3, q3, inv_2to3, _, uniq3, _ = _voxel_pool_v14(v_xyz2, self.down2(f2), b2, q2 // 2)
        sp3, nbr3, sc3 = self._stage_geom(b3, q3, uniq3, B)
        for blk in self.enc3:
            f3 = self._run_blk(blk, f3, v_xyz3, q3, b3, B, sp3, nbr3, sc3)
        f3, p_tok3 = self.prompt3(f3, v_xyz3, b3, apex_b, hp_b)

        v_xyz4, f4, b4, q4, inv_3to4, _, uniq4, _ = _voxel_pool_v14(v_xyz3, self.down3(f3), b3, q3 // 2)
        sp4, nbr4, sc4 = self._stage_geom(b4, q4, uniq4, B)
        for blk in self.enc4:
            f4 = self._run_blk(blk, f4, v_xyz4, q4, b4, B, sp4, nbr4, sc4)

        return {
            'B': B, 'pts_raw': pts_raw, 'pt_in': pt_in, 'b_pt': b_pt, 'inv_pt_v0': inv_pt_v0, 'geo_ms0': geo_ms0,
            'apex_b': apex_b, 'hp_b': hp_b,
            's0': (f0, v_xyz0, q0, b0, sp0, nbr0, sc0),
            's1': (f1, v_xyz1, q1, b1, inv_0to1, sp1, nbr1, sc1),
            's2': (f2, v_xyz2, q2, b2, inv_1to2, sp2, nbr2, sc2),
            's3': (f3, v_xyz3, q3, b3, inv_2to3, p_tok3, sp3, nbr3, sc3),
            's4': (f4, v_xyz4, q4, b4, inv_3to4, sp4, nbr4, sc4),
        }


class _MaskedDecoderLayerV14(nn.Module):
    def __init__(self, d_q: int = 128, n_heads: int = 8):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(d_q)
        self.cross = nn.MultiheadAttention(d_q, n_heads, batch_first=True)
        self.norm_q2 = nn.LayerNorm(d_q)
        self.self_attn = nn.MultiheadAttention(d_q, n_heads, batch_first=True)
        self.norm_q3 = nn.LayerNorm(d_q)
        self.ffn = nn.Sequential(nn.Linear(d_q, d_q * 2), nn.GELU(), nn.Linear(d_q * 2, d_q))
        self.mask_embed = nn.Sequential(nn.Linear(d_q, d_q), nn.GELU(), nn.Linear(d_q, d_q))


class PanopticTreeDecoderV14(nn.Module):
    """6-layer Multi-Scale Masked Cross-Attention Panoptic Tree Decoder with true **3D** ISA-FPS query selection."""

    def __init__(self, n_queries: int = 256, d_q: int = 128, z_weight: float = 0.85):
        super().__init__()
        self.n_queries = int(n_queries)
        self.d_q = int(d_q)
        self.z_weight = float(z_weight)
        self.n_heads = 8

        self.proj_s3 = nn.Linear(256, d_q)
        self.proj_s2 = nn.Linear(128, d_q)
        self.proj_s1 = nn.Linear(64, d_q)
        self.pos_mlp = nn.Sequential(nn.Linear(3, d_q), nn.GELU(), nn.Linear(d_q, d_q))
        self.q_init = nn.Linear(d_q, d_q)
        self.seed_v1_head = nn.Linear(64, 1)
        self.center_v1_head = nn.Linear(64, 3)

        self.scale_schedule = (3, 2, 1, 3, 2, 1)
        self.layers = nn.ModuleList([_MaskedDecoderLayerV14(d_q, self.n_heads) for _ in range(6)])
        self.final_mask_embed = nn.Sequential(nn.Linear(d_q, d_q), nn.GELU(), nn.Linear(d_q, d_q))
        self.obj_head = nn.Linear(d_q, 1)
        self.iou_head = nn.Linear(d_q, 1)

    @torch.no_grad()
    def _isa_seed_fps_3d(self, shifted_xyz: torch.Tensor, salience: torch.Tensor) -> torch.Tensor:
        """Select `Q` candidate queries in full 3D `(x, y, z_weight * z)` shifted center space via FPS."""
        M = len(shifted_xyz)
        Q = self.n_queries
        if M <= Q:
            return torch.arange(Q, device=shifted_xyz.device, dtype=torch.long) % max(M, 1)
        pool_k = min(M, max(Q * 20, 5120))
        cand_idx = torch.topk(salience, k=pool_k, sorted=False).indices
        cxyz = shifted_xyz[cand_idx].clone()
        cxyz[:, 2] *= self.z_weight

        chosen = torch.empty(Q, device=cxyz.device, dtype=torch.long)
        chosen[0] = 0
        min_d2 = torch.sum((cxyz - cxyz[0:1]) ** 2, dim=-1)
        for i in range(1, Q):
            nxt = torch.argmax(min_d2)
            chosen[i] = nxt
            d2 = torch.sum((cxyz - cxyz[nxt].unsqueeze(0)) ** 2, dim=-1)
            min_d2 = torch.minimum(min_d2, d2)
        return cand_idx[chosen]

    def forward(
        self,
        *,
        d3: torch.Tensor, v_xyz3: torch.Tensor, b3: torch.Tensor, inv_2to3: torch.Tensor,
        d2: torch.Tensor, v_xyz2: torch.Tensor, b2: torch.Tensor, inv_1to2: torch.Tensor,
        d1: torch.Tensor, v_xyz1: torch.Tensor, b1: torch.Tensor,
        inv_pt_v1: torch.Tensor, pt_mask_feat: torch.Tensor, b_pt: torch.Tensor,
        p_tree_pt: torch.Tensor,
        gt_tree_pt: torch.Tensor | None,
        B: int,
    ) -> dict[str, Any]:
        device = d1.device
        n1, n2, n3 = len(v_xyz1), len(v_xyz2), len(v_xyz3)
        pt_tree_f = p_tree_pt.detach().float()
        if gt_tree_pt is not None:
            pt_tree_f = torch.where(gt_tree_pt >= 0.0, gt_tree_pt.float().clamp_min(0.0), pt_tree_f)

        def _pool_prob(src_p: torch.Tensor, inv_idx: torch.Tensor, m_len: int) -> torch.Tensor:
            num = torch.zeros(m_len, device=device, dtype=torch.float32)
            den = torch.bincount(inv_idx, minlength=m_len).float().clamp_min(1.0)
            num.index_add_(0, inv_idx, src_p)
            return num / den

        inv_pt_v2 = inv_1to2[inv_pt_v1]
        inv_pt_v3 = inv_2to3[inv_pt_v2]
        tree_p_v1 = _pool_prob(pt_tree_f, inv_pt_v1, n1)
        tree_p_v2 = _pool_prob(pt_tree_f, inv_pt_v2, n2)
        tree_p_v3 = _pool_prob(pt_tree_f, inv_pt_v3, n3)

        sal_v1 = torch.sigmoid(self.seed_v1_head(d1).squeeze(-1)).float()
        ctr_v1 = self.center_v1_head(d1).float()
        k3_all = self.proj_s3(d3).float()
        k2_all = self.proj_s2(d2).float()
        k1_all = self.proj_s1(d1).float()
        d_scale = 1.0 / math.sqrt(float(self.d_q))

        obj_logits_b, iou_preds_b, pt_masks_b, query_xyz_b, aux_pt_masks_b = [], [], [], [], []
        scale_map = {
            3: (k3_all, v_xyz3, b3, tree_p_v3, inv_pt_v3),
            2: (k2_all, v_xyz2, b2, tree_p_v2, inv_pt_v2),
            1: (k1_all, v_xyz1, b1, tree_p_v1, inv_pt_v1),
        }

        for b_i in range(B):
            m_pt_b = b_pt == b_i
            n_pt_b = int(m_pt_b.sum())
            pt_tree_b = pt_tree_f[m_pt_b] > 0.35
            m_v1_b = (b1 == b_i) & (tree_p_v1 > 0.28)
            if int(m_v1_b.sum()) < 8 or int(pt_tree_b.sum()) < 8:
                obj_logits_b.append(torch.full((self.n_queries,), -8.0, device=device))
                iou_preds_b.append(torch.zeros((self.n_queries,), device=device))
                pt_masks_b.append(torch.full((self.n_queries, n_pt_b), -12.0, device=device))
                query_xyz_b.append(torch.zeros((self.n_queries, 3), device=device))
                aux_pt_masks_b.append([])
                continue

            v1_idx = torch.nonzero(m_v1_b, as_tuple=False).squeeze(-1)
            xyz_v1_t = v_xyz1[v1_idx].float()
            # Full 3D center-shifted coordinates keep understory saplings distinct from tall crowns above
            sh_xyz_t = xyz_v1_t + ctr_v1[v1_idx].clamp(-12.0, 12.0)
            seed_rel = self._isa_seed_fps_3d(sh_xyz_t, sal_v1[v1_idx] * tree_p_v1[v1_idx])
            seed_v1 = v1_idx[seed_rel]
            q_xyz = v_xyz1[seed_v1].float()
            mean_scene = xyz_v1_t.mean(dim=0, keepdim=True)
            q_pos = self.pos_mlp((q_xyz - mean_scene) / 25.0).unsqueeze(0)
            q = self.q_init(k1_all[seed_v1]).unsqueeze(0) + q_pos

            scale_kv = {}
            for s_id, (ks, xs, bs, tps, _) in scale_map.items():
                ms = (bs == b_i) & (tps > 0.22)
                if not ms.any():
                    ms = bs == b_i
                s_idx = torch.nonzero(ms, as_tuple=False).squeeze(-1)
                kv_f = ks[s_idx]
                kv_pos = self.pos_mlp((xs[s_idx].float() - mean_scene) / 25.0)
                g2l = torch.full((len(ks),), -1, device=device, dtype=torch.long)
                g2l[s_idx] = torch.arange(len(s_idx), device=device)
                scale_kv[s_id] = (kv_f, kv_pos, s_idx, g2l)

            pt_local_idx = torch.nonzero(m_pt_b, as_tuple=False).squeeze(-1)
            pt_tree_global = pt_local_idx[pt_tree_b]
            pt_emb_t = pt_mask_feat[pt_tree_global].float()

            aux_layers: list[torch.Tensor] = []
            prev_pt_logits: torch.Tensor | None = None
            for l_i, s_id in enumerate(self.scale_schedule):
                lyr = self.layers[l_i]
                kv_f, kv_pos, s_idx, g2l = scale_kv[s_id]
                _, _, _, _, inv_pt_s = scale_map[s_id]

                attn_mask = None
                if l_i > 0 and prev_pt_logits is not None and len(kv_f) > 8:
                    pt_to_local = g2l[inv_pt_s[pt_tree_global]]
                    ok_pt = pt_to_local >= 0
                    if ok_pt.any():
                        vox_gate = torch.full((self.n_queries, len(kv_f)), -1.0, device=device, dtype=torch.float32)
                        src_sig = torch.sigmoid(prev_pt_logits[:, ok_pt].float())
                        vox_gate.scatter_reduce_(1, pt_to_local[ok_pt].unsqueeze(0).expand(self.n_queries, -1), src_sig, reduce='amax', include_self=True)
                        disallowed = vox_gate < 0.28
                        all_bad = (~disallowed).sum(dim=1, keepdim=True) < 4
                        attn_mask = disallowed & (~all_bad)

                qn = lyr.norm_q1(q)
                k_in = (kv_f + kv_pos).unsqueeze(0)
                ca, _ = lyr.cross(
                    (qn + q_pos).float(), k_in.float(), kv_f.unsqueeze(0).float(),
                    attn_mask=attn_mask, need_weights=False,
                )
                q = q + ca
                qn2 = lyr.norm_q2(q)
                sa, _ = lyr.self_attn((qn2 + q_pos).float(), (qn2 + q_pos).float(), qn2.float(), need_weights=False)
                q = q + sa
                q = q + lyr.ffn(lyr.norm_q3(q))

                m_mask = lyr.mask_embed(q.squeeze(0)).float()
                cur_vox_logits = torch.matmul(m_mask.float(), kv_f.float().T) * d_scale
                p_to_l = g2l[inv_pt_s[pt_tree_global]]
                safe_p2l = p_to_l.clamp_min(0)
                pt_l_s = torch.where(p_to_l.unsqueeze(0) >= 0, cur_vox_logits[:, safe_p2l], cur_vox_logits.new_full((self.n_queries, len(pt_tree_global)), -12.0)).float()
                prev_pt_logits = pt_l_s.detach()
                full_aux = torch.full((self.n_queries, n_pt_b), -12.0, device=device, dtype=torch.float32)
                full_aux[:, pt_tree_b] = pt_l_s
                aux_layers.append(full_aux)

            q_fin = q.squeeze(0)
            m_fin = self.final_mask_embed(q_fin).float()
            pt_fin_tree = torch.matmul(m_fin.float(), pt_emb_t.float().T) * d_scale
            full_fin = torch.full((self.n_queries, n_pt_b), -12.0, device=device, dtype=torch.float32)
            full_fin[:, pt_tree_b] = pt_fin_tree.float()

            obj_logits_b.append(self.obj_head(q_fin).squeeze(-1).float())
            iou_preds_b.append(torch.sigmoid(self.iou_head(q_fin).squeeze(-1).float()))
            pt_masks_b.append(full_fin)
            query_xyz_b.append(q_xyz)
            aux_pt_masks_b.append(aux_layers)

        return {
            'obj_logits': obj_logits_b,
            'iou_scores': iou_preds_b,
            'pt_mask_logits': pt_masks_b,
            'aux_pt_mask_logits': aux_pt_masks_b,
            'query_xyz': query_xyz_b,
            'seed_logit_v1': self.seed_v1_head(d1).squeeze(-1),
            'center_off_v1': ctr_v1,
            'inv_pt_v1': inv_pt_v1,
        }


class CliffAdapterV14(nn.Module):
    """Lightweight (< 2.5 MB) decoupled prompted steep-cliff residual adapter over frozen `SylvaOmni-v2` features."""

    def __init__(self, in_hidden_dim: int = 128, d1_dim: int = 64, pt_in_dim: int = 31):
        super().__init__()
        tot_in = in_hidden_dim + d1_dim + pt_in_dim + 6  # +6 multiscale base_geo summary
        self.proj = nn.Sequential(
            nn.Linear(tot_in, 192), nn.LayerNorm(192), nn.GELU(),
            nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.res = nn.Sequential(
            nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 128),
        )
        self.inst_delta = nn.Linear(128, 1)
        self.wood_delta = nn.Linear(128, 1)
        self.stem_delta = nn.Linear(128, 3)
        self.base_delta = nn.Linear(128, 3)
        self.apex_delta = nn.Linear(128, 4)
        self.height_res_scale = nn.Linear(128, 1)

    def forward(
        self,
        *,
        pt_hidden_128: torch.Tensor,
        d1_pt: torch.Tensor,
        pt_in: torch.Tensor,
        geo_fine6: torch.Tensor,
        base_out: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        z = self.proj(torch.cat((pt_hidden_128.float(), d1_pt.float(), pt_in.float(), geo_fine6.float()), dim=-1))
        z = z + self.res(z)

        st_d = self.stem_delta(z)
        bs_d = self.base_delta(z)
        ap_d = self.apex_delta(z)
        stem_xy = base_out['stem_xy'].float() + st_d[:, :2]
        base_xy = base_out['base_xy'].float() + bs_d[:, :2]
        apex_xyz = base_out['apex_xyz'].float() + ap_d[:, :3]
        sig_stem = (base_out['sigma_stem'].float() * torch.exp(torch.clamp(st_d[:, 2], -2.0, 2.0))).clamp(0.05, 8.0)
        sig_base = (base_out['sigma_base'].float() * torch.exp(torch.clamp(bs_d[:, 2], -2.0, 2.0))).clamp(0.08, 10.0)
        sig_apex = (base_out['sigma_apex'].float() * torch.exp(torch.clamp(ap_d[:, 3], -2.0, 2.0))).clamp(0.08, 10.0)
        return {
            'inst_logit': base_out['inst_logit'].float() + self.inst_delta(z).squeeze(-1),
            'wood_logit_delta': self.wood_delta(z).squeeze(-1),
            'stem_xy': stem_xy,
            'sigma_stem': sig_stem,
            'base_xy': base_xy,
            'sigma_base': sig_base,
            'apex_xyz': apex_xyz,
            'sigma_apex': sig_apex,
            'height_res_bias_m': self.height_res_scale(z).squeeze(-1),
        }


class SylvaOmniFullV14(nn.Module):
    """~46M Flagship MIT Dual-Res 10-Class Forestry+Urban+Structure Foundation & 3D Panoptic Tree Network."""

    def __init__(self, v0: float = 0.05, n_blind_queries: int = 256, *, use_spconv: bool = True, patch_size: int = 1024):
        super().__init__()
        self.v0 = float(v0)
        self.use_spconv = bool(use_spconv and HAS_SPCONV)
        self.encoder = SylvaOmniEncoderV14(v0=v0, use_spconv=self.use_spconv, patch_size=patch_size)

        dec_p = (min(patch_size, 1024), min(patch_size, 1024), min(patch_size, 1024), min(patch_size, 1024))
        self.up3 = nn.Sequential(nn.Linear(512 + 256, 256), nn.LayerNorm(256), nn.GELU())
        self.dec3 = nn.ModuleList([OmniPTv3BlockV14(256, 16, dec_p[3], order_id=(2, 3)[i], use_spconv=self.use_spconv, indice_key='enc3') for i in range(2)])
        self.up2 = nn.Sequential(nn.Linear(256 + 128, 128), nn.LayerNorm(128), nn.GELU())
        self.dec2 = nn.ModuleList([OmniPTv3BlockV14(128, 8, dec_p[2], order_id=(1, 2)[i], use_spconv=self.use_spconv, indice_key='enc2') for i in range(2)])
        self.up1 = nn.Sequential(nn.Linear(128 + 64, 64), nn.LayerNorm(64), nn.GELU())
        self.dec1 = nn.ModuleList([OmniPTv3BlockV14(64, 4, dec_p[1], order_id=(0, 3)[i], use_spconv=self.use_spconv, indice_key='enc1') for i in range(2)])
        self.prompt_dec1 = PromptBridge(64)
        self.stem_coarse_head = nn.Linear(64, 2)

        self.up0 = nn.Sequential(nn.Linear(64 + 32, 64), nn.LayerNorm(64), nn.GELU())
        self.dec0 = nn.ModuleList([OmniPTv3BlockV14(64, 4, dec_p[0], order_id=(3, 1)[i], use_spconv=self.use_spconv, indice_key='enc0') for i in range(2)])
        if self.use_spconv:
            self.dec0_conv = _spconv.SubMConv3d(64, 64, kernel_size=3, padding=1, bias=True, indice_key='enc0')
        else:
            self.subm_dec0 = SubM3DConv(64)

        # Point head: d0(64) + d1(64) + fine_off(3) + pt_in(31) + geo_ms0(26) = 188
        self.pt_mlp = nn.Sequential(
            nn.Linear(188, 224), nn.LayerNorm(224), nn.GELU(),
            nn.Linear(224, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.sem10_head = nn.Linear(128, NUM_CLASSES_V14)
        self.inst_head = nn.Linear(128, 1)
        self.seed_pt_head = nn.Linear(128, 1)
        self.center_pt_head = nn.Linear(128, 3)
        self.stem_res_head = nn.Linear(128, 3)
        self.base_head = nn.Linear(128, 3)
        self.apex_head = nn.Linear(128, 4)
        self.emb16_head = nn.Linear(128, 16)
        self.inst_mask_feat = nn.Linear(128, 128)
        self.panoptic_decoder = PanopticTreeDecoderV14(n_queries=n_blind_queries, d_q=128)

    def _run_stage(self, blks: nn.ModuleList, feat: torch.Tensor, xyz: torch.Tensor, q: torch.Tensor, b: torch.Tensor, B: int, sp_m, nbr, sc) -> torch.Tensor:
        x = feat
        for blk in blks:
            x = self.encoder._run_blk(blk, x, xyz, q, b, B, sp_m, nbr, sc)
        return x

    def forward_batch(
        self,
        pts_list: list[torch.Tensor],
        phys_list: list[torch.Tensor],
        flags_list: list[torch.Tensor],
        apex_list: list[torch.Tensor],
        has_prompt_list: list[float] | torch.Tensor,
        *,
        gt_tree_pt: torch.Tensor | None = None,
        run_panoptic_decoder: bool = True,
        return_teacher_feats: bool = False,
        return_stage3_feats: bool = False,
    ) -> dict[str, Any]:
        enc = self.encoder.forward_hierarchy(pts_list, phys_list, flags_list, apex_list, has_prompt_list)
        B = enc['B']
        f0, v_xyz0, q0, b0, sp0, nbr0, sc0 = enc['s0']
        f1, v_xyz1, q1, b1, inv_0to1, sp1, nbr1, sc1 = enc['s1']
        f2, v_xyz2, q2, b2, inv_1to2, sp2, nbr2, sc2 = enc['s2']
        f3, v_xyz3, q3, b3, inv_2to3, p_tok3, sp3, nbr3, sc3 = enc['s3']
        f4, _, _, _, inv_3to4, _, _, _ = enc['s4']

        d3 = self._run_stage(self.dec3, self.up3(torch.cat((f4[inv_3to4], f3), dim=-1)), v_xyz3, q3, b3, B, sp3, nbr3, sc3)
        d2 = self._run_stage(self.dec2, self.up2(torch.cat((d3[inv_2to3], f2), dim=-1)), v_xyz2, q2, b2, B, sp2, nbr2, sc2)
        d1 = self._run_stage(self.dec1, self.up1(torch.cat((d2[inv_1to2], f1), dim=-1)), v_xyz1, q1, b1, B, sp1, nbr1, sc1)
        d1, _ = self.prompt_dec1(d1, v_xyz1, b1, enc['apex_b'], enc['hp_b'])
        stem_coarse_v1 = v_xyz1[:, :2] + self.stem_coarse_head(d1)

        d0 = self._run_stage(self.dec0, self.up0(torch.cat((d1[inv_0to1], f0), dim=-1)), v_xyz0, q0, b0, B, sp0, nbr0, sc0)
        if self.use_spconv:
            d0 = d0 + _run_spconv_subm_v14(self.dec0_conv, d0, sp0)
        else:
            d0 = self.subm_dec0(d0, nbr0)

        inv_pt = enc['inv_pt_v0']
        inv_pt_v1 = inv_0to1[inv_pt]
        fine_off = (enc['pts_raw'] - v_xyz0[inv_pt]) / self.v0
        geo_pt = enc['geo_ms0'][inv_pt]
        h = self.pt_mlp(torch.cat((d0[inv_pt], d1[inv_pt_v1], fine_off, enc['pt_in'], geo_pt), dim=-1))

        sem10_logits = self.sem10_head(h)
        st = self.stem_res_head(h)
        bs = self.base_head(h)
        apx = self.apex_head(h)
        stem_coarse_pt = stem_coarse_v1[inv_pt_v1]

        out: dict[str, Any] = {
            'sem10_logits': sem10_logits,
            'sem9_probs': sem10_logits_to_sem9_probs(sem10_logits),
            'inst_logit': self.inst_head(h).squeeze(-1),
            'seed_logit': self.seed_pt_head(h).squeeze(-1),
            'center_off_xyz': self.center_pt_head(h),
            'stem_coarse_xy': stem_coarse_pt,
            'stem_xy': stem_coarse_pt + st[:, :2],
            'sigma_stem': 0.06 + 5.94 * torch.sigmoid(st[:, 2]),
            'base_xy': enc['pts_raw'][:, :2] + bs[:, :2],
            'sigma_base': 0.10 + 7.90 * torch.sigmoid(bs[:, 2]),
            'apex_xyz': enc['pts_raw'] + apx[:, :3],
            'sigma_apex': 0.10 + 7.90 * torch.sigmoid(apx[:, 3]),
            'emb16': F.normalize(self.emb16_head(h).float(), p=2, dim=-1, eps=1e-6),
            'b_pt': enc['b_pt'],
            'pt_hidden_128': h,
            'd1_pt': d1[inv_pt_v1],
            'pt_in': enc['pt_in'],
            'geo_fine6_pt': geo_pt[:, 2:8],
        }

        if run_panoptic_decoder:
            sem_p = F.softmax(sem10_logits.float(), dim=-1)
            p_tree_pt = sem_p[:, 1] + sem_p[:, 2]
            out['panoptic'] = self.panoptic_decoder(
                d3=d3, v_xyz3=v_xyz3, b3=b3, inv_2to3=inv_2to3,
                d2=d2, v_xyz2=v_xyz2, b2=b2, inv_1to2=inv_1to2,
                d1=d1, v_xyz1=v_xyz1, b1=b1,
                inv_pt_v1=inv_pt_v1, pt_mask_feat=self.inst_mask_feat(h), b_pt=enc['b_pt'],
                p_tree_pt=p_tree_pt, gt_tree_pt=gt_tree_pt, B=B,
            )

        if return_teacher_feats:
            out['teacher_d2'] = d2
            out['teacher_d3'] = d3
            out['teacher_inv_pt_v2'] = inv_1to2[inv_pt_v1]
            out['teacher_inv_pt_v3'] = inv_2to3[inv_1to2[inv_pt_v1]]

        if return_stage3_feats:
            scene_mean = torch.zeros((B, f3.shape[1]), device=f3.device, dtype=torch.float32)
            cnt3 = torch.bincount(b3, minlength=B).float().clamp_min(1.0).unsqueeze(-1)
            scene_mean.index_add_(0, b3, f3.float())
            scene_mean = scene_mean / cnt3
            out['crop_feat_global'] = torch.cat((p_tok3.float(), scene_mean), dim=-1)
        return out


class SylvaOmniLiteV14(nn.Module):
    """~10M pure-PyTorch/ONNX opset-17 distilled 10-class + cliff-adapted student (zero spconv at runtime!)."""

    def __init__(self, v0: float = 0.05):
        super().__init__()
        self.v0 = float(v0)
        dims = (32, 64, 128, 256)
        heads = (2, 4, 8, 16)
        patches = (384, 384, 256, 192)
        depths = (2, 2, 2, 4)

        self.stem_in = nn.Sequential(nn.Linear(58, dims[0]), nn.LayerNorm(dims[0]), nn.GELU())
        self.subm_stem = SubM3DConv(dims[0], onnx_pure=True)
        self.enc0 = nn.ModuleList([OmniPTv3BlockV14(dims[0], heads[0], patches[0], order_id=i, use_spconv=False, onnx_pure=True) for i in range(depths[0])])
        self.down0 = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.LayerNorm(dims[1]), nn.GELU())
        self.enc1 = nn.ModuleList([OmniPTv3BlockV14(dims[1], heads[1], patches[1], order_id=i, use_spconv=False, onnx_pure=True) for i in range(depths[1])])
        self.down1 = nn.Sequential(nn.Linear(dims[1], dims[2]), nn.LayerNorm(dims[2]), nn.GELU())
        self.enc2 = nn.ModuleList([OmniPTv3BlockV14(dims[2], heads[2], patches[2], order_id=i, use_spconv=False, onnx_pure=True) for i in range(depths[2])])
        self.prompt2 = PromptBridge(dims[2])
        self.down2 = nn.Sequential(nn.Linear(dims[2], dims[3]), nn.LayerNorm(dims[3]), nn.GELU())
        self.enc3 = nn.ModuleList([OmniPTv3BlockV14(dims[3], heads[3], patches[3], order_id=i, use_spconv=False, onnx_pure=True) for i in range(depths[3])])
        self.prompt3 = PromptBridge(dims[3])

        self.up2 = nn.Sequential(nn.Linear(dims[3] + dims[2], dims[2]), nn.LayerNorm(dims[2]), nn.GELU())
        self.dec2 = OmniPTv3BlockV14(dims[2], heads[2], patches[2], order_id=1, use_spconv=False, onnx_pure=True)
        self.up1 = nn.Sequential(nn.Linear(dims[2] + dims[1], 64), nn.LayerNorm(64), nn.GELU())
        self.dec1 = OmniPTv3BlockV14(64, 4, patches[1], order_id=2, use_spconv=False, onnx_pure=True)
        self.prompt_dec1 = PromptBridge(64)
        self.stem_coarse_head = nn.Linear(64, 2)

        self.up0 = nn.Sequential(nn.Linear(64 + dims[0], 64), nn.LayerNorm(64), nn.GELU())
        self.dec0 = OmniPTv3BlockV14(64, 4, patches[0], order_id=3, use_spconv=False, onnx_pure=True)
        self.subm_dec0 = SubM3DConv(64, onnx_pure=True)

        self.pt_mlp = nn.Sequential(
            nn.Linear(188, 224), nn.LayerNorm(224), nn.GELU(),
            nn.Linear(224, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.sem10_head = nn.Linear(128, NUM_CLASSES_V14)
        self.inst_head = nn.Linear(128, 1)
        self.seed_pt_head = nn.Linear(128, 1)
        self.center_pt_head = nn.Linear(128, 3)
        self.stem_res_head = nn.Linear(128, 3)
        self.base_head = nn.Linear(128, 3)
        self.apex_head = nn.Linear(128, 4)
        self.emb16_head = nn.Linear(128, 16)

    def forward_batch(
        self,
        pts_list: list[torch.Tensor],
        phys_list: list[torch.Tensor],
        flags_list: list[torch.Tensor],
        apex_list: list[torch.Tensor],
        has_prompt_list: list[float] | torch.Tensor,
        *,
        fixed_zero_origin: bool = False,
    ) -> dict[str, Any]:
        B = len(pts_list)
        pts_raw, xyz_pos, pt_in, b_pt, apex_b, hp_b = build_point_features_v14(
            pts_list, phys_list, flags_list, apex_list, has_prompt_list, fixed_zero_origin=fixed_zero_origin,
        )
        q_pt = torch.floor(xyz_pos / self.v0).long()
        v_xyz0, v_in0, b0, q0, inv_pt_v0, cnt0, uniq0, geo0 = _voxel_pool_v14(pts_raw, pt_in, b_pt, q_pt, v_size_for_geo=self.v0)
        geo_ms0 = compute_multiscale_voxel_geo_v14(v_xyz0, b0, q0, geo0, v0=self.v0)
        nbr0 = _build_3x3x3_neighbors_v14(uniq0, b0, q0)
        sc0 = _make_sort_cache_v14(q0, b0)
        log_cnt = (torch.log1p(cnt0).unsqueeze(-1) / 4.0).clamp(0.0, 2.0)
        f0 = self.subm_stem(self.stem_in(torch.cat((v_in0, log_cnt, geo_ms0), dim=-1)), nbr0)
        for blk in self.enc0:
            f0 = blk(f0, v_xyz0, q0, b0, B, nbr_idx=nbr0, precomputed_sort=sc0[blk.order_id % 4])

        v_xyz1, f1, b1, q1, inv_0to1, _, uniq1, _ = _voxel_pool_v14(v_xyz0, self.down0(f0), b0, q0 // 2)
        nbr1 = _build_3x3x3_neighbors_v14(uniq1, b1, q1)
        sc1 = _make_sort_cache_v14(q1, b1)
        for blk in self.enc1:
            f1 = blk(f1, v_xyz1, q1, b1, B, nbr_idx=nbr1, precomputed_sort=sc1[blk.order_id % 4])

        v_xyz2, f2, b2, q2, inv_1to2, _, uniq2, _ = _voxel_pool_v14(v_xyz1, self.down1(f1), b1, q1 // 2)
        nbr2 = _build_3x3x3_neighbors_v14(uniq2, b2, q2)
        sc2 = _make_sort_cache_v14(q2, b2)
        for blk in self.enc2:
            f2 = blk(f2, v_xyz2, q2, b2, B, nbr_idx=nbr2, precomputed_sort=sc2[blk.order_id % 4])
        f2, _ = self.prompt2(f2, v_xyz2, b2, apex_b, hp_b)

        v_xyz3, f3, b3, q3, inv_2to3, _, uniq3, _ = _voxel_pool_v14(v_xyz2, self.down2(f2), b2, q2 // 2)
        nbr3 = _build_3x3x3_neighbors_v14(uniq3, b3, q3)
        sc3 = _make_sort_cache_v14(q3, b3)
        for blk in self.enc3:
            f3 = blk(f3, v_xyz3, q3, b3, B, nbr_idx=nbr3, precomputed_sort=sc3[blk.order_id % 4])
        f3, _ = self.prompt3(f3, v_xyz3, b3, apex_b, hp_b)

        d2 = self.dec2(self.up2(torch.cat((f3[inv_2to3], f2), dim=-1)), v_xyz2, q2, b2, B, nbr_idx=nbr2, precomputed_sort=sc2[1])
        d1 = self.dec1(self.up1(torch.cat((d2[inv_1to2], f1), dim=-1)), v_xyz1, q1, b1, B, nbr_idx=nbr1, precomputed_sort=sc1[2])
        d1, _ = self.prompt_dec1(d1, v_xyz1, b1, apex_b, hp_b)
        stem_coarse_v1 = v_xyz1[:, :2] + self.stem_coarse_head(d1)
        d0 = self.subm_dec0(self.dec0(self.up0(torch.cat((d1[inv_0to1], f0), dim=-1)), v_xyz0, q0, b0, B, nbr_idx=nbr0, precomputed_sort=sc0[3]), nbr0)

        inv_pt_v1 = inv_0to1[inv_pt_v0]
        inv_pt_v2 = inv_1to2[inv_pt_v1]
        inv_pt_v3 = inv_2to3[inv_pt_v2]
        geo_ms0_pt = geo_ms0[inv_pt_v0]
        fine_off = (pts_raw - v_xyz0[inv_pt_v0]) / self.v0
        h = self.pt_mlp(torch.cat((d0[inv_pt_v0], d1[inv_pt_v1], fine_off, pt_in, geo_ms0_pt), dim=-1))

        sem10_logits = self.sem10_head(h)
        st = self.stem_res_head(h)
        bs = self.base_head(h)
        apx = self.apex_head(h)
        stem_coarse_pt = stem_coarse_v1[inv_pt_v1]

        return {
            'sem10_logits': sem10_logits,
            'sem9_probs': sem10_logits_to_sem9_probs(sem10_logits),
            'inst_logit': self.inst_head(h).squeeze(-1),
            'seed_logit': self.seed_pt_head(h).squeeze(-1),
            'center_off_xyz': self.center_pt_head(h),
            'emb16': F.normalize(self.emb16_head(h).float(), p=2, dim=-1, eps=1e-6),
            'stem_xy': stem_coarse_pt + st[:, :2],
            'sigma_stem': 0.06 + 5.94 * torch.sigmoid(st[:, 2]),
            'base_xy': pts_raw[:, :2] + bs[:, :2],
            'sigma_base': 0.10 + 7.90 * torch.sigmoid(bs[:, 2]),
            'apex_xyz': pts_raw + apx[:, :3],
            'sigma_apex': 0.10 + 7.90 * torch.sigmoid(apx[:, 3]),
            'pt_hidden_128': h,
            'student_d2': d2,
            'student_inv_pt_v2': inv_pt_v2,
            'student_f3': f3,
            'student_inv_pt_v3': inv_pt_v3,
            'pt_in': pt_in,
            'geo_ms0_pt': geo_ms0_pt,
        }


class SylvaOmniLiteOnnxWrapperV14(nn.Module):
    """Static-op ONNX opset-17 exportable forward for `SylvaOmniLiteV14`."""

    def __init__(self, core: SylvaOmniLiteV14):
        super().__init__()
        self.core = core
        self.v0 = float(core.v0)

    def _pool_octants(self, feat_in: torch.Tensor, oct_children: torch.Tensor, cnt_dst: torch.Tensor) -> torch.Tensor:
        f_pad = torch.cat((feat_in, torch.zeros_like(feat_in[:1])), dim=0)
        return f_pad[oct_children].sum(dim=1) / cnt_dst.unsqueeze(-1)

    def _run_stage(self, blks, feat, nbr27, nbr7, perm, inv_perm, px_rel, attn_bias, valid_flat):
        x = feat
        for i, blk in enumerate(blks):
            x = blk.forward_patched_onnx(x, (nbr27, nbr7), perm[i], inv_perm[i], px_rel[i], attn_bias[i], valid_flat[i])
        return x

    def forward(
        self,
        pt_in: torch.Tensor, v_in0: torch.Tensor, pts_raw: torch.Tensor,
        apex_xyz: torch.Tensor, has_prompt: torch.Tensor,
        geo_ms0: torch.Tensor, log_cnt0: torch.Tensor, inv_pt_v0: torch.Tensor,
        v_xyz0: torch.Tensor, v_xyz1: torch.Tensor, v_xyz2: torch.Tensor, v_xyz3: torch.Tensor,
        inv_0to1: torch.Tensor, oct_0to1: torch.Tensor, cnt1: torch.Tensor,
        inv_1to2: torch.Tensor, oct_1to2: torch.Tensor, cnt2: torch.Tensor,
        inv_2to3: torch.Tensor, oct_2to3: torch.Tensor, cnt3: torch.Tensor,
        nbr27_0: torch.Tensor, nbr7_0: torch.Tensor, nbr27_1: torch.Tensor, nbr7_1: torch.Tensor,
        nbr27_2: torch.Tensor, nbr7_2: torch.Tensor, nbr27_3: torch.Tensor, nbr7_3: torch.Tensor,
        e0_perm: torch.Tensor, e0_inv: torch.Tensor, e0_px: torch.Tensor, e0_bias: torch.Tensor, e0_vflat: torch.Tensor,
        e1_perm: torch.Tensor, e1_inv: torch.Tensor, e1_px: torch.Tensor, e1_bias: torch.Tensor, e1_vflat: torch.Tensor,
        e2_perm: torch.Tensor, e2_inv: torch.Tensor, e2_px: torch.Tensor, e2_bias: torch.Tensor, e2_vflat: torch.Tensor,
        e3_perm: torch.Tensor, e3_inv: torch.Tensor, e3_px: torch.Tensor, e3_bias: torch.Tensor, e3_vflat: torch.Tensor,
        d_perm2: torch.Tensor, d_inv2: torch.Tensor, d_px2: torch.Tensor, d_bias2: torch.Tensor, d_vf2: torch.Tensor,
        d_perm1: torch.Tensor, d_inv1: torch.Tensor, d_px1: torch.Tensor, d_bias1: torch.Tensor, d_vf1: torch.Tensor,
        d_perm0: torch.Tensor, d_inv0: torch.Tensor, d_px0: torch.Tensor, d_bias0: torch.Tensor, d_vf0: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        c = self.core
        f0 = c.subm_stem(c.stem_in(torch.cat((v_in0, log_cnt0, geo_ms0), dim=-1)), (nbr27_0, nbr7_0))
        f0 = self._run_stage(c.enc0, f0, nbr27_0, nbr7_0, e0_perm, e0_inv, e0_px, e0_bias, e0_vflat)
        f1 = self._run_stage(c.enc1, self._pool_octants(c.down0(f0), oct_0to1, cnt1), nbr27_1, nbr7_1, e1_perm, e1_inv, e1_px, e1_bias, e1_vflat)
        f2 = self._run_stage(c.enc2, self._pool_octants(c.down1(f1), oct_1to2, cnt2), nbr27_2, nbr7_2, e2_perm, e2_inv, e2_px, e2_bias, e2_vflat)
        f2, _ = c.prompt2.forward_single_onnx(f2, v_xyz2, apex_xyz, has_prompt)
        f3 = self._run_stage(c.enc3, self._pool_octants(c.down2(f2), oct_2to3, cnt3), nbr27_3, nbr7_3, e3_perm, e3_inv, e3_px, e3_bias, e3_vflat)
        f3, _ = c.prompt3.forward_single_onnx(f3, v_xyz3, apex_xyz, has_prompt)

        d2 = c.dec2.forward_patched_onnx(c.up2(torch.cat((f3[inv_2to3], f2), dim=-1)), (nbr27_2, nbr7_2), d_perm2, d_inv2, d_px2, d_bias2, d_vf2)
        d1 = c.dec1.forward_patched_onnx(c.up1(torch.cat((d2[inv_1to2], f1), dim=-1)), (nbr27_1, nbr7_1), d_perm1, d_inv1, d_px1, d_bias1, d_vf1)
        d1, _ = c.prompt_dec1.forward_single_onnx(d1, v_xyz1, apex_xyz, has_prompt)
        stem_coarse_v1 = v_xyz1[:, :2] + c.stem_coarse_head(d1)
        d0 = c.subm_dec0(c.dec0.forward_patched_onnx(c.up0(torch.cat((d1[inv_0to1], f0), dim=-1)), (nbr27_0, nbr7_0), d_perm0, d_inv0, d_px0, d_bias0, d_vf0), (nbr27_0, nbr7_0))

        inv_pt_v1 = inv_0to1[inv_pt_v0]
        fine_off = (pts_raw - v_xyz0[inv_pt_v0]) / self.v0
        h = c.pt_mlp(torch.cat((d0[inv_pt_v0], d1[inv_pt_v1], fine_off, pt_in, geo_ms0[inv_pt_v0]), dim=-1))

        sem10_logits = c.sem10_head(h)
        st = c.stem_res_head(h)
        bs = c.base_head(h)
        apx = c.apex_head(h)
        return (
            sem10_logits,
            c.inst_head(h).squeeze(-1),
            c.seed_pt_head(h).squeeze(-1),
            c.center_pt_head(h),
            F.normalize(c.emb16_head(h).float(), p=2, dim=-1, eps=1e-6),
            stem_coarse_v1[inv_pt_v1] + st[:, :2],
            0.06 + 5.94 * torch.sigmoid(st[:, 2]),
            pts_raw[:, :2] + bs[:, :2],
            0.10 + 7.90 * torch.sigmoid(bs[:, 2]),
            pts_raw + apx[:, :3],
            0.10 + 7.90 * torch.sigmoid(apx[:, 3]),
        )


def build_onnx_static_inputs_v14(
    pts_t: torch.Tensor,
    phys_t: torch.Tensor,
    flags_t: torch.Tensor,
    apex_t: torch.Tensor,
    has_prompt: float,
    v0: float = 0.05,
) -> tuple:
    """Compute pre-sorted 12-bit 4-curve hierarchical inputs for `SylvaOmniLiteOnnxWrapperV14`."""
    with torch.no_grad():
        pts_raw, xyz_pos, pt_in, b_pt, _, _ = build_point_features_v14(
            [pts_t], [phys_t], [flags_t], [apex_t], [has_prompt], fixed_zero_origin=True,
        )
        q_pt = torch.floor(xyz_pos / v0).long()
        v_xyz0, v_in0, b0, q0, inv_pt_v0, cnt0, uniq0, geo0 = _voxel_pool_v14(pts_raw, pt_in, b_pt, q_pt, v_size_for_geo=v0)
        geo_ms0 = compute_multiscale_voxel_geo_v14(v_xyz0, b0, q0, geo0, v0=v0)
        nbr27_0, nbr7_0 = _build_3x3x3_neighbors_v14(uniq0, b0, q0)
        log_cnt0 = (torch.log1p(cnt0).unsqueeze(-1) / 4.0).clamp(0.0, 2.0)

        def _build_oct(q_src, inv_dst, m_src, m_dst):
            oct_id = ((q_src[:, 0] & 1) << 2) | ((q_src[:, 1] & 1) << 1) | (q_src[:, 2] & 1)
            tbl = torch.full((m_dst, 8), m_src, device=q_src.device, dtype=torch.long)
            tbl[inv_dst, oct_id] = torch.arange(m_src, device=q_src.device, dtype=torch.long)
            return tbl

        dummy = torch.zeros((len(v_xyz0), 1), device=pts_t.device)
        v_xyz1, _, b1, q1, inv_0to1, cnt1, uniq1, _ = _voxel_pool_v14(v_xyz0, dummy, b0, q0 // 2)
        oct_0to1 = _build_oct(q0, inv_0to1, len(v_xyz0), len(v_xyz1))
        nbr27_1, nbr7_1 = _build_3x3x3_neighbors_v14(uniq1, b1, q1)

        v_xyz2, _, b2, q2, inv_1to2, cnt2, uniq2, _ = _voxel_pool_v14(v_xyz1, dummy[:len(v_xyz1)], b1, q1 // 2)
        oct_1to2 = _build_oct(q1, inv_1to2, len(v_xyz1), len(v_xyz2))
        nbr27_2, nbr7_2 = _build_3x3x3_neighbors_v14(uniq2, b2, q2)

        v_xyz3, _, b3, q3, inv_2to3, cnt3, uniq3, _ = _voxel_pool_v14(v_xyz2, dummy[:len(v_xyz2)], b2, q2 // 2)
        oct_2to3 = _build_oct(q2, inv_2to3, len(v_xyz2), len(v_xyz3))
        nbr27_3, nbr7_3 = _build_3x3x3_neighbors_v14(uniq3, b3, q3)

        def _blk_geom(xyz_s, q_s, oid, P):
            M = len(q_s)
            code = _encode_curve_3d_v14(q_s, oid)
            perm = torch.argsort(code)
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(M, device=perm.device)
            xs = xyz_s[perm]
            n_pad = (-M) % P
            Np = (M + n_pad) // P
            xs_pad = torch.cat((xs, torch.zeros((n_pad, 3), device=xs.device, dtype=xs.dtype)), dim=0) if n_pad > 0 else xs
            px = xs_pad.view(Np, P, 3)
            pm = torch.ones((Np * P,), device=xs.device, dtype=torch.bool)
            if n_pad > 0:
                pm[M:] = False
            pm2 = pm.view(Np, P)
            pm_cnt = pm2.sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
            px_mean = (px * pm2.unsqueeze(-1).float()).sum(dim=1, keepdim=True) / pm_cnt
            px_rel = ((px - px_mean) * pm2.unsqueeze(-1).float()).float()
            bias = torch.where(pm2, torch.zeros_like(pm2, dtype=torch.float32), torch.full_like(pm2, -1e4, dtype=torch.float32)).view(Np, 1, 1, P)
            vflat = torch.where(pm, torch.arange(Np * P, device=xs.device, dtype=torch.long), torch.full((Np * P,), M, device=xs.device, dtype=torch.long))
            return perm, inv, px_rel, bias, vflat

        def _stage(xyz_s, q_s, depths, P):
            ps, invs, pxs, bs, vfs = [], [], [], [], []
            for oid in range(depths):
                p, ip, px, b, vf = _blk_geom(xyz_s, q_s, oid, P)
                ps.append(p); invs.append(ip); pxs.append(px); bs.append(b); vfs.append(vf)
            return torch.stack(ps), torch.stack(invs), torch.stack(pxs), torch.stack(bs), torch.stack(vfs)

        e0 = _stage(v_xyz0, q0, 2, 384)
        e1 = _stage(v_xyz1, q1, 2, 384)
        e2 = _stage(v_xyz2, q2, 2, 256)
        e3 = _stage(v_xyz3, q3, 4, 192)
        d2 = _blk_geom(v_xyz2, q2, 1, 256)
        d1 = _blk_geom(v_xyz1, q1, 2, 384)
        d0 = _blk_geom(v_xyz0, q0, 3, 384)

        return (
            pt_in, v_in0, pts_raw, apex_t.float(), torch.tensor([has_prompt], dtype=torch.float32, device=pts_t.device),
            geo_ms0, log_cnt0, inv_pt_v0,
            v_xyz0, v_xyz1, v_xyz2, v_xyz3,
            inv_0to1, oct_0to1, cnt1, inv_1to2, oct_1to2, cnt2, inv_2to3, oct_2to3, cnt3,
            nbr27_0, nbr7_0, nbr27_1, nbr7_1, nbr27_2, nbr7_2, nbr27_3, nbr7_3,
            *e0, *e1, *e2, *e3, *d2, *d1, *d0,
        )


def onnx_io_names_v14() -> tuple[list[str], list[str], dict]:
    in_names = [
        'pt_in', 'v_in0', 'pts_raw', 'apex_xyz', 'has_prompt',
        'geo_ms0', 'log_cnt0', 'inv_pt_v0',
        'v_xyz0', 'v_xyz1', 'v_xyz2', 'v_xyz3',
        'inv_0to1', 'oct_0to1', 'cnt1', 'inv_1to2', 'oct_1to2', 'cnt2', 'inv_2to3', 'oct_2to3', 'cnt3',
        'nbr27_0', 'nbr7_0', 'nbr27_1', 'nbr7_1', 'nbr27_2', 'nbr7_2', 'nbr27_3', 'nbr7_3',
        'e0_perm', 'e0_inv', 'e0_px', 'e0_bias', 'e0_vflat',
        'e1_perm', 'e1_inv', 'e1_px', 'e1_bias', 'e1_vflat',
        'e2_perm', 'e2_inv', 'e2_px', 'e2_bias', 'e2_vflat',
        'e3_perm', 'e3_inv', 'e3_px', 'e3_bias', 'e3_vflat',
        'd_perm2', 'd_inv2', 'd_px2', 'd_bias2', 'd_vf2',
        'd_perm1', 'd_inv1', 'd_px1', 'd_bias1', 'd_vf1',
        'd_perm0', 'd_inv0', 'd_px0', 'd_bias0', 'd_vf0',
    ]
    out_names = [
        'sem10_logits', 'inst_logit', 'seed_logit', 'center_off_xyz', 'emb16',
        'stem_xy', 'sigma_stem', 'base_xy', 'sigma_base', 'apex_out', 'sigma_apex',
    ]
    dyn = {
        'pt_in': {0: 'N'}, 'pts_raw': {0: 'N'}, 'inv_pt_v0': {0: 'N'},
        'v_in0': {0: 'M0'}, 'geo_ms0': {0: 'M0'}, 'log_cnt0': {0: 'M0'}, 'v_xyz0': {0: 'M0'}, 'inv_0to1': {0: 'M0'},
        'nbr27_0': {0: 'M0'}, 'nbr7_0': {0: 'M0'},
        'oct_0to1': {0: 'M1'}, 'cnt1': {0: 'M1'}, 'v_xyz1': {0: 'M1'}, 'inv_1to2': {0: 'M1'}, 'nbr27_1': {0: 'M1'}, 'nbr7_1': {0: 'M1'},
        'oct_1to2': {0: 'M2'}, 'cnt2': {0: 'M2'}, 'v_xyz2': {0: 'M2'}, 'inv_2to3': {0: 'M2'}, 'nbr27_2': {0: 'M2'}, 'nbr7_2': {0: 'M2'},
        'oct_2to3': {0: 'M3'}, 'cnt3': {0: 'M3'}, 'v_xyz3': {0: 'M3'}, 'nbr27_3': {0: 'M3'}, 'nbr7_3': {0: 'M3'},
        'e0_perm': {1: 'M0'}, 'e0_inv': {1: 'M0'}, 'e0_px': {1: 'Np0'}, 'e0_bias': {1: 'Np0'}, 'e0_vflat': {1: 'Nf0'},
        'e1_perm': {1: 'M1'}, 'e1_inv': {1: 'M1'}, 'e1_px': {1: 'Np1'}, 'e1_bias': {1: 'Np1'}, 'e1_vflat': {1: 'Nf1'},
        'e2_perm': {1: 'M2'}, 'e2_inv': {1: 'M2'}, 'e2_px': {1: 'Np2'}, 'e2_bias': {1: 'Np2'}, 'e2_vflat': {1: 'Nf2'},
        'e3_perm': {1: 'M3'}, 'e3_inv': {1: 'M3'}, 'e3_px': {1: 'Np3'}, 'e3_bias': {1: 'Np3'}, 'e3_vflat': {1: 'Nf3'},
        'd_perm2': {0: 'M2'}, 'd_inv2': {0: 'M2'}, 'd_px2': {0: 'Np2'}, 'd_bias2': {0: 'Np2'}, 'd_vf2': {0: 'Nf2'},
        'd_perm1': {0: 'M1'}, 'd_inv1': {0: 'M1'}, 'd_px1': {0: 'Np1'}, 'd_bias1': {0: 'Np1'}, 'd_vf1': {0: 'Nf1'},
        'd_perm0': {0: 'M0'}, 'd_inv0': {0: 'M0'}, 'd_px0': {0: 'Np0'}, 'd_bias0': {0: 'Np0'}, 'd_vf0': {0: 'Nf0'},
        **{k: {0: 'N'} for k in out_names},
    }
    return in_names, out_names, dyn


def transfer_mit_ptv3_weights_v14(
    model: SylvaOmniEncoderV14 | SylvaOmniFullV14,
    state_dict_raw: dict[str, torch.Tensor],
) -> tuple[dict[str, Any], list[str]]:
    """Map MIT Pointcept/PTv3 weights across `enc0..enc4` & `dec0..dec3` (`>= 98%` backbone transfer)."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict_raw.items():
        nk = k
        changed = True
        while changed:
            changed = False
            for pfx in ('module.', 'backbone.', 'model.'):
                if nk.startswith(pfx):
                    nk = nk[len(pfx):]
                    changed = True
        cleaned[nk] = v

    target_sd = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    sample_pairs: list[str] = []

    def _try_match(tk: str, ck_cands: tuple[str, ...]) -> bool:
        tv = target_sd[tk]
        for ck in ck_cands:
            if ck in cleaned and tuple(cleaned[ck].shape) == tuple(tv.shape):
                matched[tk] = cleaned[ck].clone()
                if len(sample_pairs) < 36:
                    sample_pairs.append(f'{ck} -> {tk}')
                return True
        return False

    for tk in target_sd:
        pfx = 'encoder.' if isinstance(model, SylvaOmniFullV14) and tk.startswith('encoder.') else ''
        sk = tk[len(pfx):]
        parts = sk.split('.')
        if len(parts) == 3 and parts[0].startswith('down') and parts[1] == '0':
            s_idx = int(parts[0][4:])
            _try_match(tk, (f'enc.enc{s_idx + 1}.down.proj.{parts[2]}', f'enc{s_idx + 1}.down.proj.{parts[2]}'))
            continue
        if len(parts) >= 4 and parts[0].startswith('enc'):
            stage, blk_idx, rest = parts[0], parts[1], '.'.join(parts[2:])
            _try_match(tk, (f'enc.{stage}.block{blk_idx}.{rest}', f'{stage}.block{blk_idx}.{rest}'))
            continue
        if isinstance(model, SylvaOmniFullV14) and len(parts) >= 4 and parts[0].startswith('dec') and not parts[0].endswith('_conv'):
            stage, blk_idx, rest = parts[0], parts[1], '.'.join(parts[2:])
            _try_match(tk, (f'dec.{stage}.block{blk_idx}.{rest}', f'{stage}.block{blk_idx}.{rest}'))

    if matched:
        model.load_state_dict(matched, strict=False)
    matched_params = sum(int(v.numel()) for v in matched.values())
    total_backbone = sum(
        int(v.numel()) for k, v in target_sd.items()
        if k.startswith(('encoder.', 'enc', 'down', 'dec'))
        and 'prompt' not in k and 'panoptic' not in k and 'stem_' not in k
    )
    return {
        'matched_tensors': len(matched),
        'matched_params': matched_params,
        'target_backbone_params': total_backbone,
        'transfer_fraction': round(float(matched_params) / max(float(total_backbone), 1.0), 4),
        'sample_matched_keys': sample_pairs,
    }, list(matched.keys())
