"""Phase 8 (`v12`) 100% MIT Commercial-Safe `SylvaPTv3` Hierarchical Forestry Foundation Architecture.

Contains:
- `SylvaPTv3Encoder` (5-stage 45M MIT `Pointcept/PointTransformerV3`-aligned backbone + Utonia unified metric grid + 38-ch LiDAR physics stem)
- `BlindTreeMaskDecoder` (ISA/FPS-seeded 3D query mask decoder for blind plot-level individual tree segmentation)
- `SylvaPTv3Full` (45M flagship encoder + multi-scale PromptBridge UNet decoder + semantic/prompted/offset + blind mask heads)
- `SylvaPTv3Lite` (6M ONNX-opset-17 clean student trained via Plato's-Key Orthogonal Procrustes distillation, sharing pure tensor ops for bit-accurate ONNX Runtime CPU/GPU execution)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

_OFFSETS_27_CPU = torch.tensor(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=torch.long,
)
_AXIAL_7_CPU = torch.tensor([13, 4, 22, 10, 16, 12, 14], dtype=torch.long)
_AXIAL_REV_7 = (0, 2, 1, 4, 3, 6, 5)


@torch.no_grad()
def _morton_3d(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor, order_id: int = 0) -> torch.Tensor:
    c = (
        ix.clamp(0, 1023).long(),
        iy.clamp(0, 1023).long(),
        iz.clamp(0, 1023).long(),
    )
    perms = ((0, 1, 2), (1, 0, 2), (2, 0, 1), (1, 2, 0))
    px, py, pz = perms[order_id % 4]
    x, y, z = c[px], c[py], c[pz]

    def _split(v: torch.Tensor) -> torch.Tensor:
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    return _split(x) | (_split(y) << 1) | (_split(z) << 2)


def _build_3x3x3_neighbors(uniq_keys: torch.Tensor, b_idx: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M = len(uniq_keys)
    if M == 0:
        return (
            torch.empty((0, 27), device=q.device, dtype=torch.long),
            torch.empty((0, 7), device=q.device, dtype=torch.long),
        )
    offs = _OFFSETS_27_CPU.to(q.device)
    qn = q[:, None, :] + offs[None, :, :]
    in_b = (qn >= 0).all(dim=-1) & (qn <= 1020).all(dim=-1)
    qc = qn.clamp(0, 1020)
    q_keys = (b_idx[:, None].long() << 36) | (qc[:, :, 0] << 24) | (qc[:, :, 1] << 12) | qc[:, :, 2]
    pos = torch.clamp(torch.searchsorted(uniq_keys, q_keys.reshape(-1)), 0, M - 1).view(M, 27)
    valid = in_b & (uniq_keys[pos] == q_keys)
    nbr27 = torch.where(valid, pos, M)
    nbr7 = nbr27[:, _AXIAL_7_CPU.to(q.device)].contiguous()
    return nbr27, nbr7


@torch.no_grad()
def _eigh_3x3_symmetric(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized 5-sweep Jacobi eigensolver for (M, 3, 3) fp32 matrices."""
    M = mat.shape[0]
    device = mat.device
    if M == 0:
        return (
            torch.empty((0, 3), device=device, dtype=torch.float32),
            torch.empty((0, 3, 3), device=device, dtype=torch.float32),
        )
    a = 0.5 * (mat.float() + mat.float().transpose(-1, -2))
    v = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).expand(M, 3, 3).clone()
    for _ in range(5):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[:, p, q]
            app = a[:, p, p]
            aqq = a[:, q, q]
            active = apq.abs() > 1e-12
            safe_apq = torch.where(active, apq, torch.ones_like(apq))
            tau = (aqq - app) / (2.0 * safe_apq)
            sgn = torch.where(tau >= 0.0, torch.ones_like(tau), -torch.ones_like(tau))
            t = torch.where(active, sgn / (tau.abs() + torch.sqrt(1.0 + tau * tau)), torch.zeros_like(tau))
            c = torch.rsqrt(1.0 + t * t)
            s = t * c
            r = 3 - p - q
            apr = a[:, p, r].clone()
            aqr = a[:, q, r].clone()
            a[:, p, p] = app - t * apq
            a[:, q, q] = aqq + t * apq
            a[:, p, q] = 0.0
            a[:, q, p] = 0.0
            new_pr = c * apr - s * aqr
            new_qr = s * apr + c * aqr
            a[:, p, r] = new_pr
            a[:, r, p] = new_pr
            a[:, q, r] = new_qr
            a[:, r, q] = new_qr
            vp = v[:, :, p].clone()
            vq = v[:, :, q].clone()
            v[:, :, p] = c.unsqueeze(-1) * vp - s.unsqueeze(-1) * vq
            v[:, :, q] = s.unsqueeze(-1) * vp + c.unsqueeze(-1) * vq
    evals = torch.diagonal(a, dim1=-2, dim2=-1)
    order = torch.argsort(evals, dim=-1)
    evals = torch.gather(evals, 1, order)
    evecs = torch.gather(v, 2, order.unsqueeze(1).expand(-1, 3, -1))
    return evals, evecs


def _voxel_pool(
    xyz: torch.Tensor,
    feat: torch.Tensor,
    b_idx: torch.Tensor,
    q_coords: torch.Tensor,
    *,
    v_size_for_geo: float | None = None,
):
    q = q_coords.clamp(0, 1020)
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
def _compute_multiscale_agl_and_slope(pts: torch.Tensor, cell: float = 3.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slope-invariant local min-Z terrain AGL & gradient without LAS cls==2 leakage."""
    device = pts.device
    if len(pts) == 0:
        z = torch.zeros((0, 1), device=device, dtype=torch.float32)
        return z, z, torch.zeros((0, 2), device=device, dtype=torch.float32)

    xy = pts[:, :2].float()
    z = pts[:, 2].float()
    xy0 = xy.min(dim=0).values
    gx = torch.floor((xy[:, 0] - xy0[0]) / cell).long().clamp(0, 94)
    gy = torch.floor((xy[:, 1] - xy0[1]) / cell).long().clamp(0, 94)
    nx = max(int(gx.max().item()) + 2, 4)
    ny = max(int(gy.max().item()) + 2, 4)
    lin = gx * ny + gy
    n_cells = nx * ny

    z_fill = float(z.max().item()) + 10.0
    gmin = torch.full((n_cells,), z_fill, device=device, dtype=torch.float32)
    gmin.scatter_reduce_(0, lin, z, reduce='amin', include_self=True)
    cnt = torch.bincount(lin, minlength=n_cells)
    has = (cnt > 0).view(1, 1, nx, ny).float()
    g2d = torch.where(cnt > 0, gmin, torch.zeros_like(gmin)).view(1, 1, nx, ny)

    valid_min = torch.where(cnt > 0, gmin, torch.full_like(gmin, 1e6)).view(1, 1, nx, ny)
    min_3x3 = -F.max_pool2d(-valid_min, kernel_size=3, stride=1, padding=1)
    sum_3x3 = F.avg_pool2d(g2d, kernel_size=3, stride=1, padding=1) * 9.0
    cnt_3x3 = F.avg_pool2d(has, kernel_size=3, stride=1, padding=1) * 9.0
    mean_3x3 = torch.where(cnt_3x3 > 0.5, sum_3x3 / cnt_3x3.clamp_min(1.0), torch.full_like(g2d, float(z.min().item())))
    z_g2d = torch.where(
        min_3x3 < 1e5,
        0.70 * torch.where(valid_min < 1e5, torch.minimum(valid_min, mean_3x3), min_3x3) + 0.30 * mean_3x3,
        mean_3x3,
    )

    pad = F.pad(z_g2d, (1, 1, 1, 1), mode='replicate').squeeze(0).squeeze(0)
    dz_dx = ((pad[2:, 1:-1] - pad[:-2, 1:-1]) / (2.0 * cell)).clamp(-1.8, 1.8)
    dz_dy = ((pad[1:-1, 2:] - pad[1:-1, :-2]) / (2.0 * cell)).clamp(-1.8, 1.8)

    z_g_pt = z_g2d.view(-1)[lin]
    xc = xy0[0] + (gx.float() + 0.5) * cell
    yc = xy0[1] + (gy.float() + 0.5) * cell
    dx_pt = (xy[:, 0] - xc).clamp(-cell, cell)
    dy_pt = (xy[:, 1] - yc).clamp(-cell, cell)
    dz_dx_pt = dz_dx.reshape(-1)[lin]
    dz_dy_pt = dz_dy.reshape(-1)[lin]
    z_surf_pt = z_g_pt + dz_dx_pt * dx_pt + dz_dy_pt * dy_pt

    agl = (z - z_surf_pt).unsqueeze(-1)
    z_agl = (agl / 50.0).clamp(0.0, 2.5)
    z_agl_low = (agl / 6.0).clamp(0.0, 1.0)
    grad_xy = torch.stack((dz_dx_pt, dz_dy_pt), dim=-1)
    return z_agl, z_agl_low, grad_xy


def build_point_features_v12(
    pts_list: list[torch.Tensor],
    phys_list: list[torch.Tensor],
    flags_list: list[torch.Tensor],
    apex_list: list[torch.Tensor],
    has_prompt_list: list[float] | torch.Tensor,
    *,
    fixed_zero_origin: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct exact 29-ch metric forestry point features (+1 count +8 geo = 38-ch encoder stem)."""
    device = pts_list[0].device
    pt_in_l, xyz_norm_l, b_l = [], [], []
    for b in range(len(pts_list)):
        pts = pts_list[b].float()
        phys = phys_list[b].float()
        if phys.shape[1] < 7:
            pad_p = torch.zeros((len(pts), 7 - phys.shape[1]), device=device, dtype=torch.float32)
            phys = torch.cat((phys, pad_p), dim=-1)
        elif phys.shape[1] > 7:
            phys = phys[:, :7]
        flg = flags_list[b].float().unsqueeze(0).expand(len(pts), -1)[:, :2]
        apx = apex_list[b].float()
        hp = float(has_prompt_list[b])

        xyz_c = (pts - pts.mean(dim=0, keepdim=True)) / 20.0
        z_min = pts[:, 2:3].min()
        z_span = (pts[:, 2:3].max() - z_min).clamp_min(2.0)
        z_rel = ((pts[:, 2:3] - z_min) / z_span).clamp(0.0, 1.0)
        z_norm = ((pts[:, 2:3] - z_min) / 50.0).clamp(0.0, 2.5)
        agl_3m, z_agl_low, grad_3m = _compute_multiscale_agl_and_slope(pts, cell=3.0)
        agl_10m, _, grad_10m = _compute_multiscale_agl_and_slope(pts, cell=10.0)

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
            dx / 20.0, dy / 20.0, dz_down / 50.0, (r_xy / 20.0).clamp_max(2.5),
            cone1, cone2, above_apx,
        ), dim=-1) * hp
        hp_col = torch.full((len(pts), 1), hp, device=device, dtype=torch.float32)

        # Total: 3 + 1 + 1 + 1 + 1 + 2 + 1 + 2 + 7 + 2 + 7 + 1 = 29 channels
        pt_in_l.append(torch.cat((
            xyz_c, z_rel, z_norm, agl_3m, z_agl_low, grad_3m, agl_10m, grad_10m,
            phys, flg, prompt_feats, hp_col,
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


class _SubM3DDepthwiseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feat: torch.Tensor, dw_weight: torch.Tensor, nbr27: torch.Tensor) -> torch.Tensor:
        f_in = feat.contiguous()
        w_in = dw_weight.to(f_in.dtype)
        f_pad = F.pad(f_in, (0, 0, 0, 1))
        out = torch.zeros_like(f_in)
        for s in range(0, 27, 3):
            out.add_((f_pad[nbr27[:, s:s + 3]] * w_in[s:s + 3].unsqueeze(0)).sum(dim=1))
        ctx.save_for_backward(f_in, dw_weight, nbr27)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        f_in, dw_weight, nbr27 = ctx.saved_tensors
        g = grad_out.contiguous()
        g_pad = F.pad(g, (0, 0, 0, 1))
        f_pad = F.pad(f_in, (0, 0, 0, 1))
        w_rev = dw_weight.flip(0).to(g.dtype)
        need_f, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_feat = torch.zeros_like(f_in) if need_f else None
        grad_w = torch.empty((27, dw_weight.shape[1]), device=dw_weight.device, dtype=torch.float32) if need_w else None
        for s in range(0, 27, 3):
            idx_s = nbr27[:, s:s + 3]
            if need_f:
                grad_feat.add_((g_pad[idx_s] * w_rev[s:s + 3].unsqueeze(0)).sum(dim=1).to(grad_feat.dtype))
            if need_w:
                grad_w[s:s + 3] = (f_pad[idx_s].float() * g.unsqueeze(1).float()).sum(dim=0)
        if need_w:
            grad_w = grad_w.to(dw_weight.dtype)
        return grad_feat, grad_w, None


class _SubM3DAxialFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feat: torch.Tensor, ax_weight: torch.Tensor, ax_bias: torch.Tensor, nbr7: torch.Tensor) -> torch.Tensor:
        f_in = feat.contiguous()
        w_in = ax_weight.to(f_in.dtype)
        f_pad = F.pad(f_in, (0, 0, 0, 1))
        out = ax_bias.to(f_in.dtype).unsqueeze(0).expand(f_in.shape[0], -1).clone()
        for k in range(7):
            out.addmm_(f_pad[nbr7[:, k]], w_in[k])
        ctx.save_for_backward(f_in, ax_weight, nbr7)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        f_in, ax_weight, nbr7 = ctx.saved_tensors
        g = grad_out.contiguous()
        g_pad = F.pad(g, (0, 0, 0, 1))
        f_pad = F.pad(f_in, (0, 0, 0, 1))
        w_g = ax_weight.to(g.dtype)
        need_f, need_w, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        grad_feat = torch.zeros_like(f_in) if need_f else None
        grad_w = torch.empty_like(ax_weight) if need_w else None
        grad_b = g.float().sum(dim=0).to(ax_weight.dtype) if need_b else None
        for k in range(7):
            if need_f:
                grad_feat.add_(torch.matmul(g_pad[nbr7[:, _AXIAL_REV_7[k]]], w_g[k].transpose(0, 1)).to(grad_feat.dtype))
            if need_w:
                grad_w[k] = torch.matmul(f_pad[nbr7[:, k]].to(g.dtype).transpose(0, 1), g).to(ax_weight.dtype)
        return grad_feat, grad_w, grad_b, None


class SubM3DConv(nn.Module):
    """Submanifold sparse conv supporting fast zero-atomic autograd on GPU OR pure ONNX tensor ops."""

    def __init__(self, dim: int, *, onnx_pure: bool = False):
        super().__init__()
        self.dim = dim
        self.onnx_pure = bool(onnx_pure)
        self.dw_weight = nn.Parameter(torch.randn(27, dim) * (1.0 / math.sqrt(27.0)))
        self.pw = nn.Linear(dim, dim)
        self.ax_weight = nn.Parameter(torch.empty(7, dim, dim))
        for k in range(7):
            nn.init.kaiming_uniform_(self.ax_weight[k], a=math.sqrt(5))
        self.ax_weight.data.mul_(1.0 / math.sqrt(7.0))
        self.ax_bias = nn.Parameter(torch.zeros(dim))
        self.norm = nn.LayerNorm(dim)
        self.act = nn.GELU()

    def forward(self, feat: torch.Tensor, nbr_pair: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        nbr27, nbr7 = nbr_pair
        if torch.onnx.is_in_onnx_export() or (self.onnx_pure and not torch.is_grad_enabled() and not feat.is_cuda):
            f_pad = torch.cat((feat, torch.zeros_like(feat[:1])), dim=0)
            acc = (f_pad[nbr27] * self.dw_weight.to(feat.dtype).unsqueeze(0)).sum(dim=1)
            ax = self.ax_bias.to(feat.dtype).unsqueeze(0) + torch.einsum('mkc,kcd->md', f_pad[nbr7], self.ax_weight.to(feat.dtype))
            comb = self.norm(self.pw(acc) + ax)
            return feat + self.act(comb)
        if len(feat) == 0:
            return feat
        acc = _SubM3DDepthwiseFn.apply(feat, self.dw_weight, nbr27)
        ax_out = _SubM3DAxialFn.apply(feat, self.ax_weight, self.ax_bias, nbr7)
        return feat + self.act(self.norm(self.pw(acc) + ax_out))


class PTv3Block(nn.Module):
    """Serialized Point Transformer V3 block (matches MIT Pointcept parameter structure)."""

    def __init__(self, dim: int, num_heads: int, patch_size: int = 256, order_id: int = 0, mlp_ratio: float = 4.0, *, onnx_pure: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.patch_size = patch_size
        self.order_id = order_id
        self.onnx_pure = bool(onnx_pure)

        self.subm_cpe = SubM3DConv(dim, onnx_pure=onnx_pure)
        self.pos_proj = nn.Linear(3, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward_patched_onnx(
        self,
        feat: torch.Tensor,
        nbr_pair: tuple[torch.Tensor, torch.Tensor],
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        px_rel_patched: torch.Tensor,
        attn_bias_mask: torch.Tensor,
        valid_flat: torch.Tensor,
        Np_int: torch.Tensor | int,
    ) -> torch.Tensor:
        """100% static-op ONNX opset-17 path using pre-sorted patch geometry."""
        feat = self.subm_cpe(feat, nbr_pair)
        f_pad_in = torch.cat((feat[perm], torch.zeros((self.patch_size, self.dim), device=feat.device, dtype=feat.dtype)), dim=0)
        # Take exact N_tot = Np * P rows via valid_flat indexing mask (shape [Np*P, C])
        # valid_flat has indices into cat(feat[perm], zero_row)
        pf = f_pad_in[valid_flat].view(-1, self.patch_size, self.dim)
        pf = pf + self.pos_proj(px_rel_patched)

        h = self.norm1(pf)
        Np = h.shape[0]
        qkv = self.qkv(h).view(Np, self.patch_size, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q_t, k_t, v_t = qkv[0], qkv[1], qkv[2]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale + attn_bias_mask
        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v_t).transpose(1, 2).reshape(Np, self.patch_size, self.dim)
        pf = pf + self.proj(attn_out)
        pf = pf + self.mlp(self.norm2(pf))

        flat = pf.reshape(-1, self.dim)
        out_s = flat[:perm.shape[0]]
        return out_s[inv_perm]

    def forward(
        self,
        feat: torch.Tensor,
        xyz: torch.Tensor,
        q: torch.Tensor,
        b_idx: torch.Tensor,
        batch_size: int,
        nbr_idx: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        feat = self.subm_cpe(feat, nbr_idx)
        with torch.no_grad():
            code = _morton_3d(q[:, 0], q[:, 1], q[:, 2], self.order_id)
            sort_k = (b_idx.long() << 32) | code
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

        h = self.norm1(pf)
        qkv = self.qkv(h).view(Np, P, 3, H, D).permute(2, 0, 3, 1, 4)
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

        pf = pf + self.proj(attn_out.transpose(1, 2).reshape(Np, P, C))
        pf = pf + self.mlp(self.norm2(pf))
        return pf[pm][inv_perm]


class PromptBridge(nn.Module):
    """Cross-attention between target-apex prompt token and scene voxels (with pure ONNX batch=1 path)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.apex_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.scene_q = nn.Linear(dim, dim)
        self.prompt_k = nn.Linear(dim, dim)
        self.prompt_v = nn.Linear(dim, dim)
        self.film = nn.Sequential(nn.Linear(dim, 2 * dim))
        self.norm_s = nn.LayerNorm(dim)
        self.norm_p = nn.LayerNorm(dim)

    def forward_single_onnx(self, feat: torch.Tensor, xyz: torch.Tensor, apex_xyz: torch.Tensor, has_prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        C = self.dim
        d3 = torch.linalg.norm(xyz - apex_xyz.unsqueeze(0), dim=-1)
        w_init = torch.exp(-0.5 * (d3 / 3.0) ** 2).unsqueeze(-1)
        w_sum = w_init.sum(dim=0, keepdim=True).clamp_min(1e-4)
        sc_mean = xyz.mean(dim=0, keepdim=True)
        apx_rel = (apex_xyz.unsqueeze(0) - sc_mean) / 20.0
        p_tok = self.norm_p(((feat * w_init).sum(dim=0, keepdim=True) / w_sum) + self.apex_mlp(apx_rel))

        qp = self.q_proj(p_tok)
        ks = self.k_proj(feat)
        vs = self.v_proj(feat)
        logits = (qp * ks).sum(dim=-1) / math.sqrt(float(C))
        attn_w = torch.softmax(logits, dim=0).unsqueeze(-1)
        p_tok = (p_tok + (attn_w * vs).sum(dim=0, keepdim=True)) * has_prompt
        p_v = p_tok.expand(feat.shape[0], C)
        gate = torch.sigmoid((self.scene_q(feat) * self.prompt_k(p_v)).sum(dim=-1, keepdim=True) / math.sqrt(float(C)))
        gamma, beta = self.film(p_v).chunk(2, dim=-1)
        delta = self.norm_s(feat) * (0.25 * torch.tanh(gamma)) + 0.25 * beta + gate * self.prompt_v(p_v)
        return feat + has_prompt * delta, p_tok

    def forward(self, feat: torch.Tensor, xyz: torch.Tensor, b_idx: torch.Tensor, apex_b: torch.Tensor, has_prompt_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(apex_b)
        C = feat.shape[1]
        apx_v = apex_b[b_idx]
        d3 = torch.linalg.norm(xyz.float() - apx_v.float(), dim=-1)
        w_init = torch.exp(-0.5 * (d3 / 3.0) ** 2).unsqueeze(-1)

        tok_num = torch.zeros((B, C), device=feat.device, dtype=torch.float32)
        tok_den = torch.zeros((B, 1), device=feat.device, dtype=torch.float32)
        tok_num.index_add_(0, b_idx, feat.float() * w_init)
        tok_den.index_add_(0, b_idx, w_init)
        sc_num = torch.zeros((B, 3), device=feat.device, dtype=torch.float32)
        sc_den = torch.bincount(b_idx, minlength=B).float().clamp_min(1.0).unsqueeze(-1)
        sc_num.index_add_(0, b_idx, xyz.float())
        apx_rel = ((apex_b.float() - sc_num / sc_den) / 20.0).to(feat.dtype)
        p_tok = self.norm_p((tok_num / tok_den.clamp_min(1e-4)).to(feat.dtype) + self.apex_mlp(apx_rel))

        qp = self.q_proj(p_tok)[b_idx]
        ks, vs = self.k_proj(feat), self.v_proj(feat)
        logits = ((qp * ks).sum(dim=-1) / math.sqrt(C)).float()
        max_b = torch.full((B,), -1e9, device=feat.device, dtype=torch.float32)
        max_b.scatter_reduce_(0, b_idx, logits, reduce='amax', include_self=True)
        ex = torch.exp((logits - max_b[b_idx]).clamp(-30.0, 0.0))
        sum_ex = torch.zeros((B,), device=feat.device, dtype=torch.float32)
        sum_ex.index_add_(0, b_idx, ex)
        attn_w = (ex / sum_ex[b_idx].clamp_min(1e-6)).unsqueeze(-1)
        p_agg = torch.zeros((B, C), device=feat.device, dtype=torch.float32)
        p_agg.index_add_(0, b_idx, attn_w * vs.float())
        p_tok = (p_tok + p_agg.to(p_tok.dtype)) * has_prompt_b.float().unsqueeze(-1).to(p_tok.dtype)

        p_v = p_tok[b_idx]
        gate = torch.sigmoid((self.scene_q(feat) * self.prompt_k(p_v)).sum(dim=-1, keepdim=True) / math.sqrt(C))
        gamma, beta = self.film(p_v).chunk(2, dim=-1)
        hp_v = has_prompt_b[b_idx].float().unsqueeze(-1).to(feat.dtype)
        delta = self.norm_s(feat) * (0.25 * torch.tanh(gamma)) + 0.25 * beta + gate * self.prompt_v(p_v)
        return feat + hp_v * delta, p_tok


class SylvaPTv3Encoder(nn.Module):
    """5-stage 45M MIT-PTv3-aligned hierarchical encoder with Utonia-style unified metric voxelization."""

    def __init__(self, v0: float = 0.12):
        super().__init__()
        self.v0 = float(v0)
        self.use_grad_ckpt = False
        dims = (32, 64, 128, 256, 512)
        heads = (2, 4, 8, 16, 32)
        patches = (256, 256, 256, 192, 128)
        depths = (2, 2, 2, 6, 2)

        # 29 point feats + 1 log_vox_cnt + 8 eigen-geometry stats = 38
        self.stem_in = nn.Sequential(nn.Linear(38, dims[0]), nn.LayerNorm(dims[0]), nn.GELU())
        self.subm_stem = SubM3DConv(dims[0])

        self.enc0 = nn.ModuleList([PTv3Block(dims[0], heads[0], patches[0], order_id=i, mlp_ratio=4.0) for i in range(depths[0])])
        self.down0 = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.LayerNorm(dims[1]), nn.GELU())
        self.enc1 = nn.ModuleList([PTv3Block(dims[1], heads[1], patches[1], order_id=i, mlp_ratio=4.0) for i in range(depths[1])])
        self.down1 = nn.Sequential(nn.Linear(dims[1], dims[2]), nn.LayerNorm(dims[2]), nn.GELU())
        self.enc2 = nn.ModuleList([PTv3Block(dims[2], heads[2], patches[2], order_id=i, mlp_ratio=4.0) for i in range(depths[2])])
        self.prompt2 = PromptBridge(dims[2])
        self.down2 = nn.Sequential(nn.Linear(dims[2], dims[3]), nn.LayerNorm(dims[3]), nn.GELU())
        self.enc3 = nn.ModuleList([PTv3Block(dims[3], heads[3], patches[3], order_id=i, mlp_ratio=4.0) for i in range(depths[3])])
        self.prompt3 = PromptBridge(dims[3])
        self.down3 = nn.Sequential(nn.Linear(dims[3], dims[4]), nn.LayerNorm(dims[4]), nn.GELU())
        self.enc4 = nn.ModuleList([PTv3Block(dims[4], heads[4], patches[4], order_id=i, mlp_ratio=4.0) for i in range(depths[4])])

    def _run_blk(self, blk: PTv3Block, feat: torch.Tensor, xyz: torch.Tensor, q: torch.Tensor, b: torch.Tensor, B: int, nbr):
        if self.use_grad_ckpt and self.training and torch.is_grad_enabled():
            nbr27, nbr7 = nbr
            return _grad_ckpt(lambda f, _blk=blk: _blk(f, xyz, q, b, B, (nbr27, nbr7)), feat, use_reentrant=False)
        return blk(feat, xyz, q, b, B, nbr)

    def forward_hierarchy(self, pts_list, phys_list, flags_list, apex_list, has_prompt_list, *, fixed_zero_origin: bool = False) -> dict[str, Any]:
        B = len(pts_list)
        pts_raw, xyz_pos, pt_in, b_pt, apex_b, hp_b = build_point_features_v12(
            pts_list, phys_list, flags_list, apex_list, has_prompt_list, fixed_zero_origin=fixed_zero_origin,
        )
        q_pt = torch.floor(xyz_pos / self.v0).long()
        v_xyz0, v_in0, b0, q0, inv_pt_v0, cnt0, uniq0, geo0 = _voxel_pool(pts_raw, pt_in, b_pt, q_pt, v_size_for_geo=self.v0)
        nbr0 = _build_3x3x3_neighbors(uniq0, b0, q0)
        log_cnt = (torch.log1p(cnt0).unsqueeze(-1) / 4.0).clamp(0.0, 2.0)
        f0 = self.subm_stem(self.stem_in(torch.cat((v_in0, log_cnt, geo0), dim=-1)), nbr0)
        for blk in self.enc0:
            f0 = self._run_blk(blk, f0, v_xyz0, q0, b0, B, nbr0)

        v_xyz1, f1_in, b1, q1, inv_0to1, _, uniq1, _ = _voxel_pool(v_xyz0, self.down0(f0), b0, q0 // 2)
        nbr1 = _build_3x3x3_neighbors(uniq1, b1, q1)
        f1 = f1_in
        for blk in self.enc1:
            f1 = self._run_blk(blk, f1, v_xyz1, q1, b1, B, nbr1)

        v_xyz2, f2_in, b2, q2, inv_1to2, _, uniq2, _ = _voxel_pool(v_xyz1, self.down1(f1), b1, q1 // 2)
        nbr2 = _build_3x3x3_neighbors(uniq2, b2, q2)
        f2 = f2_in
        for blk in self.enc2:
            f2 = self._run_blk(blk, f2, v_xyz2, q2, b2, B, nbr2)
        f2, _ = self.prompt2(f2, v_xyz2, b2, apex_b, hp_b)

        v_xyz3, f3_in, b3, q3, inv_2to3, _, uniq3, _ = _voxel_pool(v_xyz2, self.down2(f2), b2, q2 // 2)
        nbr3 = _build_3x3x3_neighbors(uniq3, b3, q3)
        f3 = f3_in
        for blk in self.enc3:
            f3 = self._run_blk(blk, f3, v_xyz3, q3, b3, B, nbr3)
        f3, p_tok3 = self.prompt3(f3, v_xyz3, b3, apex_b, hp_b)

        v_xyz4, f4_in, b4, q4, inv_3to4, _, uniq4, _ = _voxel_pool(v_xyz3, self.down3(f3), b3, q3 // 2)
        nbr4 = _build_3x3x3_neighbors(uniq4, b4, q4)
        f4 = f4_in
        for blk in self.enc4:
            f4 = self._run_blk(blk, f4, v_xyz4, q4, b4, B, nbr4)

        return {
            'B': B, 'pts_raw': pts_raw, 'pt_in': pt_in, 'b_pt': b_pt, 'inv_pt_v0': inv_pt_v0, 'geo0': geo0,
            'apex_b': apex_b, 'hp_b': hp_b,
            's0': (f0, v_xyz0, q0, b0, nbr0),
            's1': (f1, v_xyz1, q1, b1, inv_0to1, nbr1),
            's2': (f2, v_xyz2, q2, b2, inv_1to2, nbr2),
            's3': (f3, v_xyz3, q3, b3, inv_2to3, p_tok3, nbr3),
            's4': (f4, v_xyz4, q4, b4, inv_3to4, nbr4),
        }


class BlindTreeMaskDecoder(nn.Module):
    """Mask3D / ISA-guided 3D query transformer decoder for blind plot-level tree instance segmentation."""

    def __init__(self, scene_dim: int = 128, query_dim: int = 128, n_queries: int = 96, n_layers: int = 3):
        super().__init__()
        self.n_queries = int(n_queries)
        self.query_dim = int(query_dim)
        self.scene_proj = nn.Linear(scene_dim, query_dim)
        self.pos_mlp = nn.Sequential(nn.Linear(3, query_dim), nn.GELU(), nn.Linear(query_dim, query_dim))
        self.q_init_proj = nn.Linear(query_dim, query_dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'norm_q1': nn.LayerNorm(query_dim),
                'cross': nn.MultiheadAttention(query_dim, 4, batch_first=True),
                'norm_q2': nn.LayerNorm(query_dim),
                'self_attn': nn.MultiheadAttention(query_dim, 4, batch_first=True),
                'norm_q3': nn.LayerNorm(query_dim),
                'ffn': nn.Sequential(nn.Linear(query_dim, query_dim * 2), nn.GELU(), nn.Linear(query_dim * 2, query_dim)),
            })
            for _ in range(n_layers)
        ])
        self.mask_embed = nn.Sequential(nn.Linear(query_dim, query_dim), nn.GELU(), nn.Linear(query_dim, query_dim))
        self.obj_head = nn.Linear(query_dim, 1)

    @torch.no_grad()
    def _seed_queries_one(self, xyz_v: torch.Tensor, wood_score_v: torch.Tensor) -> torch.Tensor:
        """Select Q spatially spread candidate anchors prioritizing upper crowns & woody trunks."""
        M = len(xyz_v)
        Q = self.n_queries
        if M == 0:
            return torch.zeros((Q,), device=xyz_v.device, dtype=torch.long)
        if M <= Q:
            return torch.arange(Q, device=xyz_v.device, dtype=torch.long) % M

        # Top wood+canopy pool -> iterative FPS
        z_rel = (xyz_v[:, 2] - xyz_v[:, 2].min()) / (xyz_v[:, 2].max() - xyz_v[:, 2].min()).clamp_min(1.0)
        sal = 0.65 * z_rel + 0.35 * wood_score_v.clamp(0.0, 1.0)
        pool_k = min(M, max(Q * 5, 512))
        cand_idx = torch.topk(sal, k=pool_k, sorted=False).indices
        cand_xy = xyz_v[cand_idx, :2]

        chosen = [0]
        min_d2 = torch.sum((cand_xy - cand_xy[0:1]) ** 2, dim=-1)
        for _ in range(1, Q):
            nxt = int(torch.argmax(min_d2).item())
            chosen.append(nxt)
            d2 = torch.sum((cand_xy - cand_xy[nxt:nxt + 1]) ** 2, dim=-1)
            min_d2 = torch.minimum(min_d2, d2)
        return cand_idx[torch.tensor(chosen, device=xyz_v.device, dtype=torch.long)]

    def forward(
        self,
        d_scene: torch.Tensor,
        v_xyz: torch.Tensor,
        b_scene: torch.Tensor,
        wood_score_v: torch.Tensor,
        pt_inst_feat: torch.Tensor,
        b_pt: torch.Tensor,
        B: int,
    ) -> dict[str, Any]:
        s_feat = self.scene_proj(d_scene)
        obj_logits_b, pt_masks_b, query_xyz_b = [], [], []
        for b_i in range(B):
            m_s = b_scene == b_i
            m_p = b_pt == b_i
            if not m_s.any() or not m_p.any():
                obj_logits_b.append(torch.zeros((self.n_queries,), device=d_scene.device))
                pt_masks_b.append(torch.zeros((self.n_queries, int(m_p.sum())), device=d_scene.device))
                query_xyz_b.append(torch.zeros((self.n_queries, 3), device=d_scene.device))
                continue

            xs, fs, ws = v_xyz[m_s], s_feat[m_s], wood_score_v[m_s]
            seed_idx = self._seed_queries_one(xs, ws)
            q_xyz = xs[seed_idx]
            mean_xs = xs.mean(dim=0, keepdim=True)
            s_pos = self.pos_mlp(((xs - mean_xs) / 20.0).float().to(fs.dtype))
            q_pos = self.pos_mlp(((q_xyz - mean_xs) / 20.0).float().to(fs.dtype))
            kv = (fs + s_pos).unsqueeze(0)
            q = (self.q_init_proj(fs[seed_idx]) + q_pos).unsqueeze(0)

            for lyr in self.layers:
                qn = lyr['norm_q1'](q)
                ca, _ = lyr['cross'](qn + q_pos.unsqueeze(0), kv, kv, need_weights=False)
                q = q + ca
                qn2 = lyr['norm_q2'](q)
                sa, _ = lyr['self_attn'](qn2 + q_pos.unsqueeze(0), qn2 + q_pos.unsqueeze(0), qn2, need_weights=False)
                q = q + sa
                q = q + lyr['ffn'](lyr['norm_q3'](q))

            q_sq = q.squeeze(0)
            m_emb = self.mask_embed(q_sq).float()
            p_emb = pt_inst_feat[m_p].float()
            mask_logits = torch.matmul(m_emb, p_emb.T) / math.sqrt(float(self.query_dim))
            obj_logits_b.append(self.obj_head(q_sq).squeeze(-1))
            pt_masks_b.append(mask_logits)
            query_xyz_b.append(q_xyz)

        return {
            'obj_logits': obj_logits_b,
            'pt_mask_logits': pt_masks_b,
            'query_xyz': query_xyz_b,
        }


class SylvaPTv3Full(nn.Module):
    """45M Flagship MIT Forestry 3D Foundation Network (Encoder + Prompt UNet + Blind Mask3D Head)."""

    def __init__(self, v0: float = 0.12, n_blind_queries: int = 96):
        super().__init__()
        self.v0 = float(v0)
        self.encoder = SylvaPTv3Encoder(v0=v0)

        self.up3 = nn.Sequential(nn.Linear(512 + 256, 256), nn.LayerNorm(256), nn.GELU())
        self.dec3 = PTv3Block(256, 16, 192, order_id=0, mlp_ratio=4.0)
        self.up2 = nn.Sequential(nn.Linear(256 + 128, 128), nn.LayerNorm(128), nn.GELU())
        self.dec2 = PTv3Block(128, 8, 256, order_id=1, mlp_ratio=4.0)
        self.up1 = nn.Sequential(nn.Linear(128 + 64, 64), nn.LayerNorm(64), nn.GELU())
        self.dec1 = PTv3Block(64, 4, 256, order_id=2, mlp_ratio=4.0)
        self.prompt_dec1 = PromptBridge(64)
        self.stem_coarse_head = nn.Linear(64, 2)

        self.up0 = nn.Sequential(nn.Linear(64 + 32, 64), nn.LayerNorm(64), nn.GELU())
        self.dec0 = PTv3Block(64, 4, 256, order_id=3, mlp_ratio=4.0)
        self.subm_dec0 = SubM3DConv(64)

        # Point head: d0(64) + d1(64) + fine_off(3) + pt_in(29) + geo0(8) = 168
        self.pt_mlp = nn.Sequential(
            nn.Linear(168, 192), nn.LayerNorm(192), nn.GELU(),
            nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.sem_head = nn.Linear(128, 3)
        self.inst_head = nn.Linear(128, 1)
        self.stem_res_head = nn.Linear(128, 3)
        self.base_head = nn.Linear(128, 3)
        self.apex_head = nn.Linear(128, 4)
        self.emb_head = nn.Linear(128, 8)
        self.inst_mask_feat = nn.Linear(128, 128)
        self.blind_decoder = BlindTreeMaskDecoder(scene_dim=128, query_dim=128, n_queries=n_blind_queries, n_layers=3)

    def _run_blk(self, blk, feat, xyz, q, b, B, nbr):
        return self.encoder._run_blk(blk, feat, xyz, q, b, B, nbr)

    def forward_batch(
        self,
        pts_list: list[torch.Tensor],
        phys_list: list[torch.Tensor],
        flags_list: list[torch.Tensor],
        apex_list: list[torch.Tensor],
        has_prompt_list: list[float] | torch.Tensor,
        *,
        run_blind_decoder: bool = True,
        return_teacher_feats: bool = False,
        return_stage3_feats: bool = False,
    ) -> dict[str, Any]:
        enc = self.encoder.forward_hierarchy(pts_list, phys_list, flags_list, apex_list, has_prompt_list)
        B = enc['B']
        f0, v_xyz0, q0, b0, nbr0 = enc['s0']
        f1, v_xyz1, q1, b1, inv_0to1, nbr1 = enc['s1']
        f2, v_xyz2, q2, b2, inv_1to2, nbr2 = enc['s2']
        f3, v_xyz3, q3, b3, inv_2to3, p_tok3, nbr3 = enc['s3']
        f4, _, _, _, inv_3to4, _ = enc['s4']

        d3 = self._run_blk(self.dec3, self.up3(torch.cat((f4[inv_3to4], f3), dim=-1)), v_xyz3, q3, b3, B, nbr3)
        d2 = self._run_blk(self.dec2, self.up2(torch.cat((d3[inv_2to3], f2), dim=-1)), v_xyz2, q2, b2, B, nbr2)
        d1 = self._run_blk(self.dec1, self.up1(torch.cat((d2[inv_1to2], f1), dim=-1)), v_xyz1, q1, b1, B, nbr1)
        d1, _ = self.prompt_dec1(d1, v_xyz1, b1, enc['apex_b'], enc['hp_b'])
        stem_coarse_v1 = v_xyz1[:, :2] + self.stem_coarse_head(d1)

        d0 = self.subm_dec0(self._run_blk(self.dec0, self.up0(torch.cat((d1[inv_0to1], f0), dim=-1)), v_xyz0, q0, b0, B, nbr0), nbr0)

        inv_pt = enc['inv_pt_v0']
        inv_pt_v1 = inv_0to1[inv_pt]
        fine_off = (enc['pts_raw'] - v_xyz0[inv_pt]) / self.v0
        h = self.pt_mlp(torch.cat((d0[inv_pt], d1[inv_pt_v1], fine_off, enc['pt_in'], enc['geo0'][inv_pt]), dim=-1))

        sem_logits = self.sem_head(h)
        inst_logit = self.inst_head(h).squeeze(-1)
        st = self.stem_res_head(h)
        bs = self.base_head(h)
        apx = self.apex_head(h)
        emb = F.normalize(self.emb_head(h).float(), p=2, dim=-1, eps=1e-6)
        stem_coarse_pt = stem_coarse_v1[inv_pt_v1]

        out: dict[str, Any] = {
            'sem_logits': sem_logits,
            'inst_logit': inst_logit,
            'stem_coarse_xy': stem_coarse_pt,
            'stem_xy': stem_coarse_pt + st[:, :2],
            'sigma_stem': 0.06 + 5.94 * torch.sigmoid(st[:, 2]),
            'base_xy': enc['pts_raw'][:, :2] + bs[:, :2],
            'sigma_base': 0.10 + 7.90 * torch.sigmoid(bs[:, 2]),
            'apex_xyz': enc['pts_raw'] + apx[:, :3],
            'sigma_apex': 0.10 + 7.90 * torch.sigmoid(apx[:, 3]),
            'emb': emb,
            'b_pt': enc['b_pt'],
            'pt_hidden_128': h,
        }

        if run_blind_decoder:
            # Project point wood prob onto d2 coarse voxels for query seeding
            p_wood_pt = F.softmax(sem_logits.float(), dim=-1)[:, 1]
            inv_pt_v2 = inv_1to2[inv_pt_v1]
            w_v2 = torch.zeros(len(v_xyz2), device=h.device, dtype=torch.float32)
            cnt_v2 = torch.bincount(inv_pt_v2, minlength=len(v_xyz2)).float().clamp_min(1.0)
            w_v2.index_add_(0, inv_pt_v2, p_wood_pt)
            w_v2 = w_v2 / cnt_v2
            out['blind'] = self.blind_decoder(d2, v_xyz2, b2, w_v2, self.inst_mask_feat(h), enc['b_pt'], B)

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
            g_feat = torch.cat((p_tok3.float(), scene_mean), dim=-1)  # (B, 512)

            p_inst = torch.sigmoid(inst_logit).float()
            p_inst_v1 = torch.zeros(len(v_xyz1), device=f3.device, dtype=torch.float32)
            cnt1 = torch.bincount(inv_pt_v1, minlength=len(v_xyz1)).float().clamp_min(1.0)
            p_inst_v1.index_add_(0, inv_pt_v1, p_inst)
            p_inst_v1 = (p_inst_v1 / cnt1).clamp(0.02, 1.0)
            h1_64 = d1.float()
            h_bins = torch.zeros((B, 8, 64), device=f3.device, dtype=torch.float32)
            t_prof = torch.zeros((B, 8), device=f3.device, dtype=torch.float32)
            for b_i in range(B):
                m_v = b1 == b_i
                if not m_v.any():
                    continue
                zv = v_xyz1[m_v, 2]
                z_lo = float(zv.min().item())
                z_hi = max(z_lo + 2.0, float(enc['apex_b'][b_i, 2].item()))
                bin_id = torch.clamp(torch.floor(8.0 * (zv - z_lo) / (z_hi - z_lo)).long(), 0, 7)
                wv = p_inst_v1[m_v]
                h_bins[b_i].index_add_(0, bin_id, h1_64[m_v] * wv.unsqueeze(-1))
                w_den = torch.zeros(8, device=f3.device, dtype=torch.float32)
                w_den.index_add_(0, bin_id, wv)
                h_bins[b_i] = h_bins[b_i] / w_den.clamp_min(1e-4).unsqueeze(-1)

                pts_bi = pts_list[b_i].float()
                ph_bi = phys_list[b_i].float()
                m_pt = enc['b_pt'] == b_i
                bin_pt = torch.clamp(torch.floor(8.0 * (pts_bi[:, 2] - z_lo) / (z_hi - z_lo)).long(), 0, 7)
                t_den = torch.zeros(8, device=f3.device, dtype=torch.float32)
                t_num = torch.zeros(8, device=f3.device, dtype=torch.float32)
                t_num.index_add_(0, bin_pt, ph_bi[:, 4] * (0.25 + p_inst[m_pt]))
                t_den.index_add_(0, bin_pt, 0.25 + p_inst[m_pt])
                t_prof[b_i] = t_num / t_den.clamp_min(1e-4)

            out['crop_feat_global'] = g_feat
            out['height_bin_feats'] = h_bins
            out['T_profile'] = t_prof
        return out


class SylvaPTv3Lite(nn.Module):
    """6M ONNX-clean 4-stage student trained via Plato's-Key Orthogonal Procrustes distillation."""

    def __init__(self, v0: float = 0.12):
        super().__init__()
        self.v0 = float(v0)
        dims = (32, 64, 128, 256)
        heads = (2, 4, 8, 16)
        patches = (256, 256, 192, 128)
        depths = (2, 2, 2, 4)

        self.stem_in = nn.Sequential(nn.Linear(38, dims[0]), nn.LayerNorm(dims[0]), nn.GELU())
        self.subm_stem = SubM3DConv(dims[0], onnx_pure=True)
        self.enc0 = nn.ModuleList([PTv3Block(dims[0], heads[0], patches[0], order_id=i, mlp_ratio=4.0, onnx_pure=True) for i in range(depths[0])])
        self.down0 = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.LayerNorm(dims[1]), nn.GELU())
        self.enc1 = nn.ModuleList([PTv3Block(dims[1], heads[1], patches[1], order_id=i, mlp_ratio=4.0, onnx_pure=True) for i in range(depths[1])])
        self.down1 = nn.Sequential(nn.Linear(dims[1], dims[2]), nn.LayerNorm(dims[2]), nn.GELU())
        self.enc2 = nn.ModuleList([PTv3Block(dims[2], heads[2], patches[2], order_id=i, mlp_ratio=4.0, onnx_pure=True) for i in range(depths[2])])
        self.prompt2 = PromptBridge(dims[2])
        self.down2 = nn.Sequential(nn.Linear(dims[2], dims[3]), nn.LayerNorm(dims[3]), nn.GELU())
        self.enc3 = nn.ModuleList([PTv3Block(dims[3], heads[3], patches[3], order_id=i, mlp_ratio=4.0, onnx_pure=True) for i in range(depths[3])])
        self.prompt3 = PromptBridge(dims[3])

        self.up2 = nn.Sequential(nn.Linear(dims[3] + dims[2], dims[2]), nn.LayerNorm(dims[2]), nn.GELU())
        self.dec2 = PTv3Block(dims[2], heads[2], patches[2], order_id=1, mlp_ratio=4.0, onnx_pure=True)
        self.up1 = nn.Sequential(nn.Linear(dims[2] + dims[1], 64), nn.LayerNorm(64), nn.GELU())
        self.dec1 = PTv3Block(64, 4, patches[1], order_id=2, mlp_ratio=4.0, onnx_pure=True)
        self.prompt_dec1 = PromptBridge(64)
        self.stem_coarse_head = nn.Linear(64, 2)

        self.up0 = nn.Sequential(nn.Linear(64 + dims[0], 64), nn.LayerNorm(64), nn.GELU())
        self.dec0 = PTv3Block(64, 4, patches[0], order_id=3, mlp_ratio=4.0, onnx_pure=True)
        self.subm_dec0 = SubM3DConv(64, onnx_pure=True)

        self.pt_mlp = nn.Sequential(
            nn.Linear(168, 192), nn.LayerNorm(192), nn.GELU(),
            nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.sem_head = nn.Linear(128, 3)
        self.inst_head = nn.Linear(128, 1)
        self.stem_res_head = nn.Linear(128, 3)
        self.base_head = nn.Linear(128, 3)
        self.apex_head = nn.Linear(128, 4)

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
        pts_raw, xyz_pos, pt_in, b_pt, apex_b, hp_b = build_point_features_v12(
            pts_list, phys_list, flags_list, apex_list, has_prompt_list, fixed_zero_origin=fixed_zero_origin,
        )
        q_pt = torch.floor(xyz_pos / self.v0).long()
        v_xyz0, v_in0, b0, q0, inv_pt_v0, cnt0, uniq0, geo0 = _voxel_pool(pts_raw, pt_in, b_pt, q_pt, v_size_for_geo=self.v0)
        nbr0 = _build_3x3x3_neighbors(uniq0, b0, q0)
        log_cnt = (torch.log1p(cnt0).unsqueeze(-1) / 4.0).clamp(0.0, 2.0)
        f0 = self.subm_stem(self.stem_in(torch.cat((v_in0, log_cnt, geo0), dim=-1)), nbr0)
        for blk in self.enc0:
            f0 = blk(f0, v_xyz0, q0, b0, B, nbr0)

        v_xyz1, f1_in, b1, q1, inv_0to1, _, uniq1, _ = _voxel_pool(v_xyz0, self.down0(f0), b0, q0 // 2)
        nbr1 = _build_3x3x3_neighbors(uniq1, b1, q1)
        f1 = f1_in
        for blk in self.enc1:
            f1 = blk(f1, v_xyz1, q1, b1, B, nbr1)

        v_xyz2, f2_in, b2, q2, inv_1to2, _, uniq2, _ = _voxel_pool(v_xyz1, self.down1(f1), b1, q1 // 2)
        nbr2 = _build_3x3x3_neighbors(uniq2, b2, q2)
        f2 = f2_in
        for blk in self.enc2:
            f2 = blk(f2, v_xyz2, q2, b2, B, nbr2)
        f2, _ = self.prompt2(f2, v_xyz2, b2, apex_b, hp_b)

        v_xyz3, f3_in, b3, q3, inv_2to3, _, uniq3, _ = _voxel_pool(v_xyz2, self.down2(f2), b2, q2 // 2)
        nbr3 = _build_3x3x3_neighbors(uniq3, b3, q3)
        f3 = f3_in
        for blk in self.enc3:
            f3 = blk(f3, v_xyz3, q3, b3, B, nbr3)
        f3, _ = self.prompt3(f3, v_xyz3, b3, apex_b, hp_b)

        d2 = self.dec2(self.up2(torch.cat((f3[inv_2to3], f2), dim=-1)), v_xyz2, q2, b2, B, nbr2)
        d1 = self.dec1(self.up1(torch.cat((d2[inv_1to2], f1), dim=-1)), v_xyz1, q1, b1, B, nbr1)
        d1, _ = self.prompt_dec1(d1, v_xyz1, b1, apex_b, hp_b)
        stem_coarse_v1 = v_xyz1[:, :2] + self.stem_coarse_head(d1)

        d0 = self.subm_dec0(self.dec0(self.up0(torch.cat((d1[inv_0to1], f0), dim=-1)), v_xyz0, q0, b0, B, nbr0), nbr0)

        inv_pt_v1 = inv_0to1[inv_pt_v0]
        fine_off = (pts_raw - v_xyz0[inv_pt_v0]) / self.v0
        h = self.pt_mlp(torch.cat((d0[inv_pt_v0], d1[inv_pt_v1], fine_off, pt_in, geo0[inv_pt_v0]), dim=-1))

        sem_logits = self.sem_head(h)
        inst_logit = self.inst_head(h).squeeze(-1)
        st = self.stem_res_head(h)
        bs = self.base_head(h)
        apx = self.apex_head(h)
        stem_coarse_pt = stem_coarse_v1[inv_pt_v1]

        return {
            'sem_logits': sem_logits,
            'inst_logit': inst_logit,
            'stem_xy': stem_coarse_pt + st[:, :2],
            'sigma_stem': 0.06 + 5.94 * torch.sigmoid(st[:, 2]),
            'base_xy': pts_raw[:, :2] + bs[:, :2],
            'sigma_base': 0.10 + 7.90 * torch.sigmoid(bs[:, 2]),
            'apex_xyz': pts_raw + apx[:, :3],
            'sigma_apex': 0.10 + 7.90 * torch.sigmoid(apx[:, 3]),
            'pt_hidden_128': h,
            'student_d2': d2,
            'student_inv_pt_v2': inv_1to2[inv_pt_v1],
        }


class SylvaPTv3LiteOnnxWrapper(nn.Module):
    """Pure static-op ONNX opset-17 exportable forward taking precomputed hierarchical voxel/patch tensors."""

    def __init__(self, core: SylvaPTv3Lite):
        super().__init__()
        self.core = core
        self.v0 = float(core.v0)

    def _pool_octants(self, feat_in: torch.Tensor, oct_children: torch.Tensor, cnt_dst: torch.Tensor) -> torch.Tensor:
        f_pad = torch.cat((feat_in, torch.zeros_like(feat_in[:1])), dim=0)
        return f_pad[oct_children].sum(dim=1) / cnt_dst.unsqueeze(-1)

    def _run_stage(self, blks, feat, nbr27, nbr7, perm, inv_perm, px_rel, attn_bias, valid_flat, n_blks_start: int = 0):
        # perms/px_rel/attn_bias/valid_flat have leading dim = len(blks)
        x = feat
        for i, blk in enumerate(blks):
            x = blk.forward_patched_onnx(
                x, (nbr27, nbr7),
                perm[i], inv_perm[i], px_rel[i], attn_bias[i], valid_flat[i],
                px_rel[i].shape[0],
            )
        return x

    def forward(
        self,
        pt_in: torch.Tensor,         # (N, 29)
        v_in0: torch.Tensor,         # (M0, 29) pre-pooled mean of pt_in per v0 voxel
        pts_raw: torch.Tensor,       # (N, 3)
        apex_xyz: torch.Tensor,      # (3,)
        has_prompt: torch.Tensor,    # (1,)
        geo0: torch.Tensor,          # (M0, 8)
        log_cnt0: torch.Tensor,      # (M0, 1)
        inv_pt_v0: torch.Tensor,     # (N,)
        v_xyz0: torch.Tensor,        # (M0, 3)
        v_xyz1: torch.Tensor,        # (M1, 3)
        v_xyz2: torch.Tensor,        # (M2, 3)
        v_xyz3: torch.Tensor,        # (M3, 3)
        inv_0to1: torch.Tensor,      # (M0,)
        oct_0to1: torch.Tensor,      # (M1, 8)
        cnt1: torch.Tensor,          # (M1,)
        inv_1to2: torch.Tensor,      # (M1,)
        oct_1to2: torch.Tensor,      # (M2, 8)
        cnt2: torch.Tensor,          # (M2,)
        inv_2to3: torch.Tensor,      # (M2,)
        oct_2to3: torch.Tensor,      # (M3, 8)
        cnt3: torch.Tensor,          # (M3,)
        nbr27_0: torch.Tensor, nbr7_0: torch.Tensor,
        nbr27_1: torch.Tensor, nbr7_1: torch.Tensor,
        nbr27_2: torch.Tensor, nbr7_2: torch.Tensor,
        nbr27_3: torch.Tensor, nbr7_3: torch.Tensor,
        e0_perm: torch.Tensor, e0_inv: torch.Tensor, e0_px: torch.Tensor, e0_bias: torch.Tensor, e0_vflat: torch.Tensor,
        e1_perm: torch.Tensor, e1_inv: torch.Tensor, e1_px: torch.Tensor, e1_bias: torch.Tensor, e1_vflat: torch.Tensor,
        e2_perm: torch.Tensor, e2_inv: torch.Tensor, e2_px: torch.Tensor, e2_bias: torch.Tensor, e2_vflat: torch.Tensor,
        e3_perm: torch.Tensor, e3_inv: torch.Tensor, e3_px: torch.Tensor, e3_bias: torch.Tensor, e3_vflat: torch.Tensor,
        d_perm2: torch.Tensor, d_inv2: torch.Tensor, d_px2: torch.Tensor, d_bias2: torch.Tensor, d_vf2: torch.Tensor,
        d_perm1: torch.Tensor, d_inv1: torch.Tensor, d_px1: torch.Tensor, d_bias1: torch.Tensor, d_vf1: torch.Tensor,
        d_perm0: torch.Tensor, d_inv0: torch.Tensor, d_px0: torch.Tensor, d_bias0: torch.Tensor, d_vf0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.core
        f0 = c.subm_stem(c.stem_in(torch.cat((v_in0, log_cnt0, geo0), dim=-1)), (nbr27_0, nbr7_0))
        f0 = self._run_stage(c.enc0, f0, nbr27_0, nbr7_0, e0_perm, e0_inv, e0_px, e0_bias, e0_vflat)

        f1 = self._pool_octants(c.down0(f0), oct_0to1, cnt1)
        f1 = self._run_stage(c.enc1, f1, nbr27_1, nbr7_1, e1_perm, e1_inv, e1_px, e1_bias, e1_vflat)

        f2 = self._pool_octants(c.down1(f1), oct_1to2, cnt2)
        f2 = self._run_stage(c.enc2, f2, nbr27_2, nbr7_2, e2_perm, e2_inv, e2_px, e2_bias, e2_vflat)
        f2, _ = c.prompt2.forward_single_onnx(f2, v_xyz2, apex_xyz, has_prompt)

        f3 = self._pool_octants(c.down2(f2), oct_2to3, cnt3)
        f3 = self._run_stage(c.enc3, f3, nbr27_3, nbr7_3, e3_perm, e3_inv, e3_px, e3_bias, e3_vflat)
        f3, _ = c.prompt3.forward_single_onnx(f3, v_xyz3, apex_xyz, has_prompt)

        d2 = c.dec2.forward_patched_onnx(c.up2(torch.cat((f3[inv_2to3], f2), dim=-1)), (nbr27_2, nbr7_2), d_perm2, d_inv2, d_px2, d_bias2, d_vf2, d_px2.shape[0])
        d1 = c.dec1.forward_patched_onnx(c.up1(torch.cat((d2[inv_1to2], f1), dim=-1)), (nbr27_1, nbr7_1), d_perm1, d_inv1, d_px1, d_bias1, d_vf1, d_px1.shape[0])
        d1, _ = c.prompt_dec1.forward_single_onnx(d1, v_xyz1, apex_xyz, has_prompt)
        stem_coarse_v1 = v_xyz1[:, :2] + c.stem_coarse_head(d1)

        d0 = c.dec0.forward_patched_onnx(c.up0(torch.cat((d1[inv_0to1], f0), dim=-1)), (nbr27_0, nbr7_0), d_perm0, d_inv0, d_px0, d_bias0, d_vf0, d_px0.shape[0])
        d0 = c.subm_dec0(d0, (nbr27_0, nbr7_0))

        inv_pt_v1 = inv_0to1[inv_pt_v0]
        fine_off = (pts_raw - v_xyz0[inv_pt_v0]) / self.v0
        h = c.pt_mlp(torch.cat((d0[inv_pt_v0], d1[inv_pt_v1], fine_off, pt_in, geo0[inv_pt_v0]), dim=-1))

        sem_logits = c.sem_head(h)
        inst_logit = c.inst_head(h).squeeze(-1)
        st = c.stem_res_head(h)
        bs = c.base_head(h)
        apx = c.apex_head(h)
        stem_xy = stem_coarse_v1[inv_pt_v1] + st[:, :2]
        sigma_stem = 0.06 + 5.94 * torch.sigmoid(st[:, 2])
        sigma_base = 0.10 + 7.90 * torch.sigmoid(bs[:, 2])
        sigma_apex = 0.10 + 7.90 * torch.sigmoid(apx[:, 3])
        return sem_logits, inst_logit, stem_xy, sigma_stem, pts_raw[:, :2] + bs[:, :2], sigma_base, pts_raw + apx[:, :3], sigma_apex


def transfer_mit_ptv3_weights(
    encoder: SylvaPTv3Encoder,
    state_dict_raw: dict[str, torch.Tensor],
) -> tuple[dict[str, Any], list[str]]:
    """Map MIT Pointcept/PointTransformerV3 weights across all 5 encoder stages `enc0..enc4`."""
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

    target_sd = encoder.state_dict()
    matched: dict[str, torch.Tensor] = {}
    sample_pairs: list[str] = []

    for tk, tv in target_sd.items():
        parts = tk.split('.')
        # 1. Match down{s}.0.{weight,bias} <- enc.enc{s+1}.down.proj.{weight,bias}
        if len(parts) == 3 and parts[0].startswith('down') and parts[1] == '0':
            s_idx = int(parts[0][4:])
            ck_opts = (f'enc.enc{s_idx + 1}.down.proj.{parts[2]}', f'enc{s_idx + 1}.down.proj.{parts[2]}')
            for ck in ck_opts:
                if ck in cleaned and tuple(cleaned[ck].shape) == tuple(tv.shape):
                    matched[tk] = cleaned[ck].clone()
                    if len(sample_pairs) < 28:
                        sample_pairs.append(f'{ck} -> {tk}')
                    break
            continue
        # 2. Match enc{s}.{blk}.{norm1,qkv,proj,norm2,mlp.0,mlp.2}.{weight,bias}
        if len(parts) < 4 or not parts[0].startswith('enc'):
            continue
        stage = parts[0]      # enc0..enc4
        blk_idx = parts[1]    # 0..5
        rest = '.'.join(parts[2:])
        sub_map = {
            'norm1.weight': 'norm1.0.weight',
            'norm1.bias': 'norm1.0.bias',
            'qkv.weight': 'attn.qkv.weight',
            'qkv.bias': 'attn.qkv.bias',
            'proj.weight': 'attn.proj.weight',
            'proj.bias': 'attn.proj.bias',
            'norm2.weight': 'norm2.0.weight',
            'norm2.bias': 'norm2.0.bias',
            'mlp.0.weight': 'mlp.0.fc1.weight',
            'mlp.0.bias': 'mlp.0.fc1.bias',
            'mlp.2.weight': 'mlp.0.fc2.weight',
            'mlp.2.bias': 'mlp.0.fc2.bias',
        }.get(rest)
        if sub_map is None:
            continue
        cand_keys = (
            f'enc.{stage}.block{blk_idx}.{sub_map}',
            f'{stage}.block{blk_idx}.{sub_map}',
        )
        for ck in cand_keys:
            if ck in cleaned and tuple(cleaned[ck].shape) == tuple(tv.shape):
                matched[tk] = cleaned[ck].clone()
                if len(sample_pairs) < 24:
                    sample_pairs.append(f'{ck} -> {tk}')
                break

    if matched:
        encoder.load_state_dict(matched, strict=False)
    matched_params = sum(int(v.numel()) for v in matched.values())
    total_params = sum(int(v.numel()) for v in target_sd.values())
    return {
        'matched_tensors': len(matched),
        'matched_params': matched_params,
        'target_encoder_params': total_params,
        'transfer_fraction': round(float(matched_params) / max(float(total_params), 1.0), 4),
        'sample_matched_keys': sample_pairs,
    }, list(matched.keys())
