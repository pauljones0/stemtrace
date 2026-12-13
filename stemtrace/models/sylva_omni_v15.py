"""SylvaOmni-v3 (v15) multi-task 3D forestry model with conifer/broadleaf, DBH, and crown heads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stemtrace.models.sylva_omni_v14 import (
    SylvaOmniFullV14,
    SylvaOmniLiteV14,
    onnx_io_names_v14,
)


SPECIES_CLASSES_V15: tuple[str, ...] = ('conifer', 'broadleaf')


class TreeTraitHeadV15(nn.Module):
    """Lightweight multi-task head predicting species, heteroscedastic DBH, and crown spread."""

    def __init__(self, in_dim: int = 128, hid_dim: int = 64):
        super().__init__()
        self.pt_species_head = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 2),
        )
        self.pt_dbh_head = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 2),  # [log_dbh_cm, raw_log_sigma]
        )
        self.pt_crown_head = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 2),  # [crown_eq_diam_m, sqrt_crown_area_m]
        )

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        species_logits = self.pt_species_head(h)
        dbh_raw = self.pt_dbh_head(h)
        crown_raw = self.pt_crown_head(h)
        dbh_cm = torch.exp(torch.clamp(dbh_raw[:, 0], min=1.0, max=6.5))
        dbh_sigma_cm = 1.5 + 80.0 * torch.sigmoid(dbh_raw[:, 1])
        crown_eq_diam_m = F.softplus(crown_raw[:, 0])
        crown_sqrt_area_m = F.softplus(crown_raw[:, 1])
        return {
            'species_logits': species_logits,
            'dbh_raw': torch.stack((dbh_cm, dbh_sigma_cm), dim=-1),
            'dbh_cm_pt': dbh_cm,
            'dbh_sigma_cm_pt': dbh_sigma_cm,
            'crown_pred': torch.stack((crown_eq_diam_m, crown_sqrt_area_m), dim=-1),
            'crown_eq_diam_m_pt': crown_eq_diam_m,
            'crown_area_m2_pt': crown_sqrt_area_m * crown_sqrt_area_m,
        }


class MultiScaleTraitHeadV15(nn.Module):
    """Multi-scale student trait head fusing geometry-only h(128), d2(128), f3(256), pt_geo(14), and geo_ms0(26)."""

    def __init__(self, hid_dim: int = 192):
        super().__init__()
        self.ln_h = nn.LayerNorm(128)
        self.ln_d2 = nn.LayerNorm(128)
        self.ln_f3 = nn.LayerNorm(256)
        self.ln_pt = nn.LayerNorm(14)
        self.ln_geo = nn.LayerNorm(26)

        self.in_proj = nn.Sequential(
            nn.Linear(552, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
        )
        self.res1 = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )
        self.res2 = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )
        self.pt_species_head = nn.Sequential(
            nn.Linear(hid_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 2),
        )
        self.pt_dbh_head = nn.Sequential(
            nn.Linear(hid_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 2),  # [log_dbh_cm, raw_log_sigma]
        )
        self.pt_crown_head = nn.Sequential(
            nn.Linear(hid_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 2),  # [crown_eq_diam_m, sqrt_crown_area_m]
        )

    def forward(
        self,
        h: torch.Tensor,
        d2_pt: torch.Tensor,
        f3_pt: torch.Tensor,
        pt_geo14: torch.Tensor,
        geo_ms0_pt: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        fused = torch.cat(
            (
                self.ln_h(h),
                self.ln_d2(d2_pt),
                self.ln_f3(f3_pt),
                self.ln_pt(pt_geo14[:, :14]),
                self.ln_geo(geo_ms0_pt),
            ),
            dim=-1,
        )
        x = self.in_proj(fused)
        x = F.gelu(x + self.res1(x))
        x = F.gelu(x + self.res2(x))

        species_logits = self.pt_species_head(x)
        dbh_raw = self.pt_dbh_head(x)
        crown_raw = self.pt_crown_head(x)
        dbh_cm = torch.exp(torch.clamp(dbh_raw[:, 0], min=1.0, max=6.5))
        dbh_sigma_cm = 1.5 + 80.0 * torch.sigmoid(dbh_raw[:, 1])
        crown_eq_diam_m = F.softplus(crown_raw[:, 0])
        crown_sqrt_area_m = F.softplus(crown_raw[:, 1])
        return {
            'species_logits': species_logits,
            'dbh_raw': torch.stack((dbh_cm, dbh_sigma_cm), dim=-1),
            'dbh_cm_pt': dbh_cm,
            'dbh_sigma_cm_pt': dbh_sigma_cm,
            'crown_pred': torch.stack((crown_eq_diam_m, crown_sqrt_area_m), dim=-1),
            'crown_eq_diam_m_pt': crown_eq_diam_m,
            'crown_area_m2_pt': crown_sqrt_area_m * crown_sqrt_area_m,
        }


class SylvaOmniFullV15(nn.Module):
    """Full 10-class + emergent-spire + conifer/broadleaf + DBH + crown teacher model."""

    def __init__(
        self,
        v0: float = 0.05,
        n_blind_queries: int = 256,
        *,
        use_spconv: bool = True,
        patch_size: int = 1024,
    ):
        super().__init__()
        self.v0 = float(v0)
        self.backbone = SylvaOmniFullV14(
            v0=v0,
            n_blind_queries=n_blind_queries,
            use_spconv=use_spconv,
            patch_size=patch_size,
        )
        self.trait_head = TreeTraitHeadV15(in_dim=128, hid_dim=64)

    def load_v14_warmstart(self, ckpt_path_or_sd: str | Path | dict[str, Any]) -> dict[str, Any]:
        """Load trained ``SylvaOmniFullV14`` weights into the backbone cleanly."""
        if isinstance(ckpt_path_or_sd, (str, Path)):
            sd_raw = torch.load(str(ckpt_path_or_sd), map_location='cpu', weights_only=False)
        else:
            sd_raw = ckpt_path_or_sd
        sd = sd_raw['model'] if isinstance(sd_raw, dict) and 'model' in sd_raw else sd_raw
        cleaned = {k.removeprefix('backbone.'): v for k, v in sd.items()}
        res = self.backbone.load_state_dict(cleaned, strict=False)
        return {
            'missing_backbone_keys': list(res.missing_keys),
            'unexpected_keys': list(res.unexpected_keys),
        }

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
        out = self.backbone.forward_batch(
            pts_list,
            phys_list,
            flags_list,
            apex_list,
            has_prompt_list,
            gt_tree_pt=gt_tree_pt,
            run_panoptic_decoder=run_panoptic_decoder,
            return_teacher_feats=return_teacher_feats,
            return_stage3_feats=return_stage3_feats,
        )
        out.update(self.trait_head(out['pt_hidden_128']))
        return out


class SylvaOmniLiteV15(nn.Module):
    """CPU/ONNX opset-17 distilled 10-class + v3 trait student (zero spconv)."""

    def __init__(self, v0: float = 0.05):
        super().__init__()
        self.v0 = float(v0)
        self.core = SylvaOmniLiteV14(v0=v0)
        self.trait_head = MultiScaleTraitHeadV15(hid_dim=192)

    def load_v14_warmstart(self, ckpt_path_or_sd: str | Path | dict[str, Any]) -> dict[str, Any]:
        """Load trained ``SylvaOmniLiteV14`` weights into the core student cleanly."""
        if isinstance(ckpt_path_or_sd, (str, Path)):
            sd_raw = torch.load(str(ckpt_path_or_sd), map_location='cpu', weights_only=False)
        else:
            sd_raw = ckpt_path_or_sd
        sd = sd_raw['model'] if isinstance(sd_raw, dict) and 'model' in sd_raw else sd_raw
        cleaned = {k.removeprefix('core.'): v for k, v in sd.items()}
        res = self.core.load_state_dict(cleaned, strict=False)
        return {
            'missing_core_keys': list(res.missing_keys),
            'unexpected_keys': list(res.unexpected_keys),
        }

    def forward_batch(
        self,
        pts_list: list[torch.Tensor],
        phys_list: list[torch.Tensor],
        flags_list: list[torch.Tensor],
        apex_list: list[torch.Tensor],
        has_prompt_list: list[float] | torch.Tensor,
        *,
        fixed_zero_origin: bool = False,
        freeze_core_no_grad: bool = False,
    ) -> dict[str, Any]:
        if freeze_core_no_grad:
            with torch.no_grad():
                out = self.core.forward_batch(
                    pts_list,
                    phys_list,
                    flags_list,
                    apex_list,
                    has_prompt_list,
                    fixed_zero_origin=fixed_zero_origin,
                )
        else:
            out = self.core.forward_batch(
                pts_list,
                phys_list,
                flags_list,
                apex_list,
                has_prompt_list,
                fixed_zero_origin=fixed_zero_origin,
            )
        d2_pt = out['student_d2'][out['student_inv_pt_v2']]
        f3_pt = out['student_f3'][out['student_inv_pt_v3']]
        out.update(
            self.trait_head(
                out['pt_hidden_128'],
                d2_pt,
                f3_pt,
                out['pt_in'][:, :14],
                out['geo_ms0_pt'],
            )
        )
        return out


class SylvaOmniLiteOnnxWrapperV15(nn.Module):
    """Static-op ONNX opset-17 exportable forward for ``SylvaOmniLiteV15``."""

    def __init__(self, student: SylvaOmniLiteV15):
        super().__init__()
        self.core = student.core
        self.trait_head = student.trait_head
        self.v0 = float(student.v0)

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
        inv_pt_v2 = inv_1to2[inv_pt_v1]
        inv_pt_v3 = inv_2to3[inv_pt_v2]
        geo_ms0_pt = geo_ms0[inv_pt_v0]
        fine_off = (pts_raw - v_xyz0[inv_pt_v0]) / self.v0
        h = c.pt_mlp(torch.cat((d0[inv_pt_v0], d1[inv_pt_v1], fine_off, pt_in, geo_ms0_pt), dim=-1))

        sem10_logits = c.sem10_head(h)
        st = c.stem_res_head(h)
        bs = c.base_head(h)
        apx = c.apex_head(h)
        traits = self.trait_head(h, d2[inv_pt_v2], f3[inv_pt_v3], pt_in[:, :14], geo_ms0_pt)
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
            traits['species_logits'],
            traits['dbh_raw'],
            traits['crown_pred'],
        )


def onnx_io_names_v15() -> tuple[list[str], list[str], dict]:
    """Return input names, output names, and dynamic axes for ``SylvaOmniLiteOnnxWrapperV15``."""
    in_names, out14, dyn = onnx_io_names_v14()
    out15 = list(out14) + ['species_logits', 'dbh_pred', 'crown_pred']
    dyn15 = dict(dyn)
    for k in ('species_logits', 'dbh_pred', 'crown_pred'):
        dyn15[k] = {0: 'N'}
    return in_names, out15, dyn15
