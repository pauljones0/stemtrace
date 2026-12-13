"""End-to-end tests for Phase 10 (`v14`) / `stemtrace 2.0.0` (C99 kernels, 6-stratum CQR, 40deg cliff tomography, zero-PyTorch ONNX + CLI)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import laspy
import numpy as np
import pyarrow.parquet as pq
from pyproj import CRS

from scipy.spatial import cKDTree

from stemtrace import __version__
from stemtrace.models.inference import cluster_panoptic_lite_v14, predict_omni_tile_v14
from stemtrace.models.onnx_runtime import (
    SylvaOmniLiteV14OnnxRunner,
    build_point_features_v14_np,
    default_cqr_v14_json_path,
    default_lite_v14_int8_onnx_path,
    default_lite_v14_onnx_path,
    pack_onnx_feed_dict_v14,
)
from stemtrace.physics.conformal_cqr_v14 import (
    STRATA_V14,
    apply_normalized_cqr_v14,
    compute_sigma_phys_v14,
    fit_normalized_cqr_v14,
    fuse_multiepoch_fisher_v14,
    mondrian_stratum_v14,
)
from stemtrace.physics.dl_fusion_v14 import adapt_omni_preds_for_fusion_v14
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv
from stemtrace.physics.kernels import reconstruct_crop_rays
from stemtrace.physics.kernels_v14 import c99_v14_available
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11
from stemtrace.physics.stem_tracer_v14 import trace_stem_v14
from stemtrace.physics.synthetic_structures_v13 import (
    _apply_als_ray_attributes_to_structs,
    make_building,
    make_fire_lookout_tower,
    simulate_multi_sensor_and_cliff_v13,
)
from stemtrace.physics.synthetic_structures_v14 import inject_synthetic_structures_v14
from stemtrace.pipeline import run_tallest_tree

ROOT = Path(__file__).resolve().parents[2]


def _cli_exe() -> list[str]:
    exe = Path(sys.executable).with_name('stemtrace')
    return [str(exe)] if exe.exists() else [sys.executable, '-m', 'stemtrace']


def _build_norm_phys_flags(
    n: int,
    rn: np.ndarray | None = None,
    nr: np.ndarray | None = None,
    inten_pct: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    has_r = 1.0 if (nr is not None and float(np.max(nr)) > 1.01) else 0.0
    if has_r > 0.5 and rn is not None and nr is not None:
        nr_f = np.maximum(nr.astype(np.float32), 1.0)
        rn_f = np.clip(rn.astype(np.float32), 1.0, nr_f)
    else:
        rn_f = np.ones(n, dtype=np.float32)
        nr_f = np.ones(n, dtype=np.float32)
    has_i = 1.0 if (inten_pct is not None and float(np.ptp(inten_pct)) > 1e-4) else 0.0
    ip = (
        np.clip(inten_pct.astype(np.float32), 0.0, 1.0)
        if (has_i > 0.5 and inten_pct is not None)
        else np.full(n, 0.5, dtype=np.float32)
    )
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


def _simulate_steep_cliff_ray_cloud(
    rng: np.random.Generator,
    *,
    root_uv: tuple[float, float],
    slope_deg: float,
    h_true: float,
    z_base: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate calibrated 6-DOF ray point cloud on a 40-deg cliff with a 21.5-deg leaning stem."""
    rx, ry = root_uv
    slope_tan = math.tan(math.radians(slope_deg))
    gz_r = z_base + slope_tan * rx
    apex_z = gz_r + h_true
    ax, ay = 0.0, 0.0
    sensor_origin = np.array([rx - 18.0, -30.0, apex_z + 180.0], dtype=np.float64)
    sensor_vel = np.array([0.0, 60.0, 0.0], dtype=np.float64)
    t0 = 1000.0
    pts_rows: list[list[float]] = []
    intens_rows: list[float] = []

    def gnd_z(x: float, y: float) -> float:
        del y
        return z_base + slope_tan * x

    gx = rng.uniform(-20.0, 20.0, size=900)
    gy = rng.uniform(-20.0, 20.0, size=900)
    ts = t0 + np.linspace(0.0, 0.9, len(gx))
    for k in range(len(gx)):
        t = float(ts[k])
        S = sensor_origin + (t - t0) * sensor_vel
        gx_k, gy_k = float(gx[k]), float(gy[k])
        gz_h = gnd_z(gx_k, gy_k)
        hits: list[tuple[float, float, float, int, float]] = []
        for z_c in np.linspace(apex_z - 0.25 * h_true, apex_z - 0.5, 6):
            f = (apex_z - z_c) / h_true
            cx_f, cy_f = rx * f, ry * f
            frac = (z_c - S[2]) / (gz_h - S[2])
            px, py = S[0] + frac * (gx_k - S[0]), S[1] + frac * (gy_k - S[1])
            r_cr = 0.7 + 2.8 * min(1.0, (apex_z - z_c) / (0.30 * h_true))
            if math.hypot(px - cx_f, py - cy_f) <= r_cr and rng.random() < 0.45:
                hits.append((px, py, z_c, 5, 450.0))
                break
        hit_bole = False
        for zc in np.linspace(gz_r + 1.5, gz_r + 0.75 * h_true, 12):
            f = (apex_z - zc) / h_true
            bx, by = rx * f, ry * f
            frac = (zc - S[2]) / (gz_h - S[2])
            px, py = S[0] + frac * (gx_k - S[0]), S[1] + frac * (gy_k - S[1])
            if math.hypot(px - bx, py - by) <= 0.45:
                hits.append((px, py, zc, 5, 1400.0))
                hit_bole = True
                break
        if not hit_bole:
            hits.append((gx_k, gy_k, gz_h + float(rng.normal(0.0, 0.03)), 2, 1000.0))
        hits.sort(key=lambda it: -it[2])
        n_ret = len(hits)
        for ri, (hx, hy, hz, hc, hi) in enumerate(hits, start=1):
            pts_rows.append([hx, hy, hz, float(hc), float(n_ret), float(ri), 101.0, t])
            intens_rows.append(hi)

    for a_i in range(18):
        t = t0 + 0.92 + 0.02 * a_i
        S = sensor_origin + (t - t0) * sensor_vel
        z_a = apex_z - 0.08 * a_i
        px_a, py_a = ax + float(rng.normal(0.0, 0.16)), ay + float(rng.normal(0.0, 0.16))
        vx, vy, vz = px_a - S[0], py_a - S[1], z_a - S[2]
        s_g = (z_base + slope_tan * S[0] - S[2]) / (vz - slope_tan * vx)
        gx_h, gy_h = S[0] + s_g * vx, S[1] + s_g * vy
        pts_rows.append([px_a, py_a, z_a, 5.0, 2.0, 1.0, 101.0, t])
        intens_rows.append(650.0)
        pts_rows.append([gx_h, gy_h, gnd_z(gx_h, gy_h), 2.0, 2.0, 2.0, 101.0, t])
        intens_rows.append(1000.0)

    for b_i, zc in enumerate(np.linspace(gz_r + 1.2, gz_r + 0.78 * h_true, 52)):
        t = t0 + 1.30 + 0.02 * b_i
        S = sensor_origin + (t - t0) * sensor_vel
        f = (apex_z - zc) / h_true
        bx = rx * f + float(rng.normal(0.0, 0.04))
        by = ry * f + float(rng.normal(0.0, 0.04))
        vx, vy, vz = bx - S[0], by - S[1], zc - S[2]
        pts_rows.append([bx + 0.12 * vx / abs(vz), by + 0.12 * vy / abs(vz), zc + 0.7, 5.0, 2.0, 1.0, 101.0, t])
        intens_rows.append(430.0)
        pts_rows.append([bx, by, zc, 5.0, 2.0, 2.0, 101.0, t])
        intens_rows.append(1450.0)

    return np.asarray(pts_rows, dtype=np.float64), np.asarray(intens_rows, dtype=np.float64)


def _make_stand_with_55m_tower_and_38m_conifer(
    origin_x: float = 482000.0,
    origin_y: float = 5402000.0,
    seed: int = 1014,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tan_sl = math.tan(math.radians(14.0))
    gx, gy = np.meshgrid(np.linspace(-26.0, 26.0, 48), np.linspace(-26.0, 26.0, 48))
    gx, gy = gx.ravel(), gy.ravel()
    gz = 240.0 + gx * tan_sl + rng.normal(0.0, 0.04, size=len(gx))
    g_xyz = np.column_stack((gx, gy, gz))

    trees = [
        (-14.0, -8.0, 38.0, 1.5),
        (-14.0, 12.0, 24.0, 0.9),
    ]
    tr_xyz_l, tr_sem_l, tr_rn_l, tr_nr_l, tr_int_l = [], [], [], [], []
    for ti, (ax, ay, h_m, lean_u) in enumerate(trees, start=1):
        root_u = ax + lean_u
        root_z = 240.0 + root_u * tan_sl
        apex_z = root_z + h_m
        tv_b = np.linspace(0.02, 0.78, 400)
        bx = ax * tv_b + root_u * (1.0 - tv_b) + rng.normal(0.0, 0.14, size=len(tv_b))
        by = ay + rng.normal(0.0, 0.14, size=len(tv_b))
        bz = root_z + tv_b * h_m
        tr_xyz_l.append(np.column_stack((bx, by, bz)))
        tr_sem_l.append(np.ones(len(tv_b), dtype=np.int8))
        tr_rn_l.append(rng.choice([2.0, 3.0], size=len(tv_b)).astype(np.float32))
        tr_nr_l.append(np.full(len(tv_b), 3.0, dtype=np.float32))
        tr_int_l.append(rng.uniform(0.45, 0.72, size=len(tv_b)).astype(np.float32))

        n_c = 2800 if ti == 1 else 1600
        tv_c = rng.uniform(0.24, 0.996, size=n_c)
        r_max = np.maximum(0.85, 4.8 * np.sin(np.pi * np.clip((tv_c - 0.18) / 0.85, 0.0, 1.0)) + 0.65)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=n_c)
        rr = (rng.uniform(0.10, 1.0, size=n_c) ** 0.65) * r_max
        cx = np.append(ax * tv_c + root_u * (1.0 - tv_c) + rr * np.cos(ang), ax)
        cy = np.append(ay + rr * np.sin(ang), ay)
        cz = np.append(np.minimum(root_z + tv_c * h_m + rng.normal(0.0, 0.25, size=n_c), apex_z), apex_z)
        tr_xyz_l.append(np.column_stack((cx, cy, cz)))
        tr_sem_l.append(np.full(len(cx), 2, dtype=np.int8))
        tr_rn_l.append(np.ones(len(cx), dtype=np.float32))
        tr_nr_l.append(rng.choice([1.0, 2.0, 3.0], size=len(cx)).astype(np.float32))
        tr_int_l.append(rng.uniform(0.32, 0.56, size=len(cx)).astype(np.float32))

    host_xyz = np.vstack([g_xyz] + tr_xyz_l)
    host_sem = np.concatenate([np.zeros(len(g_xyz), dtype=np.int8)] + tr_sem_l)
    host_rn = np.concatenate([np.full(len(g_xyz), 2.0, dtype=np.float32)] + tr_rn_l)
    host_nr = np.concatenate([np.full(len(g_xyz), 2.0, dtype=np.float32)] + tr_nr_l)
    host_int = np.concatenate([rng.uniform(0.18, 0.38, size=len(g_xyz)).astype(np.float32)] + tr_int_l)

    tower = make_fire_lookout_tower(13.0, 9.0, 240.0 + 13.0 * tan_sl, height_m=55.0, density_scale=0.55, rng=rng)
    bldg = make_building(13.0, -11.0, 240.0 + 13.0 * tan_sl, width_x_m=9.0, width_y_m=7.5, wall_h_m=5.5, roof_h_m=3.2, density_scale=0.50, rng=rng)
    s_xyz = np.vstack((tower['xyz'], bldg['xyz']))
    s_sem = np.concatenate((tower['sem'], bldg['sem']))
    is_solid = np.concatenate((np.zeros(len(tower['xyz']), dtype=bool), np.ones(len(bldg['xyz']), dtype=bool)))
    rn_s, nr_s, inten_s, keep_h = _apply_als_ray_attributes_to_structs(
        s_xyz, host_xyz, host_sem, is_solid_footprint_mask=is_solid, scan_angle_deg=12.0, fly_az_rad=0.0, rng=rng,
    )

    all_xyz = np.vstack((host_xyz[keep_h], s_xyz))
    all_sem = np.concatenate((host_sem[keep_h], s_sem))
    all_rn = np.concatenate((host_rn[keep_h], rn_s))
    all_nr = np.concatenate((host_nr[keep_h], nr_s))
    all_int = np.concatenate((host_int[keep_h], inten_s))
    n_pts = len(all_xyz)

    cls_las = np.where(all_sem == 0, 2, np.where(all_sem >= 4, 6, 1)).astype(np.float64)
    rn = np.clip(all_rn.astype(np.float64), 1.0, 4.0)
    nr = np.clip(np.maximum(all_nr.astype(np.float64), rn), 1.0, 4.0)
    ps_id = np.where((np.arange(n_pts) % 2) == 0, 401.0, 402.0)
    gps_t = np.where(ps_id == 401.0, 7000.0, 8000.0) + np.arange(n_pts, dtype=np.float64) * 0.001
    inten = np.clip(all_int.astype(np.float64) * 1000.0, 10.0, 1000.0)

    pts8 = np.column_stack((
        all_xyz[:, 0] + origin_x,
        all_xyz[:, 1] + origin_y,
        all_xyz[:, 2],
        cls_las,
        nr,
        rn,
        ps_id,
        gps_t,
    ))
    return pts8, inten


def _write_laz(path: Path, pts: np.ndarray, inten: np.ndarray, epsg: int = 3157) -> None:
    hdr = laspy.LasHeader(point_format=6, version='1.4')
    hdr.offsets = np.floor(np.min(pts[:, :3], axis=0))
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.add_crs(CRS.from_epsg(epsg))
    las = laspy.LasData(hdr)
    las.x = pts[:, 0]
    las.y = pts[:, 1]
    las.z = pts[:, 2]
    las.classification = np.clip(pts[:, 3], 0, 255).astype(np.uint8)
    las.number_of_returns = np.clip(pts[:, 4], 1, 15).astype(np.uint8)
    las.return_number = np.clip(pts[:, 5], 1, 15).astype(np.uint8)
    las.point_source_id = np.clip(pts[:, 6], 0, 65535).astype(np.uint16)
    las.gps_time = pts[:, 7]
    las.intensity = np.clip(inten, 0, 65535).astype(np.uint16)
    las.write(str(path))


class TestV14E2E(unittest.TestCase):
    def test_01_c99_kernels_numpy_parity_all_64_tensors(self) -> None:
        self.assertTrue(c99_v14_available(), '_v14_kernels.so must be compiled and loadable')
        rng = np.random.default_rng(1401)
        n = 25000
        pts = np.column_stack((
            rng.uniform(0.0, 48.0, n),
            rng.uniform(0.0, 48.0, n),
            rng.uniform(0.0, 62.0, n),
        )).astype(np.float32)
        phys, flgs = _build_norm_phys_flags(n, inten_pct=rng.uniform(0.0, 1.0, n))
        ap = np.array([24.0, 24.0, 58.0], dtype=np.float32)

        f_c99 = pack_onnx_feed_dict_v14(pts, phys, flgs, ap, has_prompt=1.0, v0=0.05, use_c99=True)
        f_np = pack_onnx_feed_dict_v14(pts, phys, flgs, ap, has_prompt=1.0, v0=0.05, use_c99=False)
        self.assertEqual(len(f_c99), 64)
        self.assertEqual(set(f_c99.keys()), set(f_np.keys()))
        for k in f_c99:
            a, b = f_c99[k], f_np[k]
            self.assertEqual(a.shape, b.shape, f'Shape mismatch on {k}')
            if np.issubdtype(a.dtype, np.floating):
                md = float(np.max(np.abs(a - b))) if a.size else 0.0
                self.assertLess(md, 1e-5, f'Float parity diff {md} on {k}')
            else:
                self.assertTrue(np.array_equal(a, b), f'Exact integer mismatch on {k}')

    def test_02_6_stratum_mondrian_cqr_and_fisher_shrinkage(self) -> None:
        self.assertNotIn('torch', sys.modules)
        rng = np.random.default_rng(1402)
        yt_l, hp_l, sp_l, slp_l, vis_l = [], [], [], [], []
        specs = [
            (5.0, 0.85, 0.45),
            (6.0, 0.15, 0.70),
            (22.0, 0.82, 0.65),
            (24.0, 0.18, 1.05),
            (40.0, 0.80, 1.25),
            (42.0, 0.14, 2.10),
        ]
        for slp_m, vis_m, noise_s in specs:
            for _ in range(180):
                h_t = float(rng.uniform(18.0, 72.0))
                slp = float(slp_m + rng.uniform(-2.0, 2.0))
                vis = float(np.clip(vis_m + rng.uniform(-0.08, 0.08), 0.0, 1.0))
                sp = compute_sigma_phys_v14(
                    h_m=h_t,
                    sigma_dtm_m=0.15 if slp < 15.0 else 0.45,
                    posterior_std_m=noise_s,
                    slope_deg=slp,
                    lower_bole_vis_frac=vis,
                    lean_deg=2.0 if slp < 15.0 else 16.0,
                )
                err = float(rng.normal(0.0, 0.42 * sp))
                yt_l.append(h_t)
                hp_l.append(h_t + err)
                sp_l.append(sp)
                slp_l.append(slp)
                vis_l.append(vis)

        cal = fit_normalized_cqr_v14(
            np.asarray(yt_l), np.asarray(hp_l), np.asarray(sp_l), np.asarray(slp_l), np.asarray(vis_l),
            alpha=0.05, min_regime_n=40, sigma_floor=0.18,
        )
        self.assertEqual(set(cal['regime_q'].keys()), set(STRATA_V14))
        self.assertGreaterEqual(float(cal['cal_emp_coverage']), 0.93)
        self.assertLess(cal['regime_q']['flat_clean'] * min(sp_l) * 2.0, 4.0)

        self.assertEqual(mondrian_stratum_v14(8.0, 0.75), 'flat_clean')
        self.assertEqual(mondrian_stratum_v14(41.0, 0.12), 'steep_occluded')

        sp_st = compute_sigma_phys_v14(h_m=75.0, sigma_dtm_m=0.65, posterior_std_m=1.1, slope_deg=44.0, lower_bole_vis_frac=0.15, lean_deg=22.0)
        self.assertGreater(sp_st, 2.0)
        lo1, hi1, w1 = apply_normalized_cqr_v14(42.0, sp_st, cal, slope_deg=42.0, lower_bole_vis_frac=0.20)
        lo2, hi2, w2 = apply_normalized_cqr_v14(42.3, sp_st * 0.95, cal, slope_deg=42.0, lower_bole_vis_frac=0.25)
        fres = fuse_multiepoch_fisher_v14(
            [
                {'height_m': 42.0, 'sigma_phys_m': sp_st, 'ci_lo': lo1, 'ci_hi': hi1},
                {'height_m': 42.3, 'sigma_phys_m': sp_st * 0.95, 'ci_lo': lo2, 'ci_hi': hi2},
            ],
            cqr_cal=cal,
            slope_deg=42.0,
            lower_bole_vis_frac=0.25,
        )
        self.assertLess(float(fres['ciw_m']), min(float(w1), float(w2)))

    def test_03_steep_cliff_21deg_lean_40deg_slope_tomography(self) -> None:
        rng = np.random.default_rng(1403)
        h_t = 36.0
        gx, gy = np.meshgrid(np.linspace(-20.0, 20.0, 50), np.linspace(-20.0, 20.0, 50), indexing='ij')
        g_xyz = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)))
        zs = np.linspace(0.3, 28.0, 900)
        st_xyz = np.column_stack((rng.normal(0.0, 0.12, len(zs)), rng.normal(0.0, 0.12, len(zs)), zs))
        zc = rng.uniform(0.28 * h_t, h_t, 3600)
        rr = np.sqrt(rng.random(len(zc))) * (0.6 + 2.8 * (h_t - zc) / h_t)
        th = rng.uniform(0.0, 2.0 * math.pi, len(zc))
        lf_xyz = np.column_stack((rr * np.cos(th), rr * np.sin(th), zc))
        xyz = np.vstack((g_xyz, st_xyz, lf_xyz))
        sem = np.concatenate((np.zeros(len(g_xyz), np.int32), np.ones(len(st_xyz), np.int32), np.full(len(lf_xyz), 2, np.int32)))
        inst = np.concatenate((np.full(len(g_xyz), -1, np.int32), np.ones(len(st_xyz) + len(lf_xyz), np.int32)))
        sim = simulate_multi_sensor_and_cliff_v13(
            xyz,
            sem=sem,
            inst=inst,
            tree_ids=np.array([1], np.int32),
            tree_apices=np.array([[0.0, 0.0, h_t]]),
            tree_bases=np.array([[0.0, 0.0, 0.0]]),
            sensor_mode='uls',
            slope_deg=40.0,
            upslope_az_rad=0.0,
            lean_downslope_deg=20.0,
            rng=rng,
        )
        pts8 = sim['points']
        apx = sim['tree_apices'][0]
        bas = sim['tree_bases'][0]
        true_h = float(apx[2] - bas[2])

        rays = reconstruct_crop_rays(pts8)
        sp = rays['points']
        n = len(sp)
        _, nn = cKDTree(sim['xyz']).query(sp[:, :3], k=1)
        sm = sim['sem'][nn]
        s10 = np.zeros((n, 10), np.float32)
        s10[sm == 0, 0] = 0.94
        s10[sm == 1, 1] = 0.92
        s10[sm == 2, 2] = 0.90
        fz = np.clip((apx[2] - sp[:, 2]) / max(true_h, 1.0), 0.0, 1.0)
        raw = {
            'sem10_probs': s10,
            'inst_prob': np.where(sm >= 1, 0.94, 0.04).astype(np.float32),
            'stem_xy': np.column_stack((apx[0] * (1.0 - fz) + bas[0] * fz, apx[1] * (1.0 - fz) + bas[1] * fz)).astype(np.float32),
            'sigma_stem': np.full(n, 0.35, np.float32),
            'base_xy': np.broadcast_to(bas[:2][None, :], (n, 2)).astype(np.float32),
            'sigma_base': np.full(n, 0.45, np.float32),
            'apex_xyz': np.broadcast_to(apx[None, :], (n, 3)).astype(np.float32),
            'sigma_apex': np.full(n, 0.40, np.float32),
            'p_ground_std': np.full(n, 0.03, np.float32),
            'p_wood_std': np.full(n, 0.03, np.float32),
            'p_inst_std': np.full(n, 0.03, np.float32),
        }
        omni = adapt_omni_preds_for_fusion_v14(raw, raw_xyz=sp[:, :3], pts_metric=sp[:, :3], apex_metric=apx)
        vol, pv = build_conical_beer_lambert_v11(
            rays, (float(apx[0]), float(apx[1])), np.array([1.0, 0.0]),
            float(apx[2]), float(np.percentile(sp[:, 2], 1.0)), half_xy_m=22.0, use_c99=True,
        )
        res = trace_stem_v14(
            vol, rays, pass_vols=pv, omni_preds=omni, apply_tip_bias=False, use_c99=True, max_lean_deg=24.0,
        )
        gz_nadir, _, _ = eval_dtm_at_uv(res['_dtm_res'], 0.0, 0.0, respect_domain=False)
        nadir_h = float(apx[2]) - float(gz_nadir[0])

        self.assertEqual(float(res['eff_lean_limit_deg']), 24.0)
        self.assertGreaterEqual(float(res['lean_deg']), 18.0)
        self.assertGreaterEqual(float(res['lean_m']), 11.0)
        self.assertLess(abs(float(res['posterior_height_map_m']) - true_h), 0.8)
        self.assertLess(math.hypot(float(res['root_xy'][0]) - float(bas[0]), float(res['root_xy'][1]) - float(bas[1])), 1.0)
        self.assertLess(abs(float(res['height_m']) - true_h), 0.50 * abs(nadir_h - true_h))

    def test_04_onnx_zero_torch_discriminates_tower_and_cpu_latency_audit(self) -> None:
        onnx_p = default_lite_v14_onnx_path()
        i8_p = default_lite_v14_int8_onnx_path()
        cqr_p = default_cqr_v14_json_path()
        self.assertTrue(onnx_p.exists(), f'Missing shipped ONNX: {onnx_p}')
        self.assertTrue(i8_p.exists(), f'Missing shipped INT8 ONNX: {i8_p}')
        self.assertTrue(cqr_p.exists(), f'Missing shipped CQR: {cqr_p}')
        self.assertLessEqual(onnx_p.stat().st_size / (1024 * 1024), 35.0)
        self.assertLessEqual(i8_p.stat().st_size / (1024 * 1024), 15.0)
        self.assertNotIn('torch', sys.modules)

        # Discrimination test on conifer + lookout tower + building + truck
        rng = np.random.default_rng(1404)
        gx, gy = np.meshgrid(np.linspace(-22.0, 22.0, 36), np.linspace(-22.0, 22.0, 36))
        g_xyz = np.column_stack((gx.ravel(), gy.ravel(), 0.08 * gx.ravel()))
        zb = 0.08 * (-10.0)
        z_b = np.linspace(0.4, 24.0, 360)
        bole = np.column_stack((-10.0 + rng.normal(0.0, 0.14, len(z_b)), -10.0 + rng.normal(0.0, 0.14, len(z_b)), zb + z_b))
        fz = rng.uniform(0.24, 0.995, 1600)
        rr = np.sqrt(rng.random(1600)) * np.maximum(0.25, 3.0 * (1.0 - fz) + 0.3)
        th = rng.uniform(0.0, 2.0 * np.pi, 1600)
        leaf = np.column_stack((-10.0 + rr * np.cos(th), -10.0 + rr * np.sin(th), zb + fz * 32.0))
        xyz = np.vstack((g_xyz, bole, leaf))
        sem = np.concatenate((np.zeros(len(g_xyz), np.int8), np.ones(len(bole), np.int8), np.full(len(leaf), 2, np.int8)))
        inst = np.concatenate((np.full(len(g_xyz), -1, np.int32), np.ones(len(bole) + len(leaf), np.int32)))
        scene = inject_synthetic_structures_v14(
            xyz, sem=sem, inst=inst, tree_ids=np.array([1], np.int32),
            tree_bases=np.array([[-10.0, -10.0, zb]]), tree_apices=np.array([[-10.0, -10.0, zb + 32.0]]),
            force_types=('fire_lookout_tower', 'building', 'semi_truck'), min_height_m=28.0, max_height_m=48.0, density_scale=0.55, rng=rng,
        )
        phys, flgs = _build_norm_phys_flags(len(scene['xyz']), scene['ret_num'], scene['num_ret'], scene['inten_pct'])
        runner = SylvaOmniLiteV14OnnxRunner(onnx_p, providers=['CPUExecutionProvider'])
        out = predict_omni_tile_v14(scene['xyz'], phys, flgs, has_prompt=0.0, runner=runner, tta_folds=1)
        probs = out['sem10_probs']
        m_tree = np.isin(scene['sem'], (1, 2))
        m_struct = scene['sem'] >= 4
        self.assertGreater(float((probs[m_tree, 1] + probs[m_tree, 2]).mean()), 0.55)
        self.assertGreater(float(probs[m_struct, 4:10].sum(axis=-1).mean()), 0.55)
        pan = cluster_panoptic_lite_v14(scene['xyz'], probs, out['seed_prob'], out['center_off_xyz'], out['emb16'])
        self.assertGreaterEqual(len(pan['clusters']), 1)
        self.assertLess(np.hypot(pan['clusters'][0]['apex_xyz'][0] - (-10.0), pan['clusters'][0]['apex_xyz'][1] - (-10.0)), 6.0)

        # 40k-pt realistic conifer forest CPU latency & parity audit (C99 packer + FP32 ONNX + INT8 ONNX)
        n_b = 40000
        gx_f = rng.uniform(0.0, 42.0, 10000)
        gy_f = rng.uniform(0.0, 42.0, 10000)
        gz_f = np.maximum(0.0, 1.0 + 0.06 * gx_f + 0.04 * gy_f + rng.normal(0.0, 0.08, 10000))
        pts_chunks = [np.column_stack((gx_f, gy_f, gz_f))]
        nr_chunks = [rng.choice([1.0, 2.0, 3.0], size=10000, p=[0.5, 0.35, 0.15])]
        rn_chunks = [nr_chunks[0].copy()]
        in_chunks = [rng.uniform(0.15, 0.45, 10000)]
        tree_specs = [
            (21.0, 21.0, 46.0),
            (10.0, 12.0, 34.0),
            (32.0, 11.0, 38.0),
            (11.0, 31.0, 30.0),
            (31.0, 32.0, 36.0),
            (22.0, 10.0, 28.0),
        ]
        for tx, ty, th_m in tree_specs:
            gz_t = 1.0 + 0.06 * tx + 0.04 * ty
            z_tr = np.linspace(0.3, 0.78 * th_m, 900)
            tr_pts = np.column_stack((tx + rng.normal(0.0, 0.14, 900), ty + rng.normal(0.0, 0.14, 900), gz_t + z_tr))
            fz_t = rng.uniform(0.22, 0.995, 4100)
            rr_t = np.sqrt(rng.random(4100)) * np.maximum(0.25, 3.4 * (1.0 - fz_t) + 0.35)
            th_t = rng.uniform(0.0, 2.0 * np.pi, 4100)
            lf_pts = np.column_stack((tx + rr_t * np.cos(th_t), ty + rr_t * np.sin(th_t), gz_t + fz_t * th_m))
            pts_chunks.extend([tr_pts, lf_pts])
            nr_tr = rng.choice([2.0, 3.0], size=900, p=[0.6, 0.4])
            rn_tr = nr_tr.copy()
            nr_lf = rng.choice([1.0, 2.0, 3.0], size=4100, p=[0.4, 0.4, 0.2])
            rn_lf = np.clip(np.ceil(rng.uniform(0.1, 1.0, 4100) * nr_lf), 1.0, nr_lf)
            nr_chunks.extend([nr_tr, nr_lf])
            rn_chunks.extend([rn_tr, rn_lf])
            in_chunks.extend([rng.uniform(0.35, 0.70, 900), rng.uniform(0.50, 0.95, 4100)])
        pts_b = np.vstack(pts_chunks).astype(np.float32)
        ph_b, fl_b = _build_norm_phys_flags(n_b, np.concatenate(rn_chunks), np.concatenate(nr_chunks), np.concatenate(in_chunks))
        ap_b = np.array([21.0, 21.0, 48.0], dtype=np.float32)

        _ = runner.predict_crop(pts_b, ph_b, fl_b, ap_b, has_prompt=1.0, v0=0.05, use_c99=True)
        t_pack, t_ort, t_tot = [], [], []
        for _ in range(3):
            t0 = time.perf_counter()
            fd = pack_onnx_feed_dict_v14(pts_b, ph_b, fl_b, ap_b, has_prompt=1.0, v0=0.05, use_c99=True)
            t1 = time.perf_counter()
            out_fp = runner.session.run(None, fd)
            t2 = time.perf_counter()
            t_pack.append((t1 - t0) * 1000.0)
            t_ort.append((t2 - t1) * 1000.0)
            t_tot.append((t2 - t0) * 1000.0)

        runner_i8 = SylvaOmniLiteV14OnnxRunner(i8_p, providers=['CPUExecutionProvider'])
        _ = runner_i8.session.run(None, fd)
        t_i8 = []
        for _ in range(3):
            t0 = time.perf_counter()
            out_i8 = runner_i8.session.run(None, fd)
            t_i8.append((time.perf_counter() - t0) * 1000.0)
        int8_agree = float(np.mean(np.argmax(out_i8[0], axis=-1) == np.argmax(out_fp[0], axis=-1)))
        self.assertGreater(int8_agree, 0.90)

        audit = {
            'n_points': n_b,
            'size_fp32_mb': round(onnx_p.stat().st_size / (1024 * 1024), 3),
            'size_int8_mb': round(i8_p.stat().st_size / (1024 * 1024), 3),
            'c99_pack_ms_median': round(float(np.median(t_pack)), 2),
            'fp32_ort_ms_median': round(float(np.median(t_ort)), 2),
            'fp32_total_ms_median': round(float(np.median(t_tot)), 2),
            'int8_ort_ms_median': round(float(np.median(t_i8)), 2),
            'int8_sem10_argmax_agree': round(int8_agree, 4),
            'fp32_pts_per_sec': round(n_b / (float(np.median(t_tot)) / 1000.0), 1),
        }
        out_audit = ROOT / 'outputs' / 'phase10_v14' / 'cpu_latency_audit_v14.json'
        out_audit.parent.mkdir(parents=True, exist_ok=True)
        out_audit.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        self.assertNotIn('torch', sys.modules)

    def test_05_tallest_and_scan_cli_reject_55m_tower_select_38m_conifer(self) -> None:
        self.assertTrue(default_lite_v14_onnx_path().exists())
        self.assertNotIn('torch', sys.modules)
        pts8, inten = _make_stand_with_55m_tower_and_38m_conifer(seed=1014)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            laz_p = td / 'wui_55m_tower_stand.laz'
            _write_laz(laz_p, pts8, inten, epsg=3157)

            res_api = run_tallest_tree(
                laz_p, out_dir=td / 'out_api', json_out=td / 'tall_api.json',
                model='auto', backend='onnx', detect='panoptic', crop_half_xy_m=22.0, min_height_m=18.0,
            )
            self.assertNotIn('torch', sys.modules)
            self.assertEqual(res_api['version'], __version__)
            self.assertIn(res_api['mode_used'], ('sylva-omni-v2-onnx', 'sylva-omni-v3-onnx'))
            self.assertEqual(res_api['status'], 'verified_tree_found')
            self.assertGreaterEqual(int(res_api['n_rejected_structures']), 1)
            self.assertTrue(res_api['false_tree_prevented'])
            t_best = res_api['tallest_tree']
            self.assertIsNotNone(t_best)
            self.assertGreater(float(t_best['height_m']), 32.0)
            self.assertLess(float(t_best['height_m']), 43.0)
            self.assertLess(float(t_best['height_m']), float(res_api['max_rejected_structure_height_m']))
            ci_lo, ci_hi = t_best['ci95_m']
            self.assertTrue(float(ci_lo) < float(t_best['height_m']) < float(ci_hi))

            out_t = td / 'out_tallest_cli'
            proc_t = subprocess.run(
                [*_cli_exe(), 'tallest', str(laz_p), '--out', str(out_t), '--model', 'auto', '--backend', 'onnx', '--detect', 'panoptic', '--min-height', '18.0'],
                cwd=tmp, capture_output=True, text=True, check=True,
            )
            tall_cli = json.loads(proc_t.stdout)
            self.assertIn(tall_cli['mode_used'], ('sylva-omni-v2-onnx', 'sylva-omni-v3-onnx'))
            self.assertTrue(tall_cli['false_tree_prevented'])
            self.assertLess(float(tall_cli['tallest_tree']['height_m']), 43.0)

            out_s = td / 'out_scan_cli'
            proc_s = subprocess.run(
                [*_cli_exe(), 'scan', str(laz_p), '--out', str(out_s), '--model', 'auto', '--backend', 'onnx', '--detect', 'panoptic', '--min-height', '18.0'],
                cwd=tmp, capture_output=True, text=True, check=True,
            )
            scan_cli = json.loads(proc_s.stdout)
            self.assertIn(scan_cli['mode_used'], ('sylva-omni-v2-onnx', 'sylva-omni-v3-onnx'))
            self.assertGreaterEqual(int(scan_cli['n_trees']), 1)
            self.assertGreaterEqual(int(scan_cli['n_rejected_structures']), 1)
            self.assertLess(float(scan_cli['tallest_verified_tree']['height_m']), 43.0)
            for fname in ('trees.parquet', 'trees.geojson', 'rejected_structures.geojson', 'stems_3d.geojson', 'trees.csv', 'chm.tif', 'dtm.tif', 'qa_report.html'):
                fp = out_s / fname
                self.assertTrue(fp.exists(), f'Missing deliverable: {fname}')
                self.assertGreater(fp.stat().st_size, 0, f'Empty deliverable: {fname}')
            for row in pq.read_table(str(out_s / 'trees.parquet')).to_pylist():
                self.assertLess(float(row['height_m']), 43.0)
                self.assertTrue(float(row['ci95_lo_m']) < float(row['height_m']) < float(row['ci95_hi_m']))


if __name__ == '__main__':
    unittest.main()
