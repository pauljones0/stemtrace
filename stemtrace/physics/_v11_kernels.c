/* C99 accelerated kernels for Phase 6 (`stem_tracer_v10`) ray marching, DP & trilinear evaluation. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int clip_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/*
 * Single-pass Beer-Lambert ray marcher + pass-split (P <= 6) accumulator + per-point T_pt.
 *
 * All arrays are row-major C contiguous:
 *   pts_uv: (n_pts, 2) float64
 *   pts_z:  (n_pts,) float64
 *   pts_non_gnd: (n_pts,) uint8
 *   pts_wood_w:  (n_pts,) float64
 *   pts_absorb:  (n_pts,) float64   [0..1 absorbed beam fraction]
 *   pts_pass:    (n_pts,) int32
 *   pts_bucket:  (n_pts,) int32     [0..P-1]
 *   ret_ray_idx: (n_pts,) int32     [-1 if uncalibrated]
 *
 * Output volumes (pre-zeroed by caller or zeroed inside):
 *   n_free, n_hit: (nz, nu, nv) int32
 *   free_pm, hit_pm: (nz, nu, nv) uint32
 *   hit_wood, L_free, A_hit: (nz, nu, nv) float64
 *   sigma_bl: (nz, nu, nv) float32
 *   T_pt: (n_pts,) float64
 *   When P >= 2: *_p arrays have shape (P, nz, nu, nv) with same dtypes.
 */
int c_march_beer_lambert_v10(
    int n_pts,
    int n_rays,
    int nz,
    int nu,
    int nv,
    int P,
    double half_xy_m,
    double dxy,
    double dz,
    double z0,
    double apex_z,
    double ray_z_top,
    const double *pts_uv,
    const double *pts_z,
    const uint8_t *pts_non_gnd,
    const double *pts_wood_w,
    const double *pts_absorb,
    const int32_t *pts_pass,
    const int32_t *pts_bucket,
    const int32_t *ret_ray_idx,
    const double *su,
    const double *sv,
    const double *sz,
    const double *du_dz,
    const double *dv_dz,
    const double *z_bot,
    const int32_t *ray_pass,
    const int32_t *ray_bucket,
    int32_t *n_free,
    uint32_t *free_pm,
    int32_t *n_hit,
    double *hit_wood,
    uint32_t *hit_pm,
    double *L_free,
    double *A_hit,
    float *sigma_bl,
    double *T_pt,
    int32_t *n_free_p,
    double *L_free_p,
    int32_t *n_hit_p,
    double *A_hit_p,
    uint32_t *hit_pm_p
) {
    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    const int64_t vol_stride = (int64_t)nz * uv_stride;

    memset(n_free, 0, (size_t)vol_stride * sizeof(int32_t));
    memset(free_pm, 0, (size_t)vol_stride * sizeof(uint32_t));
    memset(n_hit, 0, (size_t)vol_stride * sizeof(int32_t));
    memset(hit_wood, 0, (size_t)vol_stride * sizeof(double));
    memset(hit_pm, 0, (size_t)vol_stride * sizeof(uint32_t));
    memset(L_free, 0, (size_t)vol_stride * sizeof(double));
    memset(A_hit, 0, (size_t)vol_stride * sizeof(double));
    if (P >= 2) {
        const size_t p_vol = (size_t)P * (size_t)vol_stride;
        if (n_free_p != NULL) memset(n_free_p, 0, p_vol * sizeof(int32_t));
        if (L_free_p != NULL) memset(L_free_p, 0, p_vol * sizeof(double));
        if (n_hit_p != NULL) memset(n_hit_p, 0, p_vol * sizeof(int32_t));
        if (A_hit_p != NULL) memset(A_hit_p, 0, p_vol * sizeof(double));
        if (hit_pm_p != NULL) memset(hit_pm_p, 0, p_vol * sizeof(uint32_t));
    }

    int32_t *ray_head = (int32_t *)calloc((size_t)(n_rays + 1), sizeof(int32_t));
    int32_t *ray_fill = (int32_t *)calloc((size_t)(n_rays > 0 ? n_rays : 1), sizeof(int32_t));
    int32_t *ray_pts = (int32_t *)malloc((size_t)(n_pts > 0 ? n_pts : 1) * sizeof(int32_t));
    if (!ray_head || !ray_fill || !ray_pts) {
        free(ray_head);
        free(ray_fill);
        free(ray_pts);
        return -1;
    }

    for (int i = 0; i < n_pts; i++) {
        int r = ret_ray_idx[i];
        if (r >= 0 && r < n_rays) {
            ray_head[r + 1]++;
        }
    }
    for (int r = 0; r < n_rays; r++) {
        ray_head[r + 1] += ray_head[r];
    }
    for (int i = 0; i < n_pts; i++) {
        int r = ret_ray_idx[i];
        if (r >= 0 && r < n_rays) {
            int pos = ray_head[r] + ray_fill[r]++;
            ray_pts[pos] = i;
        } else if (pts_non_gnd[i]) {
            double pz = pts_z[i];
            int iz = (int)floor((pz - z0) / dz);
            if (iz >= 0 && iz < nz && (z0 + (iz + 0.5) * dz) <= ray_z_top) {
                int iu = (int)nearbyint((pts_uv[2 * i] + half_xy_m) / dxy);
                int iv = (int)nearbyint((pts_uv[2 * i + 1] + half_xy_m) / dxy);
                if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                    int64_t idx = (int64_t)iz * uv_stride + (int64_t)iu * nv + iv;
                    int ps_c = clip_i(pts_pass[i], 0, 30);
                    uint32_t pb = (uint32_t)1 << ps_c;
                    n_hit[idx] += 1;
                    hit_wood[idx] += pts_wood_w[i];
                    hit_pm[idx] |= pb;
                    A_hit[idx] += pts_absorb[i];
                    if (P >= 2) {
                        int b = pts_bucket[i];
                        if (b >= 0 && b < P) {
                            int64_t pidx = (int64_t)b * vol_stride + idx;
                            if (n_hit_p != NULL) n_hit_p[pidx] += 1;
                            if (A_hit_p != NULL) A_hit_p[pidx] += pts_absorb[i];
                            if (hit_pm_p != NULL) hit_pm_p[pidx] |= pb;
                        }
                    }
                }
            }
        }
    }
    free(ray_fill);

    const double half_dz = 0.5 * dz;
    const double dxy_inv = 1.0 / dxy;

    /* Maximum per-ray return list for O(k^2) deduplication; heap fallback if huge */
    for (int r = 0; r < n_rays; r++) {
        int h0 = ray_head[r];
        int h1 = ray_head[r + 1];

        /* 1. Accumulate non-ground hits with exact (ray, voxel) deduplication */
        int uniq_count = 0;
        int64_t stk_vox[64];
        double stk_wood[64];
        double stk_abs[64];
        uint32_t stk_pb[64];
        int32_t stk_bk[64];

        for (int p = h0; p < h1; p++) {
            int i = ray_pts[p];
            if (!pts_non_gnd[i]) {
                continue;
            }
            double pz = pts_z[i];
            int iz = (int)floor((pz - z0) / dz);
            if (iz < 0 || iz >= nz) {
                continue;
            }
            double zk = z0 + (iz + 0.5) * dz;
            if (zk > ray_z_top) {
                continue;
            }
            int iu = (int)nearbyint((pts_uv[2 * i] + half_xy_m) * dxy_inv);
            int iv = (int)nearbyint((pts_uv[2 * i + 1] + half_xy_m) * dxy_inv);
            if (iu < 0 || iu >= nu || iv < 0 || iv >= nv) {
                continue;
            }
            int64_t vidx = (int64_t)iz * uv_stride + (int64_t)iu * nv + iv;
            double ww = pts_wood_w[i];
            double aa = pts_absorb[i];
            int ps_c = clip_i(pts_pass[i], 0, 30);
            uint32_t pb = (uint32_t)1 << ps_c;
            int32_t bk = pts_bucket[i];

            int found = -1;
            for (int u = 0; u < uniq_count && u < 64; u++) {
                if (stk_vox[u] == vidx) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                if (ww > stk_wood[found]) stk_wood[found] = ww;
                if (aa > stk_abs[found]) stk_abs[found] = aa;
                stk_pb[found] |= pb;
            } else if (uniq_count < 64) {
                stk_vox[uniq_count] = vidx;
                stk_wood[uniq_count] = ww;
                stk_abs[uniq_count] = aa;
                stk_pb[uniq_count] = pb;
                stk_bk[uniq_count] = bk;
                uniq_count++;
            } else {
                n_hit[vidx] += 1;
                hit_wood[vidx] += ww;
                hit_pm[vidx] |= pb;
                A_hit[vidx] += aa;
            }
        }
        for (int u = 0; u < uniq_count; u++) {
            int64_t vidx = stk_vox[u];
            n_hit[vidx] += 1;
            hit_wood[vidx] += stk_wood[u];
            hit_pm[vidx] |= stk_pb[u];
            A_hit[vidx] += stk_abs[u];
            if (P >= 2) {
                int b = stk_bk[u];
                if (b >= 0 && b < P) {
                    int64_t pidx = (int64_t)b * vol_stride + vidx;
                    if (n_hit_p != NULL) n_hit_p[pidx] += 1;
                    if (A_hit_p != NULL) A_hit_p[pidx] += stk_abs[u];
                    if (hit_pm_p != NULL) hit_pm_p[pidx] |= stk_pb[u];
                }
            }
        }
    }

    /*
     * 2. Cache-optimal slice-outer (`iz`), ray-inner (`r`) free-space marching.
     * Pre-bucket all returns by slice `iz` and pre-filter rays whose [z_bot, ray_z_top]
     * horizontal segment intersects [-half_xy_m - 2*dxy, +half_xy_m + 2*dxy].
     */
    double *ds_slice_arr = (double *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(double));
    double *ds_perm_arr = (double *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(double));
    int32_t *active_rays = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    int32_t *slice_head = (int32_t *)calloc((size_t)(nz + 2), sizeof(int32_t));
    int32_t *slice_fill = (int32_t *)calloc((size_t)(nz + 1), sizeof(int32_t));
    int32_t *slice_pts = (int32_t *)malloc((size_t)(n_pts > 0 ? n_pts : 1) * sizeof(int32_t));
    uint8_t *ray_blk = (uint8_t *)calloc((size_t)(n_rays > 0 ? n_rays : 1), sizeof(uint8_t));
    int32_t *touched_rays = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    double *ray_tau = (double *)calloc((size_t)(n_rays > 0 ? n_rays : 1), sizeof(double));
    double *col_tau = (double *)calloc((size_t)uv_stride, sizeof(double));
    if (!ds_slice_arr || !ds_perm_arr || !active_rays || !slice_head || !slice_fill ||
        !slice_pts || !ray_blk || !touched_rays || !ray_tau || !col_tau) {
        free(ray_head); free(ray_pts);
        free(ds_slice_arr); free(ds_perm_arr); free(active_rays);
        free(slice_head); free(slice_fill); free(slice_pts);
        free(ray_blk); free(touched_rays); free(ray_tau); free(col_tau);
        return -1;
    }

    int n_act_rays = 0;
    const double box_lim = half_xy_m + 2.0 * dxy;
    uint32_t *ray_pb_arr = (uint32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(uint32_t));
    int32_t *ray_bk_arr = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    int32_t *bot_head = (int32_t *)calloc((size_t)(nz + 2), sizeof(int32_t));
    int32_t *bot_fill = (int32_t *)calloc((size_t)(nz + 1), sizeof(int32_t));
    int32_t *bot_rays = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    if (!ray_pb_arr || !ray_bk_arr || !bot_head || !bot_fill || !bot_rays) {
        free(ray_head); free(ray_pts);
        free(ds_slice_arr); free(ds_perm_arr); free(active_rays);
        free(slice_head); free(slice_fill); free(slice_pts);
        free(ray_blk); free(touched_rays); free(ray_tau); free(col_tau);
        free(ray_pb_arr); free(ray_bk_arr); free(bot_head); free(bot_fill); free(bot_rays);
        return -1;
    }

    for (int r = 0; r < n_rays; r++) {
        double dudz = du_dz[r];
        double dvdz = dv_dz[r];
        double dpm = sqrt(1.0 + dudz * dudz + dvdz * dvdz);
        ds_perm_arr[r] = dpm;
        ds_slice_arr[r] = dpm * dz;
        ray_pb_arr[r] = (uint32_t)1 << clip_i(ray_pass[r], 0, 30);
        ray_bk_arr[r] = (P >= 2) ? ray_bucket[r] : -1;

        double z_lo_r = (z_bot[r] - 0.65 > z0) ? (z_bot[r] - 0.65) : z0;
        double z_hi_r = ray_z_top;
        if (z_hi_r < z0) z_hi_r = z0;
        double u_a = su[r] + (z_lo_r - sz[r]) * dudz;
        double u_b = su[r] + (z_hi_r - sz[r]) * dudz;
        double v_a = sv[r] + (z_lo_r - sz[r]) * dvdz;
        double v_b = sv[r] + (z_hi_r - sz[r]) * dvdz;
        double u_min = (u_a < u_b) ? u_a : u_b;
        double u_max = (u_a > u_b) ? u_a : u_b;
        double v_min = (v_a < v_b) ? v_a : v_b;
        double v_max = (v_a > v_b) ? v_a : v_b;
        if (u_max >= -box_lim && u_min <= box_lim && v_max >= -box_lim && v_min <= box_lim) {
            active_rays[n_act_rays++] = r;
            int izb = clip_i((int)floor((z_bot[r] + 0.65 - z0) / dz - 0.5), 0, nz);
            bot_head[izb + 1]++;
        }
    }
    for (int iz = 0; iz <= nz; iz++) bot_head[iz + 1] += bot_head[iz];
    for (int a = 0; a < n_act_rays; a++) {
        int r = active_rays[a];
        int izb = clip_i((int)floor((z_bot[r] + 0.65 - z0) / dz - 0.5), 0, nz);
        bot_rays[bot_head[izb] + bot_fill[izb]++] = r;
    }

    /* Bucket all points by iz; bin below-0 to slice 0 and >=nz to slice nz */
    for (int i = 0; i < n_pts; i++) {
        int iz = (int)floor((pts_z[i] - z0) / dz);
        if (iz < 0) iz = 0;
        if (iz > nz) iz = nz;
        slice_head[iz + 1]++;
    }
    for (int iz = 0; iz <= nz; iz++) {
        slice_head[iz + 1] += slice_head[iz];
    }
    for (int i = 0; i < n_pts; i++) {
        int iz = (int)floor((pts_z[i] - z0) / dz);
        if (iz < 0) iz = 0;
        if (iz > nz) iz = nz;
        slice_pts[slice_head[iz] + slice_fill[iz]++] = i;
    }

    const int has_nfp = (P >= 2 && n_free_p != NULL) ? 1 : 0;
    const int has_lfp = (P >= 2 && L_free_p != NULL) ? 1 : 0;
    const int iz_top_free = clip_i((int)floor((ray_z_top - (z0 + half_dz)) / dz), -1, nz - 1);
    for (int iz = 0; iz <= iz_top_free; iz++) {
        double zk = z0 + (iz + 0.5) * dz;
        if (zk > ray_z_top) break;

        /* Mark rays blocked within +-0.75 m of zk via only neighboring Z-slices */
        int n_touched = 0;
        int jz_lo = clip_i((int)floor((zk - 0.75 - z0) / dz), 0, nz);
        int jz_hi = clip_i((int)floor((zk + 0.75 - z0) / dz), 0, nz);
        for (int jz = jz_lo; jz <= jz_hi; jz++) {
            int p0 = slice_head[jz], p1 = slice_head[jz + 1];
            for (int p = p0; p < p1; p++) {
                int i = slice_pts[p];
                double pz = pts_z[i];
                if (pz >= zk - 0.75 && pz <= zk + 0.75) {
                    int r = ret_ray_idx[i];
                    if (r >= 0 && r < n_rays && !ray_blk[r]) {
                        ray_blk[r] = 1;
                        touched_rays[n_touched++] = r;
                    }
                }
            }
        }

        const int64_t z_off = (int64_t)iz * uv_stride;
        int32_t *nf_sl = n_free + z_off;
        uint32_t *fpm_sl = free_pm + z_off;
        double *lf_sl = L_free + z_off;
        const double zb_lim = zk - 0.65;
        const int a_end = bot_head[iz + 1];

        for (int a = 0; a < a_end; a++) {
            int r = bot_rays[a];
            if (z_bot[r] > zb_lim || ray_blk[r]) continue;

            double dz_rel = zk - sz[r];
            double fu = (su[r] + dz_rel * du_dz[r] + half_xy_m) * dxy_inv;
            double fv = (sv[r] + dz_rel * dv_dz[r] + half_xy_m) * dxy_inv;
            int iun = (int)nearbyint(fu);
            int ivn = (int)nearbyint(fv);
            uint32_t rpb = ray_pb_arr[r];
            int rbk = ray_bk_arr[r];

            if (iun >= 0 && iun < nu && ivn >= 0 && ivn < nv) {
                int64_t fidx = (int64_t)iun * nv + ivn;
                nf_sl[fidx] += 1;
                fpm_sl[fidx] |= rpb;
                if (has_nfp && rbk >= 0 && rbk < P) {
                    n_free_p[(int64_t)rbk * vol_stride + z_off + fidx] += 1;
                }
            }

            /* Smooth bilinear chord-length free optical path L_free [m] */
            int iu0 = (int)floor(fu);
            int iv0 = (int)floor(fv);
            if (iu0 < -1 || iu0 >= nu || iv0 < -1 || iv0 >= nv) continue;
            double du = fu - iu0;
            double dv = fv - iv0;
            double dsr = ds_slice_arr[r];
            for (int aa = 0; aa < 2; aa++) {
                int iua = iu0 + aa;
                if (iua < 0 || iua >= nu) continue;
                double wu = (aa == 0) ? (1.0 - du) : du;
                if (wu <= 1e-6) continue;
                for (int bb = 0; bb < 2; bb++) {
                    int ivb = iv0 + bb;
                    if (ivb < 0 || ivb >= nv) continue;
                    double wv = (bb == 0) ? (1.0 - dv) : dv;
                    double w = wu * wv;
                    if (w <= 1e-6) continue;
                    double dL = dsr * w;
                    int64_t lidx = (int64_t)iua * nv + ivb;
                    lf_sl[lidx] += dL;
                    if (has_lfp && rbk >= 0 && rbk < P) {
                        L_free_p[(int64_t)rbk * vol_stride + z_off + lidx] += dL;
                    }
                }
            }
        }

        for (int t = 0; t < n_touched; t++) {
            ray_blk[touched_rays[t]] = 0;
        }
    }

    /* 3. Closed-form Bayesian MAP Beer-Lambert attenuation coefficient sigma_bl [m^-1] */
    const double dz_inv = 1.0 / dz;
    for (int64_t idx = 0; idx < vol_stride; idx++) {
        double ah = A_hit[idx];
        double lf_sl = L_free[idx] * dz_inv;
        double p_abs = ah / (lf_sl + ah + 1.0);
        if (p_abs < 0.0) p_abs = 0.0;
        if (p_abs > 0.98) p_abs = 0.98;
        sigma_bl[idx] = (float)(-log(1.0 - p_abs) * dz_inv);
    }

    /* 4. Exact top-down cumulative Beer-Lambert transmittance T_pt in O(nz * n_act_rays) */
    double z_ceil = (z0 + nz * dz < apex_z + 1.0) ? (z0 + nz * dz) : (apex_z + 1.0);
    for (int i = 0; i < n_pts; i++) T_pt[i] = 1.0;

    int iz_ceil = clip_i((int)floor((z_ceil - z0) / dz), -1, nz - 1);
    for (int iz = iz_ceil; iz >= 0; iz--) {
        double z_s0 = z0 + iz * dz;
        double z_s1 = z_s0 + dz;
        double top = (z_s1 < z_ceil) ? z_s1 : z_ceil;
        double d_z_full = top - z_s0;
        if (d_z_full <= 0.0) continue;

        const float *sig_sl = sigma_bl + (int64_t)iz * uv_stride;

        /* 4a. Evaluate T_pt for every return lying inside slice iz */
        int p0 = slice_head[iz], p1 = slice_head[iz + 1];
        for (int p = p0; p < p1; p++) {
            int i = slice_pts[p];
            double pz = pts_z[i];
            if (pz < z_s0 || pz >= z_s1) continue;
            double d_z = top - pz;
            int r = ret_ray_idx[i];
            double tau = (r >= 0 && r < n_rays) ? ray_tau[r] : 0.0;
            if (r >= 0 && r < n_rays) {
                if (d_z > 0.0) {
                    double z_mid = 0.5 * (top + pz);
                    double dz_rel = z_mid - sz[r];
                    int iu = (int)nearbyint((su[r] + dz_rel * du_dz[r] + half_xy_m) * dxy_inv);
                    int iv = (int)nearbyint((sv[r] + dz_rel * dv_dz[r] + half_xy_m) * dxy_inv);
                    if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                        tau += (double)sig_sl[(int64_t)iu * nv + iv] * ds_perm_arr[r] * d_z;
                    }
                }
            } else {
                int iu = (int)nearbyint((pts_uv[2 * i] + half_xy_m) * dxy_inv);
                int iv = (int)nearbyint((pts_uv[2 * i + 1] + half_xy_m) * dxy_inv);
                if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                    int64_t cidx = (int64_t)iu * nv + iv;
                    tau = col_tau[cidx];
                    if (d_z > 0.0) tau += (double)sig_sl[cidx] * d_z;
                }
            }
            double tv = exp(-tau);
            if (tv < 1e-4) tv = 1e-4;
            if (tv > 1.0) tv = 1.0;
            T_pt[i] = tv;
        }

        /* 4b. Propagate accumulated optical depth across full slice iz */
        double z_mid_full = 0.5 * (top + z_s0);
        for (int a = 0; a < n_act_rays; a++) {
            int r = active_rays[a];
            if (z_bot[r] > z_s1) continue;
            double dz_rel = z_mid_full - sz[r];
            int iu = (int)nearbyint((su[r] + dz_rel * du_dz[r] + half_xy_m) * dxy_inv);
            int iv = (int)nearbyint((sv[r] + dz_rel * dv_dz[r] + half_xy_m) * dxy_inv);
            if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                ray_tau[r] += (double)sig_sl[(int64_t)iu * nv + iv] * ds_perm_arr[r] * d_z_full;
            }
        }
        for (int64_t c = 0; c < uv_stride; c++) {
            col_tau[c] += (double)sig_sl[c] * d_z_full;
        }
    }

    /* Handle any points below z0 (still slice-0 bin) using complete top-down tau */
    for (int p = slice_head[0]; p < slice_head[1]; p++) {
        int i = slice_pts[p];
        if (pts_z[i] < z0) {
            int r = ret_ray_idx[i];
            double tau = 0.0;
            if (r >= 0 && r < n_rays) {
                tau = ray_tau[r];
            } else {
                int iu = (int)nearbyint((pts_uv[2 * i] + half_xy_m) * dxy_inv);
                int iv = (int)nearbyint((pts_uv[2 * i + 1] + half_xy_m) * dxy_inv);
                if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) tau = col_tau[(int64_t)iu * nv + iv];
            }
            double tv = exp(-tau);
            if (tv < 1e-4) tv = 1e-4;
            if (tv > 1.0) tv = 1.0;
            T_pt[i] = tv;
        }
    }

    free(ray_head); free(ray_pts);
    free(ds_slice_arr); free(ds_perm_arr); free(active_rays);
    free(slice_head); free(slice_fill); free(slice_pts);
    free(ray_blk); free(touched_rays); free(ray_tau); free(col_tau);
    free(ray_pb_arr); free(ray_bk_arr); free(bot_head); free(bot_fill); free(bot_rays);
    return 0;
}

/*
 * Fast C99 binning of geometry/semantic point weights onto 3D volume + P pass buckets
 * using exact (pulse, voxel) deduplication (max weight per unique (pulse, voxel)).
 */
int c_bin_geom_wood_v10(
    int n_pts,
    int n_rays,
    int nz,
    int nu,
    int nv,
    int P,
    double half_xy_m,
    double dxy,
    double dz,
    double z0,
    const double *uv_pts,
    const double *z_pts,
    const double *w_eff,
    const int32_t *ret_ray_idx,
    const int32_t *ret_bucket,
    double *out,
    double *out_p
) {
    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    const int64_t vol_stride = (int64_t)nz * uv_stride;
    const double dxy_inv = 1.0 / dxy;
    memset(out, 0, (size_t)vol_stride * sizeof(double));
    if (P >= 2 && out_p != NULL) {
        memset(out_p, 0, (size_t)P * (size_t)vol_stride * sizeof(double));
    }

    int32_t *ray_head = (int32_t *)calloc((size_t)(n_rays + 1), sizeof(int32_t));
    int32_t *ray_fill = (int32_t *)calloc((size_t)(n_rays > 0 ? n_rays : 1), sizeof(int32_t));
    int32_t *ray_pts = (int32_t *)malloc((size_t)(n_pts > 0 ? n_pts : 1) * sizeof(int32_t));
    if (!ray_head || !ray_fill || !ray_pts) {
        free(ray_head);
        free(ray_fill);
        free(ray_pts);
        return -1;
    }

    for (int i = 0; i < n_pts; i++) {
        int r = ret_ray_idx[i];
        if (r >= 0 && r < n_rays) ray_head[r + 1]++;
    }
    for (int r = 0; r < n_rays; r++) {
        ray_head[r + 1] += ray_head[r];
    }
    for (int i = 0; i < n_pts; i++) {
        int r = ret_ray_idx[i];
        if (r >= 0 && r < n_rays) {
            ray_pts[ray_head[r] + ray_fill[r]++] = i;
        } else {
            int iz = (int)floor((z_pts[i] - z0) / dz);
            int iu = (int)nearbyint((uv_pts[2 * i] + half_xy_m) * dxy_inv);
            int iv = (int)nearbyint((uv_pts[2 * i + 1] + half_xy_m) * dxy_inv);
            if (iz >= 0 && iz < nz && iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                int64_t idx = (int64_t)iz * uv_stride + (int64_t)iu * nv + iv;
                double w = w_eff[i];
                out[idx] += w;
                if (P >= 2 && out_p != NULL && ret_bucket != NULL) {
                    int b = ret_bucket[i];
                    if (b >= 0 && b < P) out_p[(int64_t)b * vol_stride + idx] += w;
                }
            }
        }
    }
    free(ray_fill);

    for (int r = 0; r < n_rays; r++) {
        int h0 = ray_head[r], h1 = ray_head[r + 1];
        if (h0 >= h1) continue;
        int uniq = 0;
        int64_t stk_v[64];
        double stk_w[64];
        int32_t stk_b[64];
        for (int p = h0; p < h1; p++) {
            int i = ray_pts[p];
            int iz = (int)floor((z_pts[i] - z0) / dz);
            int iu = (int)nearbyint((uv_pts[2 * i] + half_xy_m) * dxy_inv);
            int iv = (int)nearbyint((uv_pts[2 * i + 1] + half_xy_m) * dxy_inv);
            if (iz < 0 || iz >= nz || iu < 0 || iu >= nu || iv < 0 || iv >= nv) continue;
            int64_t idx = (int64_t)iz * uv_stride + (int64_t)iu * nv + iv;
            double w = w_eff[i];
            int found = -1;
            for (int u = 0; u < uniq && u < 64; u++) {
                if (stk_v[u] == idx) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                if (w > stk_w[found]) stk_w[found] = w;
            } else if (uniq < 64) {
                stk_v[uniq] = idx;
                stk_w[uniq] = w;
                stk_b[uniq] = (ret_bucket != NULL) ? ret_bucket[i] : 0;
                uniq++;
            } else {
                out[idx] += w;
            }
        }
        for (int u = 0; u < uniq; u++) {
            int64_t idx = stk_v[u];
            out[idx] += stk_w[u];
            if (P >= 2 && out_p != NULL) {
                int b = stk_b[u];
                if (b >= 0 && b < P) out_p[(int64_t)b * vol_stride + idx] += stk_w[u];
            }
        }
    }
    free(ray_head);
    free(ray_pts);
    return 0;
}

/* Exact 2D disk sum over axes (1, 2) using precomputed (du, dv) offsets. */
void c_disk_sum_offsets_f64(
    int nz,
    int nu,
    int nv,
    int z_a,
    int z_b,
    int n_off,
    const int32_t *off_u,
    const int32_t *off_v,
    const double *in,
    double *out
) {
    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    if (z_a < 0) z_a = 0;
    if (z_b > nz) z_b = nz;
    for (int iz = z_a; iz < z_b; iz++) {
        const double *sl_in = in + (int64_t)iz * uv_stride;
        double *sl_out = out + (int64_t)iz * uv_stride;
        memset(sl_out, 0, (size_t)uv_stride * sizeof(double));
        for (int k = 0; k < n_off; k++) {
            int du = off_u[k], dv = off_v[k];
            int u_lo = (du < 0) ? -du : 0;
            int u_hi = (du > 0) ? (nu - du) : nu;
            int v_lo = (dv < 0) ? -dv : 0;
            int v_hi = (dv > 0) ? (nv - dv) : nv;
            for (int u = u_lo; u < u_hi; u++) {
                const double *src = sl_in + (int64_t)(u + du) * nv;
                double *dst = sl_out + (int64_t)u * nv;
                for (int v = v_lo; v < v_hi; v++) {
                    dst[v] += src[v + dv];
                }
            }
        }
    }
}

/* Exact 2D disk bitwise OR for uint32 hit_pass_mask (radius 1.0 -> 5 offsets). */
void c_disk_bitor_offsets_u32(
    int nz,
    int nu,
    int nv,
    int z_a,
    int z_b,
    int n_off,
    const int32_t *off_u,
    const int32_t *off_v,
    const uint32_t *in,
    uint32_t *out
) {
    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    if (z_a < 0) z_a = 0;
    if (z_b > nz) z_b = nz;
    for (int iz = z_a; iz < z_b; iz++) {
        const uint32_t *sl_in = in + (int64_t)iz * uv_stride;
        uint32_t *sl_out = out + (int64_t)iz * uv_stride;
        memset(sl_out, 0, (size_t)uv_stride * sizeof(uint32_t));
        for (int k = 0; k < n_off; k++) {
            int du = off_u[k], dv = off_v[k];
            int u_lo = (du < 0) ? -du : 0;
            int u_hi = (du > 0) ? (nu - du) : nu;
            int v_lo = (dv < 0) ? -dv : 0;
            int v_hi = (dv > 0) ? (nv - dv) : nv;
            for (int u = u_lo; u < u_hi; u++) {
                const uint32_t *src = sl_in + (int64_t)(u + du) * nv;
                uint32_t *dst = sl_out + (int64_t)u * nv;
                for (int v = v_lo; v < v_hi; v++) {
                    dst[v] |= src[v + dv];
                }
            }
        }
    }
}

/*
 * Fused C99 Stage-1 screening matching `_stage1_screen_nn_v9` cleanly with zero (nz, n_cand) allocs.
 */
void c_stage1_screen_v10(
    int nz_act,
    int nu,
    int nv,
    int n_cand,
    double apex_z,
    double u0,
    double v0,
    double dxy,
    double z_stem_top,
    int use_length_norm,
    double alpha_ln,
    double n_stem_ref,
    double n_floor,
    const double *llr_act,
    const double *zc_act,
    const double *cand_u,
    const double *cand_v,
    const double *cand_h,
    const double *cand_gz,
    const double *cand_prior,
    double *out_tot,
    double *out_a1u,
    double *out_a1v
) {
    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    const double dxy_inv = 1.0 / dxy;
    const double bfs[3] = {0.0, 0.25, -0.25};
    const int do_ln = (use_length_norm && n_stem_ref > 0.0 && alpha_ln > 1e-6) ? 1 : 0;

    for (int c = 0; c < n_cand; c++) {
        double cu = cand_u[c];
        double cv = cand_v[c];
        double ch = cand_h[c];
        double h_safe = (ch > 1.0) ? ch : 1.0;
        double h_inv = 1.0 / h_safe;
        double gz_lim = cand_gz[c] + 1.5;
        double c_pr = cand_prior[c];
        double cr = hypot(cu, cv);
        double ur = (cr > 1e-6) ? (cu / cr) : 1.0;
        double vr = (cr > 1e-6) ? (cv / cr) : 0.0;
        double cr_clamp = (cr > 2.0) ? cr : 2.0;

        int iz_first = nz_act;
        double n_stem = 0.0;
        for (int s = 0; s < nz_act; s++) {
            double z = zc_act[s];
            if (z >= gz_lim) {
                if (iz_first == nz_act) iz_first = s;
                if (z < z_stem_top) n_stem += 1.0;
            }
        }
        double scale = 1.0;
        if (do_ln && n_stem >= 2.0) {
            double denom = (n_stem > n_floor) ? n_stem : n_floor;
            double sr = n_stem_ref / denom;
            if (sr < 0.85) sr = 0.85;
            if (sr > 1.30) sr = 1.30;
            scale = 1.0 + alpha_ln * (sr - 1.0);
        }

        double best_tot = -1e9;
        double best_a1 = 0.0;
        for (int b = 0; b < 3; b++) {
            double a1_mag = bfs[b] * cr_clamp;
            double a1u = a1_mag * ur;
            double a1v = a1_mag * vr;
            double acc = 0.0;

            for (int s = iz_first; s < nz_act; s++) {
                double z = zc_act[s];
                if (z < gz_lim) continue;
                double f = (apex_z - z) * h_inv;
                if (f < 0.0) f = 0.0;
                if (f > 1.0) f = 1.0;
                double sh = 4.0 * f * (1.0 - f);
                double ue = cu * f + a1u * sh;
                double ve = cv * f + a1v * sh;
                int iu = (int)nearbyint((ue - u0) * dxy_inv);
                int iv = (int)nearbyint((ve - v0) * dxy_inv);
                if (iu < 0 || iu >= nu || iv < 0 || iv >= nv) continue;

                double val = llr_act[(int64_t)s * uv_stride + (int64_t)iu * nv + iv];
                if (!do_ln) {
                    acc += val;
                } else {
                    if (val >= 0.0 || z >= z_stem_top) {
                        acc += val;
                    } else if (val <= -1.5) {
                        acc += (val + 1.5) - 1.5 * scale;
                    } else {
                        acc += val * scale;
                    }
                }
            }
            double tot = acc - 0.12 * (a1_mag * a1_mag) + c_pr;
            if (tot > best_tot) {
                best_tot = tot;
                best_a1 = a1_mag;
            }
        }
        out_tot[c] = best_tot;
        out_a1u[c] = best_a1 * ur;
        out_a1v[c] = best_a1 * vr;
    }
}

/*
 * Fused C99 7x7 Corridor Viterbi DP over K candidates.
 */
void c_corridor_viterbi_v10(
    int K,
    int n_layers,
    int max_m,
    int nu,
    int nv,
    double dxy,
    double z_stem_top,
    int use_length_norm,
    double alpha_ln,
    double n_stem_ref,
    double n_floor,
    const double *u_vec,
    const double *v_vec,
    const double *layer_scores,    /* (n_layers, nu, nv) */
    const double *layer_mild_neg,  /* (n_layers, nu, nv) */
    const double *layer_mids,      /* (n_layers,) */
    const double *layer_dz,        /* (n_layers,) */
    const double *layer_slices,    /* (n_layers,) */
    const int32_t *m_stop_k,       /* (K,) */
    const int32_t *cand_iu,        /* (K,) */
    const int32_t *cand_iv,        /* (K,) */
    const double *cand_prior,      /* (K,) */
    const int32_t *iu_ref,         /* (K, max_m + 1) */
    const int32_t *iv_ref,         /* (K, max_m + 1) */
    double *out_scores,            /* (K,) */
    double *u_paths,               /* (K, max_m + 1) */
    double *v_paths,               /* (K, max_m + 1) */
    uint8_t *valid_steps           /* (K, max_m + 1) */
) {
    const int w_c = 7;
    const int half_c = 3;
    const int n_off = 13;
    int off_du[13];
    int off_dv[13];
    double off_d2[13];
    int oi = 0;
    for (int du = -2; du <= 2; du++) {
        for (int dv = -2; dv <= 2; dv++) {
            if (du * du + dv * dv <= 4) {
                off_du[oi] = du;
                off_dv[oi] = dv;
                off_d2[oi] = (du * dxy) * (du * dxy) + (dv * dxy) * (dv * dxy);
                oi++;
            }
        }
    }

    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    const int stride_m = max_m + 1;
    const int do_ln = (use_length_norm && n_stem_ref > 0.0 && alpha_ln > 1e-6) ? 1 : 0;

    int8_t *prev_p = (int8_t *)malloc((size_t)stride_m * 49 * sizeof(int8_t));
    int8_t *prev_q = (int8_t *)malloc((size_t)stride_m * 49 * sizeof(int8_t));
    memset(u_paths, 0, (size_t)K * (size_t)stride_m * sizeof(double));
    memset(v_paths, 0, (size_t)K * (size_t)stride_m * sizeof(double));
    memset(valid_steps, 0, (size_t)K * (size_t)stride_m * sizeof(uint8_t));
    if (!prev_p || !prev_q) {
        free(prev_p);
        free(prev_q);
        return;
    }

    for (int k = 0; k < K; k++) {
        double V_cur[7][7];
        double V_nxt[7][7];
        int m_end = m_stop_k[k];
        if (m_end >= n_layers) m_end = n_layers - 1;
        if (m_end > max_m) m_end = max_m;
        if (m_end < 0) {
            out_scores[k] = -1e9;
            continue;
        }
        const int32_t *iur = iu_ref + (int64_t)k * stride_m;
        const int32_t *ivr = iv_ref + (int64_t)k * stride_m;
        const double *sc0 = layer_scores;

        for (int p = 0; p < w_c; p++) {
            int giu = iur[0] + (p - half_c);
            for (int q = 0; q < w_c; q++) {
                int giv = ivr[0] + (q - half_c);
                V_cur[p][q] = -1e9;
                if (giu >= 0 && giu < nu && giv >= 0 && giv < nv) {
                    double r0_sq = u_vec[giu] * u_vec[giu] + v_vec[giv] * v_vec[giv];
                    if (r0_sq <= 1.25 * 1.25) {
                        V_cur[p][q] = -0.60 * r0_sq + sc0[(int64_t)giu * nv + giv];
                    }
                }
            }
        }
        memset(prev_p, -1, (size_t)(m_end + 1) * 49 * sizeof(int8_t));
        memset(prev_q, -1, (size_t)(m_end + 1) * 49 * sizeof(int8_t));

        for (int m = 1; m <= m_end; m++) {
            int dur = iur[m] - iur[m - 1];
            int dvr = ivr[m] - ivr[m - 1];
            double dz_m = (layer_dz[m] > 1.0) ? layer_dz[m] : 1.0;
            double pen_scale = 0.85 / dz_m;
            const double *scm = layer_scores + (int64_t)m * uv_stride;
            int8_t *pp_m = prev_p + (int64_t)m * 49;
            int8_t *pq_m = prev_q + (int64_t)m * 49;

            for (int p = 0; p < w_c; p++) {
                int gium = iur[m] + (p - half_c);
                for (int q = 0; q < w_c; q++) {
                    int givm = ivr[m] + (q - half_c);
                    double best_prev = -1e9;
                    int bp = -1, bq = -1;
                    for (int o = 0; o < n_off; o++) {
                        int a = p + dur - off_du[o];
                        int b = q + dvr - off_dv[o];
                        if (a >= 0 && a < w_c && b >= 0 && b < w_c) {
                            double cand = V_cur[a][b] - pen_scale * off_d2[o];
                            if (cand > best_prev) {
                                best_prev = cand;
                                bp = a;
                                bq = b;
                            }
                        }
                    }
                    double val_m = (gium >= 0 && gium < nu && givm >= 0 && givm < nv)
                        ? scm[(int64_t)gium * nv + givm] : -1e9;
                    V_nxt[p][q] = best_prev + val_m;
                    pp_m[p * 7 + q] = (int8_t)bp;
                    pq_m[p * 7 + q] = (int8_t)bq;
                }
            }
            memcpy(V_cur, V_nxt, sizeof(V_cur));
        }

        double v_root = V_cur[half_c][half_c];
        int pc = half_c, qc = half_c;
        double mild_stem_sum = 0.0;
        double n_stem_dp = 0.0;

        for (int m = m_end; m >= 0; m--) {
            int giu = (m == m_end) ? cand_iu[k] : clip_i(iur[m] + (pc - half_c), 0, nu - 1);
            int giv = (m == m_end) ? cand_iv[k] : clip_i(ivr[m] + (qc - half_c), 0, nv - 1);
            int64_t pidx = (int64_t)k * stride_m + m;
            u_paths[pidx] = u_vec[giu];
            v_paths[pidx] = v_vec[giv];
            valid_steps[pidx] = 1;
            if (do_ln && layer_mids[m] < z_stem_top) {
                mild_stem_sum += layer_mild_neg[(int64_t)m * uv_stride + (int64_t)giu * nv + giv];
                n_stem_dp += layer_slices[m];
            }
            if (m > 0) {
                int np = prev_p[(int64_t)m * 49 + pc * 7 + qc];
                int nq = prev_q[(int64_t)m * 49 + pc * 7 + qc];
                pc = (np >= 0) ? np : half_c;
                qc = (nq >= 0) ? nq : half_c;
            }
        }

        double score_fin = v_root;
        if (do_ln && n_stem_dp >= 2.0) {
            double denom = (n_stem_dp > n_floor) ? n_stem_dp : n_floor;
            double sr = n_stem_ref / denom;
            if (sr < 0.85) sr = 0.85;
            if (sr > 1.30) sr = 1.30;
            double s_dp = 1.0 + alpha_ln * (sr - 1.0);
            score_fin = v_root + mild_stem_sum * (s_dp - 1.0);
        }
        out_scores[k] = score_fin + cand_prior[k];
    }

    free(prev_p);
    free(prev_q);
}

/*
 * Fast fused curve evaluator (supports NN or continuous bilinear/trilinear positive evaluation)
 * matching `_eval_split_normalized_v9` + continuous z-trilinear option.
 */
void c_eval_curves_v10(
    int S,
    int K,
    int nu,
    int nv,
    double u0,
    double v0,
    double dxy,
    int use_length_norm,
    double alpha_ln,
    double n_stem_ref,
    double n_floor,
    int bilinear_pos,
    int trilinear_z,
    double zc0,
    double dz,
    const double *llr_act,    /* (S, nu, nv) */
    const double *u_eval,     /* (S, K) */
    const double *v_eval,     /* (S, K) */
    const double *z_eval,     /* (S,) optional if trilinear_z==0 */
    const uint8_t *act_mask,  /* (S, K) */
    const uint8_t *is_stem,   /* (S,) */
    double *out_scores        /* (K,) */
) {
    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    const double dxy_inv = 1.0 / dxy;
    const double dz_inv = (dz > 1e-9) ? (1.0 / dz) : 1.0;
    const int do_ln = (use_length_norm && n_stem_ref > 0.0 && alpha_ln > 1e-6) ? 1 : 0;

    for (int k = 0; k < K; k++) {
        double s_pos = 0.0, s_strong = 0.0, s_mild_cr = 0.0, s_mild_st = 0.0, n_st = 0.0;
        double s_raw_neg = 0.0;

        for (int s = 0; s < S; s++) {
            int64_t sk = (int64_t)s * K + k;
            if (!act_mask[sk]) continue;
            double ue = u_eval[sk], ve = v_eval[sk];
            double fu = (ue - u0) * dxy_inv;
            double fv = (ve - v0) * dxy_inv;
            int iun = (int)nearbyint(fu);
            int ivn = (int)nearbyint(fv);
            const uint8_t is_st = is_stem[s];
            if (is_st) n_st += 1.0;

            double val_nn = 0.0;
            if (iun >= 0 && iun < nu && ivn >= 0 && ivn < nv) {
                val_nn = llr_act[(int64_t)s * uv_stride + (int64_t)iun * nv + ivn];
            }

            if (val_nn < 0.0) {
                if (!do_ln) {
                    s_raw_neg += val_nn;
                } else if (val_nn <= -1.5) {
                    s_strong += val_nn + 1.5;
                    if (is_st) s_mild_st += -1.5;
                    else s_mild_cr += -1.5;
                } else {
                    if (is_st) s_mild_st += val_nn;
                    else s_mild_cr += val_nn;
                }
            }

            if (!bilinear_pos) {
                if (val_nn > 0.0) s_pos += val_nn;
            } else {
                if (fu >= 0.0 && fu <= (double)(nu - 1) && fv >= 0.0 && fv <= (double)(nv - 1)) {
                    int iu0 = clip_i((int)floor(fu), 0, nu - 2);
                    int iv0 = clip_i((int)floor(fv), 0, nv - 2);
                    double du = fu - iu0; if (du < 0.0) du = 0.0; if (du > 1.0) du = 1.0;
                    double dv = fv - iv0; if (dv < 0.0) dv = 0.0; if (dv > 1.0) dv = 1.0;
                    double w00 = (1.0 - du) * (1.0 - dv);
                    double w10 = du * (1.0 - dv);
                    double w01 = (1.0 - du) * dv;
                    double w11 = du * dv;

                    int iz0 = s, iz1 = s;
                    double fz = 0.0;
                    if (trilinear_z && z_eval != NULL && S >= 2) {
                        double gz = (z_eval[s] - zc0) * dz_inv;
                        if (gz < 0.0) gz = 0.0;
                        if (gz > (double)(S - 1)) gz = (double)(S - 1);
                        iz0 = clip_i((int)floor(gz), 0, S - 2);
                        iz1 = iz0 + 1;
                        fz = gz - iz0;
                        if (fz < 0.0) fz = 0.0;
                        if (fz > 1.0) fz = 1.0;
                    }
                    const double *sl0 = llr_act + (int64_t)iz0 * uv_stride;
                    double p0 = 0.0;
                    double x;
                    x = sl0[(int64_t)iu0 * nv + iv0]; if (x > 0.0) p0 += w00 * x;
                    x = sl0[(int64_t)(iu0 + 1) * nv + iv0]; if (x > 0.0) p0 += w10 * x;
                    x = sl0[(int64_t)iu0 * nv + iv0 + 1]; if (x > 0.0) p0 += w01 * x;
                    x = sl0[(int64_t)(iu0 + 1) * nv + iv0 + 1]; if (x > 0.0) p0 += w11 * x;

                    if (trilinear_z && iz1 != iz0) {
                        const double *sl1 = llr_act + (int64_t)iz1 * uv_stride;
                        double p1 = 0.0;
                        x = sl1[(int64_t)iu0 * nv + iv0]; if (x > 0.0) p1 += w00 * x;
                        x = sl1[(int64_t)(iu0 + 1) * nv + iv0]; if (x > 0.0) p1 += w10 * x;
                        x = sl1[(int64_t)iu0 * nv + iv0 + 1]; if (x > 0.0) p1 += w01 * x;
                        x = sl1[(int64_t)(iu0 + 1) * nv + iv0 + 1]; if (x > 0.0) p1 += w11 * x;
                        s_pos += (1.0 - fz) * p0 + fz * p1;
                    } else {
                        s_pos += p0;
                    }
                }
            }
        }

        if (!do_ln) {
            out_scores[k] = s_pos + s_raw_neg;
        } else {
            double sc = 1.0;
            if (n_st >= 2.0) {
                double denom = (n_st > n_floor) ? n_st : n_floor;
                double sr = n_stem_ref / denom;
                if (sr < 0.85) sr = 0.85;
                if (sr > 1.30) sr = 1.30;
                sc = 1.0 + alpha_ln * (sr - 1.0);
            }
            out_scores[k] = s_pos + s_strong + s_mild_cr + s_mild_st * sc;
        }
    }
}

/*
 * Fused slice-by-slice C99 LLR builder (L2-cache resident, zero 3D temporaries) with:
 *   - r_vox = 1.0 (5-cell cardinal plus) disk sums & bitwise-OR pass diversity
 *   - r_vox = 7.0 (149-cell) exact annulus subtraction via 15-row prefix sums
 *   - Inline LOPO pass exclusion (`exclude_p >= 0`) with zero Python temporary copies
 */
int c_build_llr_volume_v10(
    int nz,
    int nu,
    int nv,
    int P,
    int exclude_p,
    int use_bl,
    double dz,
    double nbr_pen_val,
    const int32_t *n_free,
    const int32_t *n_hit,
    const double *L_free,
    const double *A_hit,
    const float *sigma_bl,
    const double *geom_wood,
    const double *raw_wood,
    const uint32_t *hit_pm,
    const double *oblique_mult,
    const double *owner_mask,
    int owner_is_3d,
    const uint8_t *nbr_core,
    int nbr_is_3d,
    const uint8_t *stem_zone,
    const double *llr_radial,
    const double *llr_dl_target,
    const double *llr_als_stem,
    const int32_t *n_free_p,
    const int32_t *n_hit_p,
    const double *L_free_p,
    const double *A_hit_p,
    const double *geom_wood_p,
    const double *raw_wood_p,
    const uint32_t *hit_pm_p,
    double *out_llr
) {
    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    const int64_t vol_stride = (int64_t)nz * uv_stride;
    const double dz_inv = (dz > 1e-9) ? (1.0 / dz) : 1.0;
    const int is_lopo = (P >= 2 && exclude_p >= 0 && exclude_p < P) ? 1 : 0;

    static const int d7_w[15] = {0, 3, 4, 5, 6, 6, 6, 7, 6, 6, 6, 5, 4, 3, 0};

    double *eff_free_sl = (double *)malloc((size_t)uv_stride * sizeof(double));
    double *eff_hit_sl = (double *)malloc((size_t)uv_stride * sizeof(double));
    double *gw_sl = (double *)malloc((size_t)uv_stride * sizeof(double));
    double *rw_sl = (double *)malloc((size_t)uv_stride * sizeof(double));
    double *sig_sl = (double *)malloc((size_t)uv_stride * sizeof(double));
    uint32_t *hpm_sl = (uint32_t *)malloc((size_t)uv_stride * sizeof(uint32_t));
    double *pref_gw = (double *)malloc((size_t)nu * (size_t)(nv + 1) * sizeof(double));
    if (!eff_free_sl || !eff_hit_sl || !gw_sl || !rw_sl || !sig_sl || !hpm_sl || !pref_gw) {
        free(eff_free_sl); free(eff_hit_sl); free(gw_sl); free(rw_sl);
        free(sig_sl); free(hpm_sl); free(pref_gw);
        return -1;
    }

    for (int iz = 0; iz < nz; iz++) {
        const int64_t z_off = (int64_t)iz * uv_stride;
        const int st_on = stem_zone[iz] ? 1 : 0;
        const double *own_sl = owner_mask + (owner_is_3d ? z_off : 0);
        const uint8_t *nbr_sl = nbr_core + (nbr_is_3d ? z_off : 0);
        const double *obl_sl = oblique_mult + z_off;
        const double *rad_sl = llr_radial + z_off;
        const double *dl_sl = (llr_dl_target != NULL) ? (llr_dl_target + z_off) : NULL;
        const double *als_sl = (llr_als_stem != NULL) ? (llr_als_stem + z_off) : NULL;
        double *out_sl = out_llr + z_off;

        for (int64_t i = 0; i < uv_stride; i++) {
            int64_t gidx = z_off + i;
            double nf = (double)n_free[gidx];
            double nh = (double)n_hit[gidx];
            double gw = geom_wood[gidx];
            double rw = raw_wood[gidx];
            double lf = (L_free != NULL) ? L_free[gidx] : 0.0;
            double ah = (A_hit != NULL) ? A_hit[gidx] : 0.0;
            uint32_t hpm = (hit_pm != NULL) ? hit_pm[gidx] : 0u;

            if (is_lopo) {
                int64_t ep_off = (int64_t)exclude_p * vol_stride + gidx;
                if (n_free_p != NULL) { nf -= (double)n_free_p[ep_off]; if (nf < 0.0) nf = 0.0; }
                if (n_hit_p != NULL) { nh -= (double)n_hit_p[ep_off]; if (nh < 0.0) nh = 0.0; }
                if (geom_wood_p != NULL) { gw -= geom_wood_p[ep_off]; if (gw < 0.0) gw = 0.0; }
                if (raw_wood_p != NULL) { rw -= raw_wood_p[ep_off]; if (rw < 0.0) rw = 0.0; }
                if (L_free_p != NULL) { lf -= L_free_p[ep_off]; if (lf < 0.0) lf = 0.0; }
                if (A_hit_p != NULL) { ah -= A_hit_p[ep_off]; if (ah < 0.0) ah = 0.0; }
                if (hit_pm_p != NULL) {
                    hpm = 0u;
                    for (int q = 0; q < P; q++) {
                        if (q != exclude_p) hpm |= hit_pm_p[(int64_t)q * vol_stride + gidx];
                    }
                }
            }

            if (use_bl && (sigma_bl != NULL || (L_free != NULL && A_hit != NULL))) {
                eff_free_sl[i] = nf;
                eff_hit_sl[i] = nh;
                if (is_lopo && L_free_p != NULL && A_hit_p != NULL) {
                    double pa = ah / (lf * dz_inv + ah + 1.0);
                    if (pa < 0.0) pa = 0.0;
                    if (pa > 0.98) pa = 0.98;
                    sig_sl[i] = -log(1.0 - pa) * dz_inv;
                } else if (is_lopo && A_hit_p != NULL) {
                    double pa = ah / (nf + ah + 1.0);
                    if (pa < 0.0) pa = 0.0;
                    if (pa > 0.98) pa = 0.98;
                    sig_sl[i] = -log(1.0 - pa) * dz_inv;
                } else if (sigma_bl != NULL) {
                    sig_sl[i] = (double)sigma_bl[gidx];
                } else {
                    double pa = ah / (lf * dz_inv + ah + 1.0);
                    if (pa < 0.0) pa = 0.0;
                    if (pa > 0.98) pa = 0.98;
                    sig_sl[i] = -log(1.0 - pa) * dz_inv;
                }
            } else {
                eff_free_sl[i] = nf;
                eff_hit_sl[i] = nh;
                sig_sl[i] = 0.0;
            }
            gw_sl[i] = gw;
            rw_sl[i] = rw;
            hpm_sl[i] = hpm;
        }

        if (st_on) {
            for (int u = 0; u < nu; u++) {
                double *pr = pref_gw + (int64_t)u * (nv + 1);
                const double *gwr = gw_sl + (int64_t)u * nv;
                pr[0] = 0.0;
                double acc = 0.0;
                for (int v = 0; v < nv; v++) {
                    acc += gwr[v];
                    pr[v + 1] = acc;
                }
            }
        }

        for (int u = 0; u < nu; u++) {
            int um1 = (u > 0) ? (u - 1) : -1;
            int up1 = (u + 1 < nu) ? (u + 1) : -1;
            int du_lo = (u - 7 >= 0) ? (u - 7) : 0;
            int du_hi = (u + 7 < nu) ? (u + 7) : (nu - 1);

            for (int v = 0; v < nv; v++) {
                int64_t idx2 = (int64_t)u * nv + v;
                int vm1 = (v > 0) ? (v - 1) : -1;
                int vp1 = (v + 1 < nv) ? (v + 1) : -1;

                /* r_vox = 1.0 cardinal 5-cell stencil */
                double sh = eff_hit_sl[idx2];
                double gs = gw_sl[idx2];
                double rs = rw_sl[idx2];
                double ss = sig_sl[idx2];
                uint32_t hp = hpm_sl[idx2];
                if (um1 >= 0) {
                    int64_t nb = (int64_t)um1 * nv + v;
                    sh += eff_hit_sl[nb]; gs += gw_sl[nb]; rs += rw_sl[nb]; ss += sig_sl[nb]; hp |= hpm_sl[nb];
                }
                if (up1 >= 0) {
                    int64_t nb = (int64_t)up1 * nv + v;
                    sh += eff_hit_sl[nb]; gs += gw_sl[nb]; rs += rw_sl[nb]; ss += sig_sl[nb]; hp |= hpm_sl[nb];
                }
                if (vm1 >= 0) {
                    int64_t nb = idx2 - 1;
                    sh += eff_hit_sl[nb]; gs += gw_sl[nb]; rs += rw_sl[nb]; ss += sig_sl[nb]; hp |= hpm_sl[nb];
                }
                if (vp1 >= 0) {
                    int64_t nb = idx2 + 1;
                    sh += eff_hit_sl[nb]; gs += gw_sl[nb]; rs += rw_sl[nb]; ss += sig_sl[nb]; hp |= hpm_sl[nb];
                }

                double free_ex = eff_free_sl[idx2] - 1.5 * eff_hit_sl[idx2] - 0.5;
                if (free_ex < 0.0) free_ex = 0.0;
                double llr_carve = -0.85 * free_ex;
                if (llr_carve < -3.0) llr_carve = -3.0;

                double llr_wood = 0.0;
                if (st_on) {
                    double bg_outer = 0.0;
                    for (int ru = du_lo; ru <= du_hi; ru++) {
                        int hw = d7_w[(ru - u) + 7];
                        int v_lo = (v - hw >= 0) ? (v - hw) : 0;
                        int v_hi = (v + hw < nv) ? (v + hw) : (nv - 1);
                        const double *pr = pref_gw + (int64_t)ru * (nv + 1);
                        bg_outer += pr[v_hi + 1] - pr[v_lo];
                    }
                    double ann_wood = (bg_outer - gs) * (5.0 / 144.0);
                    if (ann_wood < 0.0) ann_wood = 0.0;

                    double mr_denom = (sh > 1.0) ? sh : 1.0;
                    double mean_raw_q = rs / mr_denom;
                    if (mean_raw_q >= 0.70) {
                        double wood_ex = gs - 1.8 * ann_wood - 0.85;
                        if (wood_ex > 0.0) {
                            int nhp = __builtin_popcount(hp);
                            double pm = ((nhp >= 2) ? 1.35 : 1.0) * obl_sl[idx2];
                            if (use_bl) {
                                double bl_m = ss * 0.2;
                                if (bl_m > 1.5) bl_m = 1.5;
                                pm *= (1.0 + 0.12 * bl_m);
                            }
                            double lw = 0.24 * pm * sqrt(wood_ex);
                            if (lw > 1.05) lw = 1.05;
                            llr_wood = lw * own_sl[idx2];
                        }
                    }
                }

                uint8_t is_nbr = nbr_sl[idx2];
                double val = llr_carve + llr_wood + rad_sl[idx2];
                if (is_nbr) val += nbr_pen_val;
                if (dl_sl != NULL && st_on && !is_nbr) val += dl_sl[idx2];
                if (als_sl != NULL) val += als_sl[idx2];
                out_sl[idx2] = val;
            }
        }
    }

    free(eff_free_sl); free(eff_hit_sl); free(gw_sl); free(rw_sl);
    free(sig_sl); free(hpm_sl); free(pref_gw);
    return 0;
}

/*
 * Phase 7 (v11): Conical Beam-Frustum Beer-Lambert ray marcher (`beam_sigma_m`).
 * Distributes partial absorption A_hit and free path L_free across the 2x2 enclosing
 * cell frustum with normalized isotropic Gaussian beam weights exp(-0.5 * r^2 / beam_sigma_m^2),
 * while keeping integer n_free/n_hit/pass-mask parity at the primary nearest cell.
 */
int c_march_conical_bl_v11(
    int n_pts,
    int n_rays,
    int nz,
    int nu,
    int nv,
    int P,
    double half_xy_m,
    double dxy,
    double dz,
    double z0,
    double apex_z,
    double ray_z_top,
    double beam_sigma_m,
    const double *pts_uv,
    const double *pts_z,
    const uint8_t *pts_non_gnd,
    const double *pts_wood_w,
    const double *pts_absorb,
    const int32_t *pts_pass,
    const int32_t *pts_bucket,
    const int32_t *ret_ray_idx,
    const double *su,
    const double *sv,
    const double *sz,
    const double *du_dz,
    const double *dv_dz,
    const double *z_bot,
    const int32_t *ray_pass,
    const int32_t *ray_bucket,
    int32_t *n_free,
    uint32_t *free_pm,
    int32_t *n_hit,
    double *hit_wood,
    uint32_t *hit_pm,
    double *L_free,
    double *A_hit,
    float *sigma_bl,
    double *T_pt,
    int32_t *n_free_p,
    double *L_free_p,
    int32_t *n_hit_p,
    double *A_hit_p,
    uint32_t *hit_pm_p
) {
    if (beam_sigma_m <= 1e-6) {
        return c_march_beer_lambert_v10(
            n_pts, n_rays, nz, nu, nv, P, half_xy_m, dxy, dz, z0, apex_z, ray_z_top,
            pts_uv, pts_z, pts_non_gnd, pts_wood_w, pts_absorb, pts_pass, pts_bucket, ret_ray_idx,
            su, sv, sz, du_dz, dv_dz, z_bot, ray_pass, ray_bucket,
            n_free, free_pm, n_hit, hit_wood, hit_pm, L_free, A_hit, sigma_bl, T_pt,
            n_free_p, L_free_p, n_hit_p, A_hit_p, hit_pm_p
        );
    }

    const int64_t uv_stride = (int64_t)nu * (int64_t)nv;
    const int64_t vol_stride = (int64_t)nz * uv_stride;
    const double dxy_inv = 1.0 / dxy;
    const double half_dz = 0.5 * dz;
    const double inv_2sig2 = 0.5 / (beam_sigma_m * beam_sigma_m);

    memset(n_free, 0, (size_t)vol_stride * sizeof(int32_t));
    memset(free_pm, 0, (size_t)vol_stride * sizeof(uint32_t));
    memset(n_hit, 0, (size_t)vol_stride * sizeof(int32_t));
    memset(hit_wood, 0, (size_t)vol_stride * sizeof(double));
    memset(hit_pm, 0, (size_t)vol_stride * sizeof(uint32_t));
    memset(L_free, 0, (size_t)vol_stride * sizeof(double));
    memset(A_hit, 0, (size_t)vol_stride * sizeof(double));
    if (P >= 2) {
        const size_t p_vol = (size_t)P * (size_t)vol_stride;
        if (n_free_p != NULL) memset(n_free_p, 0, p_vol * sizeof(int32_t));
        if (L_free_p != NULL) memset(L_free_p, 0, p_vol * sizeof(double));
        if (n_hit_p != NULL) memset(n_hit_p, 0, p_vol * sizeof(int32_t));
        if (A_hit_p != NULL) memset(A_hit_p, 0, p_vol * sizeof(double));
        if (hit_pm_p != NULL) memset(hit_pm_p, 0, p_vol * sizeof(uint32_t));
    }

    int32_t *ray_head = (int32_t *)calloc((size_t)(n_rays + 1), sizeof(int32_t));
    int32_t *ray_fill = (int32_t *)calloc((size_t)(n_rays > 0 ? n_rays : 1), sizeof(int32_t));
    int32_t *ray_pts = (int32_t *)malloc((size_t)(n_pts > 0 ? n_pts : 1) * sizeof(int32_t));
    if (!ray_head || !ray_fill || !ray_pts) {
        free(ray_head); free(ray_fill); free(ray_pts);
        return -1;
    }

    for (int i = 0; i < n_pts; i++) {
        int r = ret_ray_idx[i];
        if (r >= 0 && r < n_rays) ray_head[r + 1]++;
    }
    for (int r = 0; r < n_rays; r++) ray_head[r + 1] += ray_head[r];

    for (int i = 0; i < n_pts; i++) {
        int r = ret_ray_idx[i];
        if (r >= 0 && r < n_rays) {
            ray_pts[ray_head[r] + ray_fill[r]++] = i;
        } else if (pts_non_gnd[i]) {
            double pz = pts_z[i];
            int iz = (int)floor((pz - z0) / dz);
            if (iz >= 0 && iz < nz && (z0 + (iz + 0.5) * dz) <= ray_z_top) {
                double fu = (pts_uv[2 * i] + half_xy_m) * dxy_inv;
                double fv = (pts_uv[2 * i + 1] + half_xy_m) * dxy_inv;
                int iun = (int)nearbyint(fu);
                int ivn = (int)nearbyint(fv);
                if (iun >= 0 && iun < nu && ivn >= 0 && ivn < nv) {
                    int64_t idx = (int64_t)iz * uv_stride + (int64_t)iun * nv + ivn;
                    int ps_c = clip_i(pts_pass[i], 0, 30);
                    uint32_t pb = (uint32_t)1 << ps_c;
                    n_hit[idx] += 1;
                    hit_wood[idx] += pts_wood_w[i];
                    hit_pm[idx] |= pb;
                    if (P >= 2) {
                        int b = pts_bucket[i];
                        if (b >= 0 && b < P) {
                            int64_t pidx = (int64_t)b * vol_stride + idx;
                            if (n_hit_p != NULL) n_hit_p[pidx] += 1;
                            if (hit_pm_p != NULL) hit_pm_p[pidx] |= pb;
                        }
                    }
                    int iu0 = (int)floor(fu), iv0 = (int)floor(fv);
                    double ws[4];
                    int64_t idxs[4];
                    double wsum = 0.0;
                    int nw = 0;
                    for (int aa = 0; aa < 2; aa++) {
                        int iua = iu0 + aa;
                        if (iua < 0 || iua >= nu) continue;
                        double dux = (fu - (double)iua) * dxy;
                        for (int bb = 0; bb < 2; bb++) {
                            int ivb = iv0 + bb;
                            if (ivb < 0 || ivb >= nv) continue;
                            double dvy = (fv - (double)ivb) * dxy;
                            double gw = exp(-(dux * dux + dvy * dvy) * inv_2sig2);
                            ws[nw] = gw;
                            idxs[nw] = (int64_t)iz * uv_stride + (int64_t)iua * nv + ivb;
                            wsum += gw;
                            nw++;
                        }
                    }
                    if (wsum > 0.0) {
                        int b = (P >= 2) ? pts_bucket[i] : -1;
                        double aa_tot = pts_absorb[i];
                        for (int q = 0; q < nw; q++) {
                            double dA = aa_tot * (ws[q] / wsum);
                            A_hit[idxs[q]] += dA;
                            if (b >= 0 && b < P && A_hit_p != NULL) {
                                A_hit_p[(int64_t)b * vol_stride + idxs[q]] += dA;
                            }
                        }
                    }
                }
            }
        }
    }
    free(ray_fill);

    for (int r = 0; r < n_rays; r++) {
        int h0 = ray_head[r], h1 = ray_head[r + 1];
        int uniq_count = 0;
        int64_t stk_vox[64];
        double stk_wood[64], stk_abs[64], stk_fu[64], stk_fv[64];
        uint32_t stk_pb[64];
        int32_t stk_bk[64], stk_iz[64];

        for (int p = h0; p < h1; p++) {
            int i = ray_pts[p];
            if (!pts_non_gnd[i]) continue;
            double pz = pts_z[i];
            int iz = (int)floor((pz - z0) / dz);
            if (iz < 0 || iz >= nz || (z0 + (iz + 0.5) * dz) > ray_z_top) continue;
            double fu = (pts_uv[2 * i] + half_xy_m) * dxy_inv;
            double fv = (pts_uv[2 * i + 1] + half_xy_m) * dxy_inv;
            int iu = (int)nearbyint(fu);
            int iv = (int)nearbyint(fv);
            if (iu < 0 || iu >= nu || iv < 0 || iv >= nv) continue;
            int64_t vidx = (int64_t)iz * uv_stride + (int64_t)iu * nv + iv;
            double ww = pts_wood_w[i];
            double aa = pts_absorb[i];
            uint32_t pb = (uint32_t)1 << clip_i(pts_pass[i], 0, 30);
            int32_t bk = pts_bucket[i];

            int found = -1;
            for (int u = 0; u < uniq_count && u < 64; u++) {
                if (stk_vox[u] == vidx) { found = u; break; }
            }
            if (found >= 0) {
                if (ww > stk_wood[found]) stk_wood[found] = ww;
                if (aa > stk_abs[found]) { stk_abs[found] = aa; stk_fu[found] = fu; stk_fv[found] = fv; }
                stk_pb[found] |= pb;
            } else if (uniq_count < 64) {
                stk_vox[uniq_count] = vidx;
                stk_wood[uniq_count] = ww;
                stk_abs[uniq_count] = aa;
                stk_fu[uniq_count] = fu;
                stk_fv[uniq_count] = fv;
                stk_iz[uniq_count] = iz;
                stk_pb[uniq_count] = pb;
                stk_bk[uniq_count] = bk;
                uniq_count++;
            } else {
                n_hit[vidx] += 1;
                hit_wood[vidx] += ww;
                hit_pm[vidx] |= pb;
                A_hit[vidx] += aa;
            }
        }
        for (int u = 0; u < uniq_count; u++) {
            int64_t vidx = stk_vox[u];
            n_hit[vidx] += 1;
            hit_wood[vidx] += stk_wood[u];
            hit_pm[vidx] |= stk_pb[u];
            int b = stk_bk[u];
            if (P >= 2 && b >= 0 && b < P) {
                int64_t pidx = (int64_t)b * vol_stride + vidx;
                if (n_hit_p != NULL) n_hit_p[pidx] += 1;
                if (hit_pm_p != NULL) hit_pm_p[pidx] |= stk_pb[u];
            }
            double fu = stk_fu[u], fv = stk_fv[u];
            int iz = stk_iz[u];
            int iu0 = (int)floor(fu), iv0 = (int)floor(fv);
            double ws[4];
            int64_t idxs[4];
            double wsum = 0.0;
            int nw = 0;
            for (int aa = 0; aa < 2; aa++) {
                int iua = iu0 + aa;
                if (iua < 0 || iua >= nu) continue;
                double dux = (fu - (double)iua) * dxy;
                for (int bb = 0; bb < 2; bb++) {
                    int ivb = iv0 + bb;
                    if (ivb < 0 || ivb >= nv) continue;
                    double dvy = (fv - (double)ivb) * dxy;
                    double gw = exp(-(dux * dux + dvy * dvy) * inv_2sig2);
                    ws[nw] = gw;
                    idxs[nw] = (int64_t)iz * uv_stride + (int64_t)iua * nv + ivb;
                    wsum += gw;
                    nw++;
                }
            }
            if (wsum > 0.0) {
                for (int q = 0; q < nw; q++) {
                    double dA = stk_abs[u] * (ws[q] / wsum);
                    A_hit[idxs[q]] += dA;
                    if (P >= 2 && b >= 0 && b < P && A_hit_p != NULL) {
                        A_hit_p[(int64_t)b * vol_stride + idxs[q]] += dA;
                    }
                }
            } else {
                A_hit[vidx] += stk_abs[u];
                if (P >= 2 && b >= 0 && b < P && A_hit_p != NULL) {
                    A_hit_p[(int64_t)b * vol_stride + vidx] += stk_abs[u];
                }
            }
        }
    }

    double *ds_slice_arr = (double *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(double));
    double *ds_perm_arr = (double *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(double));
    int32_t *active_rays = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    int32_t *slice_head = (int32_t *)calloc((size_t)(nz + 2), sizeof(int32_t));
    int32_t *slice_fill = (int32_t *)calloc((size_t)(nz + 1), sizeof(int32_t));
    int32_t *slice_pts = (int32_t *)malloc((size_t)(n_pts > 0 ? n_pts : 1) * sizeof(int32_t));
    uint8_t *ray_blk = (uint8_t *)calloc((size_t)(n_rays > 0 ? n_rays : 1), sizeof(uint8_t));
    int32_t *touched_rays = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    double *ray_tau = (double *)calloc((size_t)(n_rays > 0 ? n_rays : 1), sizeof(double));
    double *col_tau = (double *)calloc((size_t)uv_stride, sizeof(double));
    uint32_t *ray_pb_arr = (uint32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(uint32_t));
    int32_t *ray_bk_arr = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    int32_t *bot_head = (int32_t *)calloc((size_t)(nz + 2), sizeof(int32_t));
    int32_t *bot_fill = (int32_t *)calloc((size_t)(nz + 1), sizeof(int32_t));
    int32_t *bot_rays = (int32_t *)malloc((size_t)(n_rays > 0 ? n_rays : 1) * sizeof(int32_t));
    if (!ds_slice_arr || !ds_perm_arr || !active_rays || !slice_head || !slice_fill ||
        !slice_pts || !ray_blk || !touched_rays || !ray_tau || !col_tau ||
        !ray_pb_arr || !ray_bk_arr || !bot_head || !bot_fill || !bot_rays) {
        free(ray_head); free(ray_pts);
        free(ds_slice_arr); free(ds_perm_arr); free(active_rays);
        free(slice_head); free(slice_fill); free(slice_pts);
        free(ray_blk); free(touched_rays); free(ray_tau); free(col_tau);
        free(ray_pb_arr); free(ray_bk_arr); free(bot_head); free(bot_fill); free(bot_rays);
        return -1;
    }

    int n_act_rays = 0;
    const double box_lim = half_xy_m + 2.0 * dxy;
    for (int r = 0; r < n_rays; r++) {
        double dudz = du_dz[r], dvdz = dv_dz[r];
        double dpm = sqrt(1.0 + dudz * dudz + dvdz * dvdz);
        ds_perm_arr[r] = dpm;
        ds_slice_arr[r] = dpm * dz;
        ray_pb_arr[r] = (uint32_t)1 << clip_i(ray_pass[r], 0, 30);
        ray_bk_arr[r] = (P >= 2) ? ray_bucket[r] : -1;

        double z_lo_r = (z_bot[r] - 0.65 > z0) ? (z_bot[r] - 0.65) : z0;
        double z_hi_r = (ray_z_top < z0) ? z0 : ray_z_top;
        double u_a = su[r] + (z_lo_r - sz[r]) * dudz;
        double u_b = su[r] + (z_hi_r - sz[r]) * dudz;
        double v_a = sv[r] + (z_lo_r - sz[r]) * dvdz;
        double v_b = sv[r] + (z_hi_r - sz[r]) * dvdz;
        double u_min = (u_a < u_b) ? u_a : u_b;
        double u_max = (u_a > u_b) ? u_a : u_b;
        double v_min = (v_a < v_b) ? v_a : v_b;
        double v_max = (v_a > v_b) ? v_a : v_b;
        if (u_max >= -box_lim && u_min <= box_lim && v_max >= -box_lim && v_min <= box_lim) {
            active_rays[n_act_rays++] = r;
            int izb = clip_i((int)floor((z_bot[r] + 0.65 - z0) / dz - 0.5), 0, nz);
            bot_head[izb + 1]++;
        }
    }
    for (int iz = 0; iz <= nz; iz++) bot_head[iz + 1] += bot_head[iz];
    for (int a = 0; a < n_act_rays; a++) {
        int r = active_rays[a];
        int izb = clip_i((int)floor((z_bot[r] + 0.65 - z0) / dz - 0.5), 0, nz);
        bot_rays[bot_head[izb] + bot_fill[izb]++] = r;
    }

    for (int i = 0; i < n_pts; i++) {
        int iz = clip_i((int)floor((pts_z[i] - z0) / dz), 0, nz);
        slice_head[iz + 1]++;
    }
    for (int iz = 0; iz <= nz; iz++) slice_head[iz + 1] += slice_head[iz];
    for (int i = 0; i < n_pts; i++) {
        int iz = clip_i((int)floor((pts_z[i] - z0) / dz), 0, nz);
        slice_pts[slice_head[iz] + slice_fill[iz]++] = i;
    }

    const int has_nfp = (P >= 2 && n_free_p != NULL) ? 1 : 0;
    const int has_lfp = (P >= 2 && L_free_p != NULL) ? 1 : 0;
    const int iz_top_free = clip_i((int)floor((ray_z_top - (z0 + half_dz)) / dz), -1, nz - 1);
    for (int iz = 0; iz <= iz_top_free; iz++) {
        double zk = z0 + (iz + 0.5) * dz;
        if (zk > ray_z_top) break;

        int n_touched = 0;
        int jz_lo = clip_i((int)floor((zk - 0.75 - z0) / dz), 0, nz);
        int jz_hi = clip_i((int)floor((zk + 0.75 - z0) / dz), 0, nz);
        for (int jz = jz_lo; jz <= jz_hi; jz++) {
            int p0 = slice_head[jz], p1 = slice_head[jz + 1];
            for (int p = p0; p < p1; p++) {
                int i = slice_pts[p];
                double pz = pts_z[i];
                if (pz >= zk - 0.75 && pz <= zk + 0.75) {
                    int r = ret_ray_idx[i];
                    if (r >= 0 && r < n_rays && !ray_blk[r]) {
                        ray_blk[r] = 1;
                        touched_rays[n_touched++] = r;
                    }
                }
            }
        }

        const int64_t z_off = (int64_t)iz * uv_stride;
        int32_t *nf_sl = n_free + z_off;
        uint32_t *fpm_sl = free_pm + z_off;
        double *lf_sl = L_free + z_off;
        const double zb_lim = zk - 0.65;
        const int a_end = bot_head[iz + 1];

        for (int a = 0; a < a_end; a++) {
            int r = bot_rays[a];
            if (z_bot[r] > zb_lim || ray_blk[r]) continue;

            double dz_rel = zk - sz[r];
            double fu = (su[r] + dz_rel * du_dz[r] + half_xy_m) * dxy_inv;
            double fv = (sv[r] + dz_rel * dv_dz[r] + half_xy_m) * dxy_inv;
            int iun = (int)nearbyint(fu);
            int ivn = (int)nearbyint(fv);
            uint32_t rpb = ray_pb_arr[r];
            int rbk = ray_bk_arr[r];

            if (iun >= 0 && iun < nu && ivn >= 0 && ivn < nv) {
                int64_t fidx = (int64_t)iun * nv + ivn;
                nf_sl[fidx] += 1;
                fpm_sl[fidx] |= rpb;
                if (has_nfp && rbk >= 0 && rbk < P) {
                    n_free_p[(int64_t)rbk * vol_stride + z_off + fidx] += 1;
                }
            }

            /* Normalized 2x2 Gaussian conical beam frustum free path L_free [m] */
            int iu0 = (int)floor(fu), iv0 = (int)floor(fv);
            if (iu0 < -1 || iu0 >= nu || iv0 < -1 || iv0 >= nv) continue;
            double ws[4];
            int64_t idxs[4];
            double wsum = 0.0;
            int nw = 0;
            for (int aa = 0; aa < 2; aa++) {
                int iua = iu0 + aa;
                if (iua < 0 || iua >= nu) continue;
                double dux = (fu - (double)iua) * dxy;
                for (int bb = 0; bb < 2; bb++) {
                    int ivb = iv0 + bb;
                    if (ivb < 0 || ivb >= nv) continue;
                    double dvy = (fv - (double)ivb) * dxy;
                    double gw = exp(-(dux * dux + dvy * dvy) * inv_2sig2);
                    ws[nw] = gw;
                    idxs[nw] = (int64_t)iua * nv + ivb;
                    wsum += gw;
                    nw++;
                }
            }
            if (wsum > 0.0) {
                double dsr = ds_slice_arr[r];
                for (int q = 0; q < nw; q++) {
                    double dL = dsr * (ws[q] / wsum);
                    lf_sl[idxs[q]] += dL;
                    if (has_lfp && rbk >= 0 && rbk < P) {
                        L_free_p[(int64_t)rbk * vol_stride + z_off + idxs[q]] += dL;
                    }
                }
            }
        }
        for (int t = 0; t < n_touched; t++) ray_blk[touched_rays[t]] = 0;
    }

    const double dz_inv = 1.0 / dz;
    for (int64_t idx = 0; idx < vol_stride; idx++) {
        double ah = A_hit[idx];
        double lf_sl = L_free[idx] * dz_inv;
        double p_abs = ah / (lf_sl + ah + 1.0);
        if (p_abs < 0.0) p_abs = 0.0;
        if (p_abs > 0.98) p_abs = 0.98;
        sigma_bl[idx] = (float)(-log(1.0 - p_abs) * dz_inv);
    }

    double z_ceil = (z0 + nz * dz < apex_z + 1.0) ? (z0 + nz * dz) : (apex_z + 1.0);
    for (int i = 0; i < n_pts; i++) T_pt[i] = 1.0;

    int iz_ceil = clip_i((int)floor((z_ceil - z0) / dz), -1, nz - 1);
    for (int iz = iz_ceil; iz >= 0; iz--) {
        double z_s0 = z0 + iz * dz;
        double z_s1 = z_s0 + dz;
        double top = (z_s1 < z_ceil) ? z_s1 : z_ceil;
        double d_z_full = top - z_s0;
        if (d_z_full <= 0.0) continue;

        const float *sig_sl = sigma_bl + (int64_t)iz * uv_stride;
        int p0 = slice_head[iz], p1 = slice_head[iz + 1];
        for (int p = p0; p < p1; p++) {
            int i = slice_pts[p];
            double pz = pts_z[i];
            if (pz < z_s0 || pz >= z_s1) continue;
            double d_z = top - pz;
            int r = ret_ray_idx[i];
            double tau = (r >= 0 && r < n_rays) ? ray_tau[r] : 0.0;
            if (r >= 0 && r < n_rays) {
                if (d_z > 0.0) {
                    double dz_rel = 0.5 * (top + pz) - sz[r];
                    int iu = (int)nearbyint((su[r] + dz_rel * du_dz[r] + half_xy_m) * dxy_inv);
                    int iv = (int)nearbyint((sv[r] + dz_rel * dv_dz[r] + half_xy_m) * dxy_inv);
                    if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                        tau += (double)sig_sl[(int64_t)iu * nv + iv] * ds_perm_arr[r] * d_z;
                    }
                }
            } else {
                int iu = (int)nearbyint((pts_uv[2 * i] + half_xy_m) * dxy_inv);
                int iv = (int)nearbyint((pts_uv[2 * i + 1] + half_xy_m) * dxy_inv);
                if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                    int64_t cidx = (int64_t)iu * nv + iv;
                    tau = col_tau[cidx];
                    if (d_z > 0.0) tau += (double)sig_sl[cidx] * d_z;
                }
            }
            double tv = exp(-tau);
            T_pt[i] = (tv < 1e-4) ? 1e-4 : ((tv > 1.0) ? 1.0 : tv);
        }

        double z_mid_full = 0.5 * (top + z_s0);
        for (int a = 0; a < n_act_rays; a++) {
            int r = active_rays[a];
            if (z_bot[r] > z_s1) continue;
            double dz_rel = z_mid_full - sz[r];
            int iu = (int)nearbyint((su[r] + dz_rel * du_dz[r] + half_xy_m) * dxy_inv);
            int iv = (int)nearbyint((sv[r] + dz_rel * dv_dz[r] + half_xy_m) * dxy_inv);
            if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) {
                ray_tau[r] += (double)sig_sl[(int64_t)iu * nv + iv] * ds_perm_arr[r] * d_z_full;
            }
        }
        for (int64_t c = 0; c < uv_stride; c++) col_tau[c] += (double)sig_sl[c] * d_z_full;
    }

    for (int p = slice_head[0]; p < slice_head[1]; p++) {
        int i = slice_pts[p];
        if (pts_z[i] < z0) {
            int r = ret_ray_idx[i];
            double tau = (r >= 0 && r < n_rays) ? ray_tau[r] : 0.0;
            if (r < 0 || r >= n_rays) {
                int iu = (int)nearbyint((pts_uv[2 * i] + half_xy_m) * dxy_inv);
                int iv = (int)nearbyint((pts_uv[2 * i + 1] + half_xy_m) * dxy_inv);
                if (iu >= 0 && iu < nu && iv >= 0 && iv < nv) tau = col_tau[(int64_t)iu * nv + iv];
            }
            double tv = exp(-tau);
            T_pt[i] = (tv < 1e-4) ? 1e-4 : ((tv > 1.0) ? 1.0 : tv);
        }
    }

    free(ray_head); free(ray_pts);
    free(ds_slice_arr); free(ds_perm_arr); free(active_rays);
    free(slice_head); free(slice_fill); free(slice_pts);
    free(ray_blk); free(touched_rays); free(ray_tau); free(col_tau);
    free(ray_pb_arr); free(ray_bk_arr); free(bot_head); free(bot_fill); free(bot_rays);
    return 0;
}
