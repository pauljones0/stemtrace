/* C99 accelerated kernels for Phase 10 (`v14`, `v0=0.05 m`, 12-bit 4-curve) SylvaOmni-v2 / Lite ONNX packing. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float clamp_f32(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline uint64_t split12_u64(uint64_t v) {
    v &= 0xFFFULL;
    v = (v | (v << 16)) & 0x0F0000FFULL;
    v = (v | (v << 8)) & 0x0F00F00FULL;
    v = (v | (v << 4)) & 0xC30C30C3ULL;
    v = (v | (v << 2)) & 0x249249249ULL;
    return v;
}

/* Exact 12-bit 4-permutation Morton codes matching `sylva_omni_v14._morton_3d_v14`. */
int c_morton_3d_v14(
    int64_t n,
    const int64_t *q_xyz,
    int order_id,
    int64_t *out_code
) {
    static const int perms[4][3] = {
        {0, 1, 2},
        {1, 0, 2},
        {2, 0, 1},
        {1, 2, 0},
    };
    int oid = ((order_id % 4) + 4) % 4;
    int px = perms[oid][0];
    int py = perms[oid][1];
    int pz = perms[oid][2];
    for (int64_t i = 0; i < n; i++) {
        uint64_t cx = (uint64_t)clamp_i64(q_xyz[3 * i + px], 0, 4095);
        uint64_t cy = (uint64_t)clamp_i64(q_xyz[3 * i + py], 0, 4095);
        uint64_t cz = (uint64_t)clamp_i64(q_xyz[3 * i + pz], 0, 4095);
        uint64_t code = split12_u64(cx) | (split12_u64(cy) << 1) | (split12_u64(cz) << 2);
        out_code[i] = (int64_t)code;
    }
    return 0;
}

/* Exact 12-bit Skilling 3D Hilbert curve codes matching `sylva_omni_v14._hilbert_3d_codes_v14`. */
int c_hilbert_3d_v14(
    int64_t n,
    const int64_t *q_xyz,
    int transpose_xy,
    int64_t *out_code
) {
    for (int64_t i = 0; i < n; i++) {
        int64_t ix = clamp_i64(q_xyz[3 * i + 0], 0, 4095);
        int64_t iy = clamp_i64(q_xyz[3 * i + 1], 0, 4095);
        int64_t iz = clamp_i64(q_xyz[3 * i + 2], 0, 4095);
        uint32_t x0 = (uint32_t)(transpose_xy ? iy : ix);
        uint32_t x1 = (uint32_t)(transpose_xy ? ix : iy);
        uint32_t x2 = (uint32_t)iz;

        uint32_t q = 1U << 11;
        while (q > 1U) {
            uint32_t p = q - 1U;
            if (x0 & q) {
                x0 ^= p;
            }
            if (x1 & q) {
                x0 ^= p;
            } else {
                uint32_t t = (x0 ^ x1) & p;
                x0 ^= t;
                x1 ^= t;
            }
            if (x2 & q) {
                x0 ^= p;
            } else {
                uint32_t t = (x0 ^ x2) & p;
                x0 ^= t;
                x2 ^= t;
            }
            q >>= 1;
        }

        x1 ^= x0;
        x2 ^= x1;
        uint32_t t = 0U;
        q = 1U << 11;
        while (q > 1U) {
            if (x2 & q) {
                t ^= (q - 1U);
            }
            q >>= 1;
        }
        x0 ^= t;
        x1 ^= t;
        x2 ^= t;

        int64_t code = 0;
        for (int b = 11; b >= 0; b--) {
            int64_t b0 = (int64_t)((x0 >> b) & 1U);
            int64_t b1 = (int64_t)((x1 >> b) & 1U);
            int64_t b2 = (int64_t)((x2 >> b) & 1U);
            code = (code << 3) | (b0 << 2) | (b1 << 1) | b2;
        }
        out_code[i] = code;
    }
    return 0;
}

static void jacobi_3x3_fp32(const float *cov9, float *evals3, float *evecs9) {
    float a[3][3];
    float v[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            a[i][j] = 0.5f * (cov9[3 * i + j] + cov9[3 * j + i]);
            v[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 5; sw++) {
        for (int pi = 0; pi < 3; pi++) {
            int p = pairs[pi][0];
            int q = pairs[pi][1];
            float apq = a[p][q];
            if (fabsf(apq) <= 1e-12f) {
                continue;
            }
            float app = a[p][p];
            float aqq = a[q][q];
            float tau = (aqq - app) / (2.0f * apq);
            float sgn = (tau >= 0.0f) ? 1.0f : -1.0f;
            float t = sgn / (fabsf(tau) + sqrtf(1.0f + tau * tau));
            float c = 1.0f / sqrtf(1.0f + t * t);
            float s = t * c;
            int r = 3 - p - q;
            float apr = a[p][r];
            float aqr = a[q][r];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0f;
            a[q][p] = 0.0f;
            float npr = c * apr - s * aqr;
            float nqr = s * apr + c * aqr;
            a[p][r] = npr;
            a[r][p] = npr;
            a[q][r] = nqr;
            a[r][q] = nqr;
            for (int row = 0; row < 3; row++) {
                float vp = v[row][p];
                float vq = v[row][q];
                v[row][p] = c * vp - s * vq;
                v[row][q] = s * vp + c * vq;
            }
        }
    }
    float ev[3] = {a[0][0], a[1][1], a[2][2]};
    int ord[3] = {0, 1, 2};
    for (int i = 0; i < 2; i++) {
        for (int j = i + 1; j < 3; j++) {
            if (ev[ord[j]] < ev[ord[i]]) {
                int tmp = ord[i];
                ord[i] = ord[j];
                ord[j] = tmp;
            }
        }
    }
    for (int c_i = 0; c_i < 3; c_i++) {
        evals3[c_i] = ev[ord[c_i]];
        for (int row = 0; row < 3; row++) {
            evecs9[3 * row + c_i] = v[row][ord[c_i]];
        }
    }
}

/* Single-pass voxel pooling (`xyz_out`, optional `feat_out`, optional 8-ch covariance + Jacobi geo_stats). */
int c_voxel_pool_reduce_v14(
    int64_t n,
    int64_t m,
    int c_feat,
    double v_size_for_geo,
    const float *xyz_in,
    const float *feat_in,
    const int64_t *inv,
    const float *cnt_in,
    float *xyz_out,
    float *feat_out,
    float *geo_out
) {
    memset(xyz_out, 0, (size_t)m * 3U * sizeof(float));
    for (int64_t i = 0; i < n; i++) {
        int64_t dst = inv[i];
        xyz_out[3 * dst + 0] += xyz_in[3 * i + 0];
        xyz_out[3 * dst + 1] += xyz_in[3 * i + 1];
        xyz_out[3 * dst + 2] += xyz_in[3 * i + 2];
    }
    for (int64_t v = 0; v < m; v++) {
        float den = cnt_in[v] > 1.0f ? cnt_in[v] : 1.0f;
        xyz_out[3 * v + 0] /= den;
        xyz_out[3 * v + 1] /= den;
        xyz_out[3 * v + 2] /= den;
    }

    if (feat_in != NULL && feat_out != NULL && c_feat > 0) {
        memset(feat_out, 0, (size_t)m * (size_t)c_feat * sizeof(float));
        for (int64_t i = 0; i < n; i++) {
            const float *src = feat_in + i * c_feat;
            float *dst = feat_out + inv[i] * c_feat;
            for (int c = 0; c < c_feat; c++) {
                dst[c] += src[c];
            }
        }
        for (int64_t v = 0; v < m; v++) {
            float den = cnt_in[v] > 1.0f ? cnt_in[v] : 1.0f;
            float *dst = feat_out + v * c_feat;
            for (int c = 0; c < c_feat; c++) {
                dst[c] /= den;
            }
        }
    }

    if (v_size_for_geo > 0.0 && geo_out != NULL) {
        float *cov = (float *)calloc((size_t)m * 9U, sizeof(float));
        if (!cov) {
            return -1;
        }
        for (int64_t i = 0; i < n; i++) {
            int64_t v = inv[i];
            float dx = xyz_in[3 * i + 0] - xyz_out[3 * v + 0];
            float dy = xyz_in[3 * i + 1] - xyz_out[3 * v + 1];
            float dz = xyz_in[3 * i + 2] - xyz_out[3 * v + 2];
            float *cv = cov + v * 9;
            cv[0] += dx * dx; cv[1] += dx * dy; cv[2] += dx * dz;
            cv[3] += dy * dx; cv[4] += dy * dy; cv[5] += dy * dz;
            cv[6] += dz * dx; cv[7] += dz * dy; cv[8] += dz * dz;
        }
        const float vs_inv = 1.0f / (float)v_size_for_geo;
        for (int64_t v = 0; v < m; v++) {
            float den = cnt_in[v] > 1.0f ? cnt_in[v] : 1.0f;
            float *cv = cov + v * 9;
            for (int k = 0; k < 9; k++) {
                cv[k] /= den;
            }
            float *go = geo_out + v * 8;
            go[0] = clamp_f32(sqrtf((cv[0] > 0.0f ? cv[0] : 0.0f) + 1e-6f) * vs_inv, 0.0f, 1.5f);
            go[1] = clamp_f32(sqrtf((cv[4] > 0.0f ? cv[4] : 0.0f) + 1e-6f) * vs_inv, 0.0f, 1.5f);
            go[2] = clamp_f32(sqrtf((cv[8] > 0.0f ? cv[8] : 0.0f) + 1e-6f) * vs_inv, 0.0f, 1.5f);
            if (cnt_in[v] >= 2.0f) {
                float reg_cov[9];
                memcpy(reg_cov, cv, sizeof(reg_cov));
                reg_cov[0] += 1.00e-5f;
                reg_cov[4] += 1.25e-5f;
                reg_cov[8] += 1.75e-5f;
                float evals[3], evecs[9];
                jacobi_3x3_fp32(reg_cov, evals, evecs);
                float l3 = evals[0] > 1e-6f ? evals[0] : 1e-6f;
                float l2 = evals[1] > 1e-6f ? evals[1] : 1e-6f;
                float l1 = evals[2] > 1e-5f ? evals[2] : 1e-5f;
                go[3] = clamp_f32((l1 - l2) / l1, 0.0f, 1.0f);
                go[4] = clamp_f32((l2 - l3) / l1, 0.0f, 1.0f);
                go[5] = clamp_f32(l3 / l1, 0.0f, 1.0f);
                go[6] = fabsf(evecs[2 * 3 + 2]);
                go[7] = fabsf(evecs[2 * 3 + 0]);
            } else {
                go[3] = 0.0f;
                go[4] = 0.0f;
                go[5] = 1.0f;
                go[6] = 0.0f;
                go[7] = 0.0f;
            }
        }
        free(cov);
    }
    return 0;
}

/* Fast binary-search 3x3x3 + 7-axial sparse voxel neighbors on 12-bit `[0, 4090]^3` grid. */
int c_build_3x3x3_neighbors_v14(
    int64_t m,
    const int64_t *uniq_keys,
    const int64_t *q_xyz,
    int64_t *nbr27_out,
    int64_t *nbr7_out
) {
    static const int axial_7[7] = {13, 4, 22, 10, 16, 12, 14};
    if (m <= 0) {
        return 0;
    }
    for (int64_t i = 0; i < m; i++) {
        int64_t qx = q_xyz[3 * i + 0];
        int64_t qy = q_xyz[3 * i + 1];
        int64_t qz = q_xyz[3 * i + 2];
        int k = 0;
        for (int dx = -1; dx <= 1; dx++) {
            int64_t nx = qx + dx;
            int bx_ok = (nx >= 0 && nx <= 4090);
            for (int dy = -1; dy <= 1; dy++) {
                int64_t ny = qy + dy;
                int by_ok = bx_ok && (ny >= 0 && ny <= 4090);
                for (int dz = -1; dz <= 1; dz++) {
                    int64_t nz = qz + dz;
                    int64_t ans = m;
                    if (by_ok && nz >= 0 && nz <= 4090) {
                        int64_t key = (nx << 24) | (ny << 12) | nz;
                        int64_t lo = 0, hi = m - 1;
                        while (lo <= hi) {
                            int64_t mid = lo + ((hi - lo) >> 1);
                            int64_t mv = uniq_keys[mid];
                            if (mv == key) {
                                ans = mid;
                                break;
                            }
                            if (mv < key) {
                                lo = mid + 1;
                            } else {
                                hi = mid - 1;
                            }
                        }
                    }
                    nbr27_out[i * 27 + k] = ans;
                    k++;
                }
            }
        }
        for (int a = 0; a < 7; a++) {
            nbr7_out[i * 7 + a] = nbr27_out[i * 27 + axial_7[a]];
        }
    }
    return 0;
}

/* Pack padded serialized transformer patches (`inv`, `px_rel`, `bias`, `vflat`) in one linear pass. */
int c_pack_blk_geom_v14(
    int64_t m,
    int patch_size,
    int64_t np_cnt,
    const int64_t *perm,
    const float *xyz_s,
    int64_t *inv_out,
    float *px_rel_out,
    float *bias_out,
    int64_t *vflat_out
) {
    for (int64_t j = 0; j < m; j++) {
        inv_out[perm[j]] = j;
    }
    const int64_t tot = np_cnt * (int64_t)patch_size;
    for (int64_t b = 0; b < np_cnt; b++) {
        int64_t start = b * (int64_t)patch_size;
        int64_t end = start + (int64_t)patch_size;
        if (end > m) {
            end = m;
        }
        int64_t valid_cnt = end - start;
        float mx = 0.0f, my = 0.0f, mz = 0.0f;
        for (int64_t j = start; j < end; j++) {
            int64_t pid = perm[j];
            mx += xyz_s[3 * pid + 0];
            my += xyz_s[3 * pid + 1];
            mz += xyz_s[3 * pid + 2];
        }
        float den = valid_cnt > 0 ? (float)valid_cnt : 1.0f;
        mx /= den;
        my /= den;
        mz /= den;
        for (int p = 0; p < patch_size; p++) {
            int64_t fidx = start + p;
            if (fidx < m) {
                int64_t pid = perm[fidx];
                px_rel_out[3 * fidx + 0] = xyz_s[3 * pid + 0] - mx;
                px_rel_out[3 * fidx + 1] = xyz_s[3 * pid + 1] - my;
                px_rel_out[3 * fidx + 2] = xyz_s[3 * pid + 2] - mz;
                bias_out[fidx] = 0.0f;
                vflat_out[fidx] = fidx;
            } else if (fidx < tot) {
                px_rel_out[3 * fidx + 0] = 0.0f;
                px_rel_out[3 * fidx + 1] = 0.0f;
                px_rel_out[3 * fidx + 2] = 0.0f;
                bias_out[fidx] = -10000.0f;
                vflat_out[fidx] = m;
            }
        }
    }
    return 0;
}
