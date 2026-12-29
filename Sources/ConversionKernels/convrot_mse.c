// Krea 2 and MOSS. Minimize the row error after rotation, with the same 80 clipping
// candidates as Comfy-Org/comfy-model-tools (quant_int8_convrot.py).
#include "ConversionKernels.h"
#include "rotate.h"
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static float squared_error(const float *x, int cols, float scale) {
    const float32x4_t s = vdupq_n_f32(scale), cap = vdupq_n_f32(127.f);
    float32x4_t sums[4] = {0};
    for (int j = 0; j < cols; j += 16) {
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            float32x4_t v = vabsq_f32(vld1q_f32(x + j + p*4));
            float32x4_t q = vminq_f32(vrndnq_f32(vdivq_f32(v, s)), cap);
            float32x4_t r = vsubq_f32(v, vmulq_f32(q, s));
            sums[p] = vfmaq_f32(sums[p], r, r);
        }
    }
    return vaddvq_f32(sums[0] + sums[1] + sums[2] + sums[3]);
}

static bool quantize_row(const uint16_t *src, const float *fp, int8_t *dst, float *scale, float *x, int cols) {
    if (fp) {
        memcpy(x, fp, sizeof(float) * cols);
    } else for (int j = 0; j < cols; ++j) {
        uint32_t bits = (uint32_t)src[j] << 16;
        memcpy(x+j, &bits, sizeof(bits));
    }
    for (int j = 0; j < cols; j += 256) rotate(x+j);
    float peak = 0;
    for (int j = 0; j < cols; ++j) {
        x[j] *= 0.0625f;
        if (!isfinite(x[j])) return false;
        peak = fmaxf(peak, fabsf(x[j]));
    }
    float best = INFINITY;
    for (int k = 79; k >= 0; --k) {
        float alpha = (float)(0.55 + 0.45 * k / 79.);
        float trial = fmaxf(peak * alpha / 127.f, 1e-30f);
        // Smaller scales only increase the clipping error at the peak.
        float delta = peak - 127.f * trial;
        if (delta > 0 && delta * delta > best) break;
        float cost = squared_error(x, cols, trial);
        if (cost <= best) { *scale = trial; best = cost; }
    }
    if (!isfinite(best)) return false;
    for (int j = 0; j < cols; ++j)
        dst[j] = (int8_t)fminf(127.f, fmaxf(-127.f, nearbyintf(x[j] / *scale)));
    return true;
}

static bool mse(const uint16_t *src, const float *fp, int8_t *dst, float *scales, int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % 256) return false;
    __block atomic_bool valid = true;
    dispatch_apply((rows + 7) / 8, DISPATCH_APPLY_AUTO, ^(size_t group) {
        float *x = malloc(sizeof(float) * cols);
        size_t end = (group+1)*8;
        for (size_t i = group*8; i < end && i < (size_t)rows; ++i) {
            if (!x || !quantize_row(src ? src+i*cols : NULL, fp ? fp+i*cols : NULL, dst+i*cols, scales+i, x, cols)) {
                atomic_store(&valid, false);
                break;
            }
        }
        free(x);
    });
    return atomic_load(&valid);
}

bool convrot_mse(const uint16_t *src, int8_t *dst, float *scales, int rows, int cols) {
    return mse(src, NULL, dst, scales, rows, cols);
}

bool convrot_mse_f32(const float *src, int8_t *dst, float *scales, int rows, int cols) {
    return mse(NULL, src, dst, scales, rows, cols);
}
