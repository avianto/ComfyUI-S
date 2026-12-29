#include <Accelerate/Accelerate.h>
#include "ConversionKernels.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

void unpack_bf16(const uint16_t *src, float *dst, int count) {
    for (int i = 0; i < count; ++i) {
        uint32_t bits = (uint32_t)src[i] << 16;
        memcpy(dst + i, &bits, sizeof(bits));
    }
}

bool merge_bf16(uint16_t *base, const float *a, const float *b,
                int rows, int cols, int rank, float scale) {
    if (rows <= 0 || cols <= 0 || rank <= 0 || !isfinite(scale)) return false;
    size_t n = (size_t)rows * cols;
    float *delta = calloc(n, sizeof(float));
    if (!delta) return false;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, rank,
                1.f, b, rank, a, cols, 0.f, delta, cols);
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = (uint32_t)base[i] << 16;
        float value;
        memcpy(&value, &bits, sizeof(bits));
        value += scale * delta[i];
        memcpy(&bits, &value, sizeof(bits));
        bits += 0x7fff + ((bits >> 16) & 1);
        if (!isfinite(value) || (bits & 0x7f800000u) == 0x7f800000u) { free(delta); return false; }
        base[i] = bits >> 16;
    }
    free(delta);
    return true;
}

bool merge_f32(float *base, const float *a, const float *b,
               int rows, int cols, int rank, float scale) {
    if (rows <= 0 || cols <= 0 || rank <= 0 || !isfinite(scale)) return false;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, rank,
                scale, b, rank, a, cols, 1.f, base, cols);
    for (size_t i = 0; i < (size_t)rows * cols; ++i)
        if (!isfinite(base[i])) return false;
    return true;
}

bool pack_bf16(const float *src, uint16_t *dst, int count) {
    for (int i = 0; i < count; ++i) {
        uint32_t bits;
        memcpy(&bits, src+i, sizeof(bits));
        if (!isfinite(src[i])) return false;
        bits += 0x7fff + ((bits >> 16) & 1);
        if ((bits & 0x7f800000u) == 0x7f800000u) return false;
        dst[i] = bits >> 16;
    }
    return true;
}

bool merge_lokr(void *base, bool fp32, const float *w1, const float *w2,
                int first_row, int rows, int cols, int inner_rows, int inner_cols, float strength) {
    if (first_row < 0 || rows <= 0 || cols <= 0 || inner_rows <= 0 || inner_cols <= 0 ||
        cols % inner_cols || !isfinite(strength)) return false;
    const int outer_cols = cols / inner_cols;
    float *row = fp32 ? NULL : malloc(sizeof(float) * cols);
    if (!fp32 && !row) return false;
    for (int i = 0; i < rows; ++i) {
        size_t offset = (size_t)i * cols;
        float *dst = fp32 ? (float *)base + offset : row;
        if (!fp32) unpack_bf16((uint16_t *)base + offset, dst, cols);
        const float *outer = w1 + (size_t)((first_row + i) / inner_rows) * outer_cols;
        const float *inner = w2 + (size_t)((first_row + i) % inner_rows) * inner_cols;
        for (int j = 0; j < outer_cols; ++j) {
            for (int k = 0; k < inner_cols; ++k)
                dst[j*inner_cols+k] += (outer[j] * inner[k]) * strength;
        }
        if (fp32) {
            for (int j = 0; j < cols; ++j) if (!isfinite(dst[j])) return false;
        } else if (!pack_bf16(row, (uint16_t *)base + offset, cols)) {
            free(row);
            return false;
        }
    }
    free(row);
    return true;
}
