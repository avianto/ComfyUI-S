#pragma once
#include <stdint.h>
#include <stdbool.h>

double convrot(const uint16_t *src, int8_t *dst, float *scales, int rows, int cols);
// Update BF16 rows with strength * (alpha / rank) * B @ A, rounding once.
bool merge_bf16(uint16_t *base, const float *a, const float *b,
                int rows, int cols, int rank, float scale);
void unpack_bf16(const uint16_t *src, float *dst, int count);

// Per-row clipping on the 80-point ConvRot grid.
bool convrot_mse_f32(const float *src, int8_t *dst, float *scales, int rows, int cols);
bool convrot_mse(const uint16_t *src, int8_t *dst, float *scales, int rows, int cols);
bool merge_f32(float *base, const float *a, const float *b,
               int rows, int cols, int rank, float scale);
bool pack_bf16(const float *src, uint16_t *dst, int count);

// A slice of strength * kron(w1,w2). The caller validates the complete shapes.
bool merge_lokr(void *base, bool fp32, const float *w1, const float *w2,
                int first_row, int rows, int cols, int inner_rows, int inner_cols, float strength);
