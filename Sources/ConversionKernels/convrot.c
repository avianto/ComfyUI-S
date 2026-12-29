// CPU-only converter for BF16 LTX weights. Uses the same regular H4 as
// SDXLEngine.hadamardMatrix, four Kronecker factors per group of 256.
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "rotate.h"


// Quantization error and energy in the orthogonal basis equal those after
// inverse rotation. Accumulate in double between rows, including zero rows.
double convrot(const uint16_t *restrict src, int8_t *restrict dst, float *restrict scales,
               int rows, int cols) {
    if (cols%256 || cols<=0 || rows<=0) return NAN;
    float *x=malloc(sizeof(float)*cols);
    if (!x) return NAN;
    double error=0, energy=0;
    for (int i=0; i<rows; ++i) {
        for (int j=0; j<cols; ++j) {
            uint32_t bits=(uint32_t)src[j]<<16;
            if ((bits & 0x7f800000u) == 0x7f800000u) { free(x); return NAN; }
            memcpy(x+j, &bits, sizeof(bits));
        }
        for (int j=0; j<cols; j+=256) rotate(x+j);
        float peak=0;
        for (int j=0; j<cols; ++j) peak=fmaxf(peak,fabsf(x[j]));
        if (!isfinite(peak)) { free(x); return NAN; }
        float scale=fmaxf(peak/16.f,1e-12f)/127.f;
        scales[i]=scale;
        float e=0, w=0;
        for (int j=0; j<cols; ++j) {
            float v=x[j]/16.f;
            float q=nearbyintf(v/scale);
            dst[j]=(int8_t)q;
            float residual=v-q*scale;
            e+=residual*residual;
            w+=v*v;
        }
        error+=e;
        energy+=w;
        src+=cols;
        dst+=cols;
    }
    free(x);
    return sqrt(error/fmax(energy,1e-30));
}
