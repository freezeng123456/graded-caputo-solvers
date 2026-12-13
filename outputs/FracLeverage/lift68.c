/* P is packed in blocks of ROWS consecutive rows, column by column.
   For every output element the recurrence is exactly
       x_0 = 0, x_{k+1} = RN64((double)P[i,k] * C[k,j] + x_k)
   with one fused rounding per column, no partial-sum reductions. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <fenv.h>

#ifndef ROWS
#define ROWS 16
#endif
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53 &&
               sizeof(float) == 4 && sizeof(double) == 8, "binary32 and binary64 required");
_Static_assert(ROWS % 4 == 0, "rows must be a multiple of four");

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

int lift68_model(void) {
#if defined(__aarch64__)
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    /* No flushing inputs/outputs, alternate handling or directed rounding. */
    return (fpcr & ((7ULL << 22) | 3ULL)) == 0;
#else
    volatile double tiny = DBL_MIN;
    volatile float small = FLT_TRUE_MIN;
    return fegetround() == FE_TONEAREST && tiny * .5 > 0. && (double)small > 0.;
#endif
}

int lift68(size_t blocks, size_t m, const float *restrict p,
           const double *restrict c, double *restrict out) {
    if (!lift68_model()) return 1;
    /* Even for m <= 2^32, the sum of absolute products is <= 2^1010. */
    for (size_t k = 0; k < 2*m; k++)
        if (!(fabs(c[k]) <= 0x1p850)) return 2;
    for (size_t b = 0; b < blocks; b++, out += 2*ROWS) {
#if defined(__aarch64__)
        float64x2_t x[ROWS/2] = {0}, y[ROWS/2] = {0};
        for (size_t k = 0; k < m; k++, p += ROWS) {
            const float64x2_t ck = vld1q_f64(c + 2*k);
#pragma clang loop unroll(full)
            for (int t = 0; t < ROWS/2; t += 2) {
                const float32x4_t v = vld1q_f32(p + 2*t);
                const float64x2_t lo = vcvt_f64_f32(vget_low_f32(v));
                const float64x2_t hi = vcvt_high_f64_f32(v);
                x[t]   = vfmaq_laneq_f64(x[t],   lo, ck, 0);
                y[t]   = vfmaq_laneq_f64(y[t],   lo, ck, 1);
                x[t+1] = vfmaq_laneq_f64(x[t+1], hi, ck, 0);
                y[t+1] = vfmaq_laneq_f64(y[t+1], hi, ck, 1);
            }
        }
#pragma clang loop unroll(full)
        for (int t = 0; t < ROWS/2; t++) {
            const float64x2x2_t z = {{x[t], y[t]}};
            vst2q_f64(out + 4*t, z);
        }
#else
        double z[2*ROWS] = {0};
        for (size_t k = 0; k < m; k++, p += ROWS)
            for (int t = 0; t < ROWS; t++)
                for (int j = 0; j < 2; j++)
                    z[2*t+j] = fma((double)p[t], c[2*k+j], z[2*t+j]);
        for (int t = 0; t < 2*ROWS; t++) out[t] = z[t];
#endif
    }
    return 0;
}
