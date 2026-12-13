/* Two short sparse passes for refine59.py. Compile with strict binary64,
   no reassociation or implicit contraction. See REFINE.md for the bounds. */
#include <math.h>
#include <float.h>
#include <fenv.h>
#include <stdint.h>
#include <stddef.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64 evaluation"
#endif

static inline int ieee_mode(void) {
    volatile double tiny = DBL_MIN;
    volatile double half = 0.5 * tiny;
    return fegetround() == FE_TONEAREST && half + half == tiny;
}

static inline double two_sum(double a, double b, double *sum) {
    const double s = a+b, v = s-a;
    *sum = s;
    return (a-(s-v))+(b-v);
}

static inline void add_product(double a, double b, double *hi, double *lo) {
    const double p = a*b, pe = fma(a,b,-p);
    const double se = two_sum(*hi,p,hi);
    *lo += pe+se;
}

/* B, X, R, Z are Fortran-contiguous. Stats is C-contiguous, r rows of 6. */
int first_defect(int n, int r, int nnz, const int32_t *ptr, const int32_t *idx,
                 const double *a, double s, double ell, const double *B,
                 const double *X, double *R, double *stats) {
    if (!ieee_mode()) return 1;
    if (ptr[0] != 0 || ptr[n] != nnz) return 2;
    for (int j=0; j<r; ++j) {
        const size_t off = (size_t)j*n;
        double bb=0, xx=0, rr=0;
        for (int i=0; i<n; ++i) {
            const double b = B[off+i], x = X[off+i];
            if (!(fabs(b)<=0x1p40 && fabs(x)<=0x1p64)) return 3;
            if (ptr[i+1]<ptr[i] || ptr[i+1]>nnz || ptr[i+1]-ptr[i]>5) return 2;
            double hi=0, lo=0;
            add_product(ell,b,&hi,&lo);
            add_product(s,b,&hi,&lo);
            add_product(-s,x,&hi,&lo);
            for (int k=ptr[i]; k<ptr[i+1]; ++k) {
                if ((unsigned)idx[k]>=(unsigned)n || !(fabs(a[k])<=0x1p28)) return 2;
                add_product(-a[k],X[off+idx[k]],&hi,&lo);
            }
            const double d = hi+lo;
            R[off+i] = d;
            bb = fma(b,b,bb);
            xx = fma(x,x,xx);
            rr = fma(d,d,rr);
        }
        stats[6*j] = bb;
        stats[6*j+1] = xx;
        stats[6*j+2] = rr;
    }
    return 0;
}

int second_defect(int n, int r, const int32_t *ptr, const int32_t *idx,
                  const double *a, double s, const double *R, const double *Z,
                  double *X, double *stats) {
    if (!ieee_mode()) return 1;
    for (int j=0; j<r; ++j) {
        const size_t off = (size_t)j*n;
        double zz=0, qq=0, tt=0;
        for (int i=0; i<n; ++i) {
            const double z = Z[off+i];
            if (!(fabs(z)<=0x1p64)) return 3;
            double q = fma(-s,z,R[off+i]);
            for (int k=ptr[i]; k<ptr[i+1]; ++k)
                q = fma(-a[k],Z[off+idx[k]],q);
            const double t = two_sum(X[off+i],z,&X[off+i]);
            zz = fma(z,z,zz);
            qq = fma(q,q,qq);
            tt = fma(t,t,tt);
        }
        stats[6*j+3] = zz;
        stats[6*j+4] = qq;
        stats[6*j+5] = tt;
    }
    return 0;
}
