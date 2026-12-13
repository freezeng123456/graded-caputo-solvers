/* Checked sparse backward Euler march. See MARCH.md for the proof. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64 evaluation"
#endif

int march76_mode(void) {
    volatile double tiny = DBL_MIN;
    volatile double half = tiny * .5;
    return fegetround() == FE_TONEAREST && half + half == tiny;
}

typedef __int128 i128;
typedef unsigned __int128 u128;

static inline u128 mag(i128 x) {
    return x < 0 ? (u128)-x : (u128)x;
}

/* The two unsigned 64-bit casts and one noncancelling add cost < 4u.
   The input is a signed integer magnitude < 2^127. */
static inline double scale128(i128 x, double scale) {
    u128 q = mag(x);
    double v = (double)(uint64_t)(q >> 64) * 0x1p64 + (double)(uint64_t)q;
    return (x < 0 ? -scale : scale)*v;
}

/* B is an n-by-2 C-order array. f approximates tau * B c, including
   cancellation. Return its squared norm. No use of a rounded copy of B. */
double march76_rhs(int n, const int64_t *B, double tau, double a, double b,
                   const double *prev, double *f, double *rhs) {
    if (!march76_mode()) return -1.;
    size_t x = 0, y = 1;
    if (fabs(a) > fabs(b)) {
        double tmp = a; a = b; b = tmp;
        x = 1; y = 0;
    }
    int e1, e2;
    int64_t s1 = (int64_t)(frexp(a, &e1) * 0x1p53);
    int64_t s2 = (int64_t)(frexp(b, &e2) * 0x1p53);
    if (a == 0.) e1 = e2;
    int d = e2-e1;
    double scale = ldexp(tau, e1-53);
    u128 limit = d <= 126 ? ((u128)1 << (126-d)) : 0;
    double f2 = 0.;
    for (size_t i=0; i<(size_t)n; ++i) {
        int64_t m = B[2*i+x], k = B[2*i+y];
        i128 p = (i128)m*s1, q = (i128)k*s2;
        double t;
        if (d == 0) {
            t = scale128(p+q, scale);
        } else if (!q) {
            t = scale128(p, scale);
        } else if (mag(q)<limit) {
            /* Signed multiplication here is bounded strictly by 2^126. */
            t = scale128(p + q*((i128)1 << d), scale);
        } else {
            /* Larger term >= 2^126 in the common units, smaller < 2^116. */
            t = tau*((double)m*a + (double)k*b);
        }
        f[i] = t;
        rhs[i] = prev[i]+t;
        f2 = fma(t,t,f2);
    }
    return f2;
}

static inline double two_sum(double a, double b, double *sum) {
    double s = a+b, v = s-a;
    *sum = s;
    return (a-(s-v))+(b-v);
}

/* X is the actual binary64 state to be returned. The solver's rounded RHS
   and its factorization play no role in this check. f already includes tau.
   In compensated mode use the first-defect construction of C59. */
int march76_defect(int n, const int32_t *ptr, const int32_t *idx,
                   const double *A, double tau, const double *prev,
                   const double *f, const double *X, int compensated,
                   double *r, double *norms) {
    if (!march76_mode()) return 0;
    double xx=0., rr=0.;
    for (int i=0; i<n; ++i) {
        double v=X[i], s;
        if (!(fabs(v) <= 0x1p200)) return 0;
        if (!compensated) {
            s = (prev[i]-v)+f[i];
            for (int k=ptr[i]; k<ptr[i+1]; ++k)
                s = fma(-tau*A[k],X[idx[k]],s);
        } else {
            double lo = two_sum(prev[i],-v,&s);
            lo += two_sum(s,f[i],&s);
            for (int k=ptr[i]; k<ptr[i+1]; ++k) {
                double a = -tau*A[k], z = X[idx[k]];
                double p = a*z, pe = fma(a,z,-p);
                double te = two_sum(s,p,&s);
                lo += pe+te;
            }
            s += lo;
            r[i] = s;
        }
        xx = fma(v,v,xx);
        rr = fma(s,s,rr);
    }
    norms[0]=xx;
    norms[1]=rr;
    return isfinite(xx) && isfinite(rr);
}
