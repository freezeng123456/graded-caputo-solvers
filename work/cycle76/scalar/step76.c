/* Binary64 scalar time transfer. The proof and domain are in SCALAR.md. */
#include <math.h>
#include <float.h>
#include <fenv.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64 evaluation"
#endif

static inline int valid_grid(int n, const double *tau) {
    volatile double tiny=DBL_MIN, half=0.5*tiny;
    if (fegetround()!=FE_TONEAREST || half+half!=tiny) return -1;
    if (n<1 || n>8192) return -2;
    for (int i=0; i<n; ++i) {
        uint64_t u;
        memcpy(&u,&tau[i],sizeof u);
        if ((u & UINT64_C(0xfffffffffffff)) ||
            !(tau[i]>=0x1p-40 && tau[i]<=0x1p10)) return -2;
    }
    return 0;
}

/* Upper bounds on the complements of the LDL pivots. */
static int below(int n, const double *tau, double p, double M) {
    const double h=(1.0+0x1p-50)/(M*M);
    double y=h;
    if (!(y<1.0)) return 0;
    for (int j=1; j<n; ++j) {
        const double d=1.0+tau[j]*p, ratio=tau[j]/tau[j-1];
        y=(h+(ratio*y)/((1.0-y)*(d*d)))*(1.0+0x1p-48);
        if (!(y<1.0)) return 0;
    }
    return 1;
}

int ldlt76(int n, const double *tau, double p, double M) {
    int err=valid_grid(n,tau);
    if (err) return err;
    if (!(p>=1.0 && p<=0x1p28 && M>=1.0 && M<=0x1p38)) return -3;
    return below(n,tau,p,M);
}

/* A priori ||K|| <= n sqrt(tau_max/tau_min) <= 2^38 even if
   the finite precision test is inconclusive at the upper endpoint. */
int exponent76(int n, const double *tau, double p) {
    int err=valid_grid(n,tau);
    if (err) return err;
    if (!(p>=1.0 && p<=0x1p28)) return -3;
    int a=0, b=38;
    while (b-a>1) {
        const int m=(a+b)/2;
        if (below(n,tau,p,(double)(UINT64_C(1)<<m))) b=m;
        else a=m;
    }
    return b;
}

static inline double two_sum(double a, double b, double *s) {
    const double h=a+b, z=h-a;
    *s=h;
    return (a-(h-z))+(b-z);
}

/* Each group of 4 independent recurrences exposes instruction-level
   parallelism without changing the order of the arithmetic in a lane. */
static inline void solve(int n, int width, int dd, const double *p,
                         const double *tau, const double *hi, const double *lo,
                         double *restrict out) {
    double h[4]={0}, l[4]={0};
    for (int j=0; j<n; ++j) {
        const double t=tau[j], c=hi[j];
        for (int i=0; i<width; ++i) {
            if (dd) {
                double d,s;
                const double a=t*p[i];
                const double dl=two_sum(1.0,a,&d);
                const double inv=1.0/d;
                const double e=two_sum(h[i],t*c,&s);
                const double w=(l[i]+t*lo[j])+e;
                const double q=s*inv;
                const double r=fma(-dl,q,fma(-d,q,s));
                const double z=(r+w)*inv;
                l[i]=two_sum(q,z,&h[i]);
            } else {
                h[i]=fma(t,c,h[i])/(1.0+t*p[i]);
            }
            out[(size_t)i*n+j]=h[i];
        }
    }
}

int step76(int k, int n, int dd, const double *p, const double *tau,
           const double *hi, const double *lo, double *out) {
    int err=valid_grid(n,tau);
    if (err) return err;
    if (k<=0) return -3;
    for (int i=0; i<k; ++i)
        if (!(1.0<=p[i] && p[i]<=0x1p28)) return -3;
    for (int j=0; j<n; ++j) {
        const double a=fabs(hi[j]);
        if (!(a<=1.0 && (a==0.0 || a>=0x1p-321) &&
              fabs(lo[j])<=0x1p-52*a)) return -4;
    }
    int i=0;
    if (dd) {
        for (; i+4<=k; i+=4)
            solve(n,4,1,p+i,tau,hi,lo,out+(size_t)i*n);
        for (; i<k; ++i)
            solve(n,1,1,p+i,tau,hi,lo,out+(size_t)i*n);
    } else {
        for (; i+4<=k; i+=4)
            solve(n,4,0,p+i,tau,hi,lo,out+(size_t)i*n);
        for (; i<k; ++i)
            solve(n,1,0,p+i,tau,hi,lo,out+(size_t)i*n);
    }
    return 0;
}
