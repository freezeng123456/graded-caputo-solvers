/* Checked L1 real march. See SEPARATE.md. */
#include <stddef.h>
#include <stdint.h>
#include <fenv.h>
#include <math.h>
#include <float.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64 evaluation"
#endif

int mode78(void) {
    volatile double tiny=DBL_MIN, half=0.5*tiny;
    return fegetround()==FE_TONEAREST && half+half==tiny;
}

/* Compute the signed load exactly before conversion. A narrow shortcut
   is selected once per input matrix. q is packed by strict lower rows. */
int load78(int n, int j, int narrow, const int64_t *B, const double *c,
           const double *q, const double *Y, const double *xn,
           const double *en, double *restrict b, double *stats) {
    if (!mode78()) return 0;
    const int64_t a=(int64_t)c[2*j], d=(int64_t)c[2*j+1];
    const double *row=q+j*(j-1)/2;
    double ff=0., bb=0., X=0., E=0.;
    for (int t=0;t<j;++t) {
        X=fma(row[t],xn[t],X);
        E=fma(row[t],en[t],E);
    }
    for (int i=0;i<n;++i) b[i]=0.;
    for (int t=0;t<j;++t) {
        const double *y=Y+n*t;
        const double w=row[t];
        for (int i=0;i<n;++i) b[i]=fma(w,y[i],b[i]);
    }
    if (narrow) {
        for (int i=0;i<n;++i) {
            double f=(double)(a*B[2*i]+d*B[2*i+1]);
            b[i]+=f;
            ff=fma(f,f,ff);
            bb=fma(b[i],b[i],bb);
        }
    } else {
        for (int i=0;i<n;++i) {
            double f=(double)((__int128)a*B[2*i]+(__int128)d*B[2*i+1]);
            b[i]+=f;
            ff=fma(f,f,ff);
            bb=fma(b[i],b[i],bb);
        }
    }
    stats[0]=ff; stats[1]=bb; stats[2]=X; stats[3]=E;
    return isfinite(ff) && isfinite(bb) && isfinite(X) && isfinite(E);
}

/* mode=0 verifies the unscaled proposal against b. mode=1 uses the
   independently checked column error from Factor.solve instead. */
int check78(int n, const int32_t *ptr, const int32_t *idx, const double *A,
            double s, const double *b, const double *x, int mode, double *stats) {
    if (!mode78()) return 0;
    double xx=0.,rr=0.;
    for (int i=0;i<n;++i) {
        if (!(fabs(x[i])<=0x1p86)) return 0;
        xx=fma(x[i],x[i],xx);
        if (!mode) {
            double r=fma(-s,x[i],b[i]);
            for (int k=ptr[i];k<ptr[i+1];++k)
                r=fma(-A[k],x[idx[k]],r);
            rr=fma(r,r,rr);
        }
    }
    stats[4]=xx; stats[5]=rr;
    return isfinite(xx) && isfinite(rr);
}
