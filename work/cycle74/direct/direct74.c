/* Compensated residual passes for an unscaled complex shift. See DIRECT.md.
   X,R,Z are complex128, interleaved pairs of doubles in Fortran order. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <fenv.h>
#include <float.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64 evaluation"
#endif

static inline int ieee_mode(void) {
    volatile double tiny = DBL_MIN;
    volatile double half = 0.5 * tiny;
    return fegetround() == FE_TONEAREST && half + half == tiny;
}

/* Reject invalid integer/stencil data before calling the factorizer. The
   positive spectral floor and symmetry remain assumptions of the caller. */
int screen(int n, int nrhs, int nnz, const int32_t *p, const int32_t *j,
           const double *a, const double *b, double *norm) {
    if (!ieee_mode()) return 1;
    if (p[0] != 0 || p[n] != nnz) return 2;
    double top=0;
    int duplicates=0;
    for (int i=0; i<n; i++) {
        if (p[i+1]<=p[i] || p[i+1]>nnz || p[i+1]-p[i]>5) return 2;
        double row=0;
        int unsorted=0, last=-1;
        for (int k=p[i]; k<p[i+1]; k++) {
            if ((unsigned)j[k]>=(unsigned)n || !(fabs(a[k])<=0x1p28)
                    || trunc(a[k])!=a[k]) return 2;
            row += fabs(a[k]);
            unsorted |= (last>=j[k]);
            last=j[k];
        }
        if (unsorted && !duplicates) {
            for (int k=p[i]; k<p[i+1]; k++)
                for (int l=p[i]; l<k; l++) duplicates |= (j[l]==j[k]);
        }
        if (row>0x1p28) return 2;
        if (row>top) top=row;
    }
    for (size_t i=0; i<(size_t)n*nrhs; i++) if (!(fabs(b[i])<=0x1p40)) return 3;
    /* With sign-cancelling duplicate entries the matrix of stored absolute
       coefficients need not be symmetric. Its Frobenius norm is at most
       sqrt(n) * top < 65536 * top. */
    *norm=duplicates ? 65536*top : top;
    return 0;
}

static inline double two_sum(double a, double b, double *sum) {
    const double s=a+b, v=s-a;
    *sum=s;
    return (a-(s-v))+(b-v);
}

static inline void add_product(double a, double b, double *hi, double *lo) {
    const double p=a*b, pe=fma(a,b,-p);
    const double se=two_sum(*hi,p,hi);
    *lo += pe+se;
}

/* Initial pass takes a real RHS B. The correction pass takes complex RHS R
   and overwrites X only after its last use in each row. B and R are never
   used as neighboring rows. The template switch is constant at call sites. */
static inline int pass(int correction, int n, int nrhs,
           const int32_t *p, const int32_t *j, const double *a, double zr, double zi,
           const double *B, double *X, double *R, const double *Z, double *stats) {
    if (!ieee_mode()) return 1;
    const double *V=correction ? Z : X;
    for (int c=0; c<nrhs; c++) {
        const size_t off=(size_t)c*n;
        double bb=0, vv=0, dd=0, tt=0;
        for (int i=0; i<n; i++) {
            const size_t k=2*(off+i);
            const double vr=V[k], vi=V[k+1];
            if (!(fabs(vr)<=0x1p64 && fabs(vi)<=0x1p64)) return 3;
            double hr=correction ? R[k] : B[off+i], hi=correction ? R[k+1] : 0.;
            double lr=0, li=0;
            if (!correction) bb=fma(hr,hr,bb);
            add_product(-zr,vr,&hr,&lr);
            add_product( zi,vi,&hr,&lr);
            add_product(-zr,vi,&hi,&li);
            add_product(-zi,vr,&hi,&li);
            for (int l=p[i]; l<p[i+1]; l++) {
                const size_t t=2*(off+j[l]);
                add_product(-a[l],V[t],  &hr,&lr);
                add_product(-a[l],V[t+1],&hi,&li);
            }
            const double dr=hr+lr, di=hi+li;
            vv=fma(vi,vi,fma(vr,vr,vv));
            dd=fma(di,di,fma(dr,dr,dd));
            if (correction) {
                const double tr=two_sum(X[k],vr,&X[k]);
                const double ti=two_sum(X[k+1],vi,&X[k+1]);
                tt=fma(ti,ti,fma(tr,tr,tt));
            } else {
                R[k]=dr;
                R[k+1]=di;
            }
        }
        if (correction) {
            stats[6*c+3]=vv;
            stats[6*c+4]=dd;
            stats[6*c+5]=tt;
        } else {
            stats[6*c]=bb;
            stats[6*c+1]=vv;
            stats[6*c+2]=dd;
        }
    }
    return 0;
}

int initial(int n, int nrhs, const int32_t *p, const int32_t *j, const double *a,
            double zr, double zi, const double *B, double *X, double *R, double *stats) {
    return pass(0,n,nrhs,p,j,a,zr,zi,B,X,R,NULL,stats);
}

int finish(int n, int nrhs, const int32_t *p, const int32_t *j, const double *a,
            double zr, double zi, double *R, const double *Z, double *X, double *stats) {
    return pass(1,n,nrhs,p,j,a,zr,zi,NULL,X,R,Z,stats);
}
