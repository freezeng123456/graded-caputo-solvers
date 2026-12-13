/* M^a noncommutative implementation of the binary product, with the shared
   trailing block stored once.  Rows use m first-column lanes followed by d
   common columns.  Compile without reassociation or contraction. */
#include <float.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static int model(void) {
    volatile double tiny = DBL_MIN;
    return fegetround()==FE_TONEAREST && tiny*0.5 > 0.0 && DBL_MANT_DIG==53;
}

/* a is zero-initialized. Diagonals are positive, off-diagonals nonpositive. */
int roots(int m,int d,const double *lam,const double *theta,double *a) {
    if (!model()) return 1;
    const int w=m+d, n=(d+1)*w;
    for (int i=0;i<m;i++) a[i]=lam[i];
    for (int j=1;j<=d;j++) {
        a[j*w+m+j-1]=theta[j-1];
        if (j==1) for (int i=0;i<m;i++) a[w+i]=-theta[0];
        else a[j*w+m+j-2]=-theta[j-1];
    }
    for (int k=1;k<=64;k++,a+=n) {
        double *b=a+n;
        for (int i=0;i<m;i++) b[i]=sqrt(a[i]);
        for (int j=1;j<=d;j++) {
            const int jj=j*w+m+j-1;
            b[jj]=sqrt(a[jj]);
            for (int r=j-1;r>=1;r--) {
                const int c=m+r-1;
                double z=a[j*w+c];
                for (int s=r+1;s<j;s++) z-=b[j*w+m+s-1]*b[s*w+c];
                b[j*w+c]=z/(b[jj]+b[r*w+c]);
            }
            for (int i=0;i<m;i++) {
                double z=a[j*w+i];
                for (int s=1;s<j;s++) z-=b[j*w+m+s-1]*b[s*w+i];
                b[j*w+i]=z/(b[jj]+b[i]);
            }
        }
    }
    return 0;
}

int action(int m,int d,const double *a,uint64_t mask,int whole,double p,double *out) {
    if (!model()) return 1;
    const int w=m+d,n=(d+1)*w;
    double c[6*125];
    if (!whole && !mask) {
        const double y=1./(1.+p);
        for (int i=0;i<m;i++) {
            out[i*(d+1)]=y;
            for (int j=1;j<=d;j++) out[i*(d+1)+j]=0.;
        }
        return 0;
    }
    int k=whole?0:64;
    if (!whole) {
        while (!(mask&1)) { mask>>=1; k--; }
        mask>>=1;
    }
    memcpy(c,a+k*n,n*sizeof(double));
    for (k--;mask;k--,mask>>=1) {
        if (!(mask&1)) continue;
        const double *b=a+k*n;
        for (int j=d;j>=1;j--) {
            double *v=c+j*w;
            const double *row=b+j*w;
            for (int i=0;i<m;i++) v[i]*=row[m+j-1];
            for (int s=1;s<j;s++) {
                const double h=row[m+s-1];
                for (int i=0;i<m;i++) v[i]+=h*c[s*w+i];
            }
            for (int i=0;i<m;i++) v[i]+=row[i]*c[i];
            for (int r=1;r<=j;r++) {
                double z=row[m+r-1]*c[r*w+m+r-1];
                for (int s=r+1;s<=j;s++) z+=row[m+s-1]*c[s*w+m+r-1];
                v[m+r-1]=z;
            }
        }
        for (int i=0;i<m;i++) c[i]*=b[i];
    }
    for (int i=0;i<m;i++) c[i]=1./(c[i]+p);
    for (int j=1;j<=d;j++) {
        double *v=c+j*w;
        const double diag=v[m+j-1]+p;
        for (int i=0;i<m;i++) v[i]*=-c[i];
        for (int s=1;s<j;s++) {
            const double h=v[m+s-1];
            for (int i=0;i<m;i++) v[i]-=h*c[s*w+i];
        }
        for (int i=0;i<m;i++) v[i]/=diag;
    }
    for (int i=0;i<m;i++) for (int j=0;j<=d;j++) {
        double y=c[j*w+i];
        if (!isfinite(y) || (j==0 && y<=0.)) return 2;
        out[i*(d+1)+j]=y;
    }
    return 0;
}
