/* Half-order Caputo L1 on integer-power grids. Arithmetic contract in HALF.md. */
#include <math.h>
#include <float.h>
#include <fenv.h>
#include <stddef.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64 evaluation"
#endif

enum { MAXN = 2048, WIDTH = 16, CHUNK = 16 };

static int arithmetic(void) {
    volatile double tiny=DBL_MIN, half=0.5*tiny;
    return fegetround()==FE_TONEAREST && half+half==tiny;
}

static inline double gap(const double *hi, const double *lo, int i, int j) {
    return (hi[i]-hi[j])+(lo[i]-lo[j]);
}

/* q stores -D_ij by rows, strict lower triangle only. T stores unscaled steps. */
int make78(int n, const double *hi, const double *lo,
           double *restrict q, double *restrict d, double *restrict T) {
    if (!arithmetic()) return -1;
    if (n<1 || n>MAXN) return -2;
    const double scale=sqrt(hi[n])/0x1.c5bf891b4ef6bp-1;
    double num[MAXN+1], root[MAXN+1];
    for (int j=1;j<n;++j)
        num[j]=scale*gap(hi,lo,j+1,j-1);
    for (int i=1;i<=n;++i) {
        for (int j=0;j<i;++j) root[j]=sqrt(gap(hi,lo,i,j));
        root[i]=0;
        T[i-1]=gap(hi,lo,i,i-1);
        d[i-1]=scale/root[i-1];
        for (int j=1;j<i;++j) {
            const double a=root[j-1], b=root[j], c=root[j+1];
            *q++=num[j]/(((a+b)*(b+c))*(c+a));
        }
    }
    return 0;
}

/* One positive K^T K multiplication in the unitarily scaled coordinates. */
static void apply(int n, const double *q, const double *d, const double *T,
                  double p, const double *x, double *restrict z) {
    double y[MAXN];
    for (int i=0;i<n;++i) {
        const double *row=q+i*(i-1)/2;
        double dot=0;
        for (int j=0;j<i;++j) dot=fma(row[j],y[j],dot);
        y[i]=x[i]/sqrt(T[i])+dot/(d[i]+p);
        z[i]=T[i]*y[i];
    }
    for (int i=n-1;i>=0;--i) {
        const double *row=q+i*(i-1)/2;
        const double a=z[i]/(d[i]+p);
        for (int j=0;j<i;++j) z[j]=fma(row[j],a,z[j]);
        z[i]/=sqrt(T[i]);
    }
}

double norm78(int n, const double *q, const double *d, const double *T, double p) {
    if (!arithmetic() || n<1 || n>MAXN || !(p>=1 && p<=0x1p28)) return -1;
    double x[MAXN], z[MAXN];
    for (int i=0;i<n;++i) z[i]=1;
    apply(n,q,d,T,p,z,x);
    apply(n,q,d,T,p,x,z);
    double m=1;
    for (int i=0;i<n;++i) {
        if (!(x[i]>0 && isfinite(x[i]) && z[i]>0 && isfinite(z[i]))) return INFINITY;
        const double r=z[i]/x[i];
        if (r>m) m=r;
    }
    return (1+0x1p-28)*sqrt(m);
}

/* One vector per block of shifts. Sum short FMA chains by a binary tree. */
static inline void batch(int n, int k, const double *q, const double *d,
                         const double *p, const double *c, double *restrict out,
                         double (*restrict y)[WIDTH]) {
    double v[WIDTH], s[MAXN/CHUNK][WIDTH];
    for (int a=0;a<WIDTH;++a) v[a]=(a<k ? p[a] : 1);
    for (int i=0;i<n;++i) {
        const double *row=q+i*(i-1)/2;
        int blocks=0;
        for (int j=0;j<i;j+=CHUNK) {
            const int last=(j+CHUNK<i ? j+CHUNK : i);
            double h[WIDTH]={0};
            for (int r=j;r<last;++r) {
                for (int a=0;a<WIDTH;++a)
                    h[a]=fma(row[r],y[r][a],h[a]);
            }
            for (int a=0;a<WIDTH;++a) s[blocks][a]=h[a];
            ++blocks;
        }
        while (blocks>1) {
            const int next=(blocks+1)/2;
            for (int b=0;b<blocks/2;++b)
                for (int a=0;a<WIDTH;++a)
                    s[b][a]+=s[b+next][a];
            blocks=next;
        }
        for (int a=0;a<WIDTH;++a) {
            const double h=(i ? s[0][a] : 0);
            y[i][a]=(c[i]+h)/(d[i]+v[a]);
        }
    }
    for (int i=0;i<n;++i)
        for (int a=0;a<k;++a)
            out[(size_t)a*n+i]=y[i][a];
}

int eval78(int n, int k, const double *q, const double *d,
           const double *p, const double *c, double *out, double *scratch) {
    if (!arithmetic()) return -1;
    if (n<1 || n>MAXN || k<1 || k>80) return -2;
    for (int a=0;a<k;++a)
        if (!(p[a]>=1 && p[a]<=0x1p28)) return -3;
    for (int i=0;i<n;++i) {
        const double b=fabs(c[i]);
        if (!(b==0 || (b>=0x1p-780 && b<=1))) return -4;
    }
    for (int a=0;a<k;a+=WIDTH)
        batch(n,k-a<WIDTH?k-a:WIDTH,q,d,p+a,c,out+(size_t)a*n,(double (*)[WIDTH])scratch);
    return 0;
}
