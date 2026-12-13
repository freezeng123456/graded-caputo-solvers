/* Compensated independent Cauchy fit residual, column-major arrays.
   Low part of the small coefficients supplied separately. */
#include <math.h>
#include <stddef.h>
static inline double low(double a,double b,double c){
    double t=c-a;return (a-(c-t))+(b-t);
}
void compensated74(int n,int k,const double *W,const double *Y,
    const double *R,const double *L,double *X) {
    for(int j=0;j<k;j++){
        for(int i=0;i<n;i+=64){
            int m=n-i<64?n-i:64;
            double v[64]={0},e[64]={0};
            for(int b=0;b<m;b++) v[b]=-Y[(size_t)n*j+i+b];
            for(int a=0;a<k;a++){
                const double *w=W+(size_t)n*a+i;
                double r=R[j*k+a],p=L[j*k+a];
                for(int b=0;b<m;b++){
                    double t=w[b]*r;
                    double h=v[b]+t;
                    e[b]+=low(v[b],t,h)+fma(w[b],r,-t)+w[b]*p;
                    v[b]=h;
                }
            }
            for(int b=0;b<m;b++) X[(size_t)n*j+i+b]=v[b]+e[b];
        }
    }
}
