/* Inclusive Brent-Kung in the semigroup of affine maps.
   Each stage has disjoint read-write pairs. Timings use one CPU thread. */
#include <stdint.h>
#include <stddef.h>
#include <float.h>
#include <math.h>
#include <fenv.h>
#include <string.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "binary64 required"
#endif

typedef struct {double h,l;} pair;
typedef struct {pair a,b;} affine;

static inline pair two(double a, double b){
    double h=a+b, t=h-a;
    return (pair){h,(a-(h-t))+(b-t)};
}
static inline pair mul(pair a,pair b){
    double h=a.h*b.h;
    double r=fma(a.h,b.h,-h);
    return two(h,r+(a.l*b.h+a.h*b.l));
}
static inline pair add(pair a,pair b){
    pair t=two(a.h,b.h);
    return two(t.h,t.l+(a.l+b.l));
}
static inline pair reciprocal(double x){
    pair d=two(1.0,x);
    double h=1.0/d.h;
    double r=fma(-d.l,h,fma(-d.h,h,1.0));
    return two(h,h*r);
}
static inline void compose(affine *v,int j,int d,int wide){
    affine a=v[j-d],b=v[j];
    if(wide){
        v[j].a=mul(a.a,b.a);
        v[j].b=add(mul(b.a,a.b),b.b);
    }else{
        v[j].a.h=a.a.h*b.a.h;
        v[j].b.h=fma(b.a.h,a.b.h,b.b.h);
    }
}
static inline void tree(int n,int wide,double p,const double *t,const double *x,
                        const double *l,double *y,affine *v){
    for (int j=0;j<n;j++){
        if(wide){
            v[j].a=reciprocal(t[j]*p);
            v[j].b=mul(v[j].a,(pair){t[j]*x[j],t[j]*l[j]});
        }else{
            v[j].a=(pair){1./(1.+t[j]*p),0.};
            v[j].b=(pair){v[j].a.h*(t[j]*x[j]),0.};
        }
    }
    int d=1;
    for(;d<n;d*=2)
        for(int j=2*d-1;j<n;j+=2*d)
            compose(v,j,d,wide);
    for(d/=4;d;d/=2)
        for(int j=3*d-1;j<n;j+=2*d)
            compose(v,j,d,wide);
    for(int j=0;j<n;j++)y[j]=v[j].b.h;
}

int scan76(int k,int n,int wide,const double *p,const double *t,
           const double *x,const double *l,double *y,affine *v){
    volatile double tiny=DBL_MIN, half=0.5*tiny;
    if(fegetround()!=FE_TONEAREST || half+half!=tiny)return -1;
    if(n<1 || n>8192 || k<1 || k>80)return -2;
    for(int i=0;i<k;i++)if(!(p[i]>=1. && p[i]<=0x1p28))return -3;
    for(int j=0;j<n;j++){
        uint64_t bits;
        memcpy(&bits,t+j,sizeof(bits));
        if((bits&UINT64_C(0xfffffffffffff))||!(t[j]>=0x1p-40 && t[j]<=0x1p10))return -2;
        double a=fabs(x[j]);
        if(!(a<=1. && (a==0. || a>=0x1p-321) && fabs(l[j])<=0x1p-52*a))return -4;
    }
    for(int i=0;i<k;i++)tree(n,wide,p[i],t,x,l,y+(size_t)n*(size_t)i,v);
    return 0;
}
