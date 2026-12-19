#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void overlap(int n, int k, const int *at, const int *ai, const float *av, const int *bt, const int *bi, const float *bv, const int *ids, float *out) {
    #pragma omp parallel for num_threads(6) schedule(dynamic,16)
    for (int i=0;i<n;i++) {
        const int x=at[i],end=at[i+1];
        for (int j=0;j<k;j++) {
            const int p=ids[i*k+j];
            if (p<0) continue;
            int a=x,b=bt[p],stop=bt[p+1];
            float sum=0,m1=0,m2=0,nz=0,qmass=0,dmass=0;
            while (a<end && b<stop) {
                if (ai[a]<bi[b]) {a++;continue;}
                if (ai[a]>bi[b]) {b++;continue;}
                const float z=av[a]*bv[b];
                if(z>m1){m2=m1;m1=z;}else if (z>m2)m2=z;
                sum+=z;nz++;qmass+=av[a]*av[a];dmass+=bv[b]*bv[b];
                a++;b++;
            }
            float *v=out+6*(i*k+j);
            v[0]=sum;v[1]=m1;v[2]=m2;v[3]=nz;v[4]=qmass;v[5]=dmass;
        }
    }
}
