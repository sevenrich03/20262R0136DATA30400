#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
// Only query terms need counters. Local inverse frequency measures how rare a match is in the shortlist.
extern "C" void salient(int n, int k, int words, int nr, const int *qa, const int *qi, const float *qv, const int *da, const int *di, const float *dv, const int *ids, const float *idf, float *out){
#pragma omp parallel num_threads(6)
{
    std::vector<int> count(words,0);
    std::vector<int> relevant(words,-1);
    std::vector<int> mask(words,0);
#pragma omp for schedule(dynamic,24)
    for(int i=0;i<n;i++){
        float denom[5]={};
        for(int r=0;r<nr;r++){
            int u=i*nr+r;
            for(int t=qa[u];t<qa[u+1];t++){
                int w=qi[t]; if(relevant[w]!=i){relevant[w]=i;count[w]=mask[w]=0;}
                mask[w] |= (1<<r);
                denom[r]+=idf[w]*idf[w];
            }
        }
        for(int j=0;j<k;j++){
            int a=ids[i*k+j]; if(a<0)continue;
            for(int t=da[a];t<da[a+1];t++) if(relevant[di[t]]==i)count[di[t]]++;
        }
        for(int j=0;j<k;j++){
            int a=ids[i*k+j]; if(a<0)continue;
            float loc=0,corroboration=0,rarity=0,shared=0,wt=0,coverage=0,rar2=0;
            float rev[5]={};int nmatch=0;
            for(int t=da[a];t<da[a+1];t++){
                int w=di[t]; if(relevant[w]!=i)continue;
                float rel=std::log((k+1.0f)/(float(count[w])+.7f));
                float val=idf[w]*rel;
                nmatch++;
                float freq=float(__builtin_popcount((unsigned)mask[w]))/nr;
                for(int r=0;r<nr;r++)if(mask[w]&(1<<r))rev[r]+=idf[w]*idf[w];
                loc+=val;shared+=val*freq;wt+=rel;
                if(val>rarity){rar2=rarity;rarity=val;}else rar2=std::max(rar2,val);
                if(freq>1.01f/nr)corroboration+=val;
                coverage+=idf[w]*idf[w];
            }
            float length=1.f+da[a+1]-da[a];
            float mean=0,minimum=1,maximum=0,agree=0;
            for(int r=0;r<nr;r++){
                float v=rev[r]/(1+denom[r]);
                mean+=v;minimum=std::min(minimum,v);maximum=std::max(maximum,v);
                agree+=(v>0.f);
            }
            float *ptr=out+(i*k+j)*14;
            ptr[0]=loc;ptr[1]=shared;ptr[2]=rarity;ptr[3]=rar2;ptr[4]=corroboration;
            ptr[5]=coverage;ptr[6]=wt;ptr[7]=loc/std::sqrt(length);ptr[8]=coverage/length;
            ptr[9]=mean/nr;ptr[10]=minimum;ptr[11]=maximum;ptr[12]=agree/nr;ptr[13]=nmatch/length;
        }
    }
}
}
