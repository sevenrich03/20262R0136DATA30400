"""Calibrate the co-occurrence of labeled and unlabeled products within each neighborhood."""
from v3_adjust import *
from v3_prior import get_bands
from scipy.special import logit
def factors(k,c,x,ss):
    known=x[:,:,23]>0
    ref,group,belief=get_bands(c,x,k)
    # Empirical Bayes shrinkage prevents extreme odds with sparse neighborhoods.
    center=(known.sum(1)+4.)/(c.shape[1]+10.)
    overall=known.mean()
    bands=(belief.T@center+overall*36)/(belief.sum(0)+36)
    mix=.75*(belief@bands)+.25*center
    odds=logit(np.clip(mix,.10,.88))
    # Also allow a calibration term shared across all bands.
    centered=np.clip(odds-np.mean(odds),-1.3,1.3)
    return known,group,centered[:,None]
def signals(k):
    c,x,s,ref=view(k)
    seen,band,odds=factors(k,c,x,s)
    if k=='dev':
        t=y[dev]
        new,_=learn(c,s,matrix(k),t,lam=.012,bounds=(-.34,.60))
        b=np.load(U/'energy_oof.npy')
    else:
        _,_,_,h=fields(k)
        cfg=json.loads((U/'sets.json').read_text())
        new=predict(np.array(cfg['weights']),s,matrix(k))
        b=predict(np.array(cfg['reverse']),s,h)
    return c,s,ref,seen,band,odds,new,b
def apply(data,params):
    c,s,ref,seen,band,odds,new,b=data
    coeff,bias,sets,hub,a,p=params
    raw=s+sets*(new-s)+hub*(b-s)+seen*(bias-coeff*odds)
    return raw,merge(c,raw,(a,p,1.))
def parts(c,z,band,t):
    r=(sort(c,z)[:,:10]==t[:,None]).any(1)
    return [int(r[band==j].sum()) for j in range(3)]
def main():
    d=signals('dev');c,s,ref,r,band,odds,new,b=d
    t=y[dev]
    weights=np.array([.63,.20,.17])
    weights/=np.bincount(band)/len(band)
    weights=np.sqrt(weights)
    log('dev baseline',assess(c,ref,t),parts(c,ref,band,t))
    variants=[]
    for i,j in [(0.,0.),(1.,.5),(.85,.7)]:
        for a,p in [(.42,.55),(.2,.88),(.0,1.)]:
            line=[]
            for coeff in (0.,.5,1.,1.4):
                for bias in (0.,-.25):
                    param=[coeff,bias,i,j,a,p]
                    raw,z=apply(d,param)
                    m=assess(c,z,t)
                    sub=parts(c,z,band,t)
                    value=(.4*m[2]+.6*(weights@sub)+.14*(m[1]+m[3])-85*m[4]-.7*coeff)
                    variants.append([value,param,m,sub])
                    line.append(m[2])
            log('dev params',i,j,a,p,line)
    variants=sorted(variants,reverse=True)
    log('dev best',variants[:2])
    cfg={'params':variants[0][1],'dev':variants[0][2],'base':assess(c,ref,t),'grid':variants}
    (U/'balance.json').write_text(json.dumps(cfg,indent=2))
    result={}
    for k in ('hold','blind'):
        d=signals(k)
        c,s,ref,r,band,odds,new,b=d
        raw,z=apply(d,cfg['params'])
        m=compare(c,ref,z,y[val])
        log(k,m,parts(c,ref,band,y[val]),parts(c,z,band,y[val]))
        result[k]=m
    (U/'check_balance.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
