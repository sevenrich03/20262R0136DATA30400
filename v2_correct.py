"""Estimate review-score inflation from the middle of the within-cohort rival distribution."""
from v2_meta import *
from scipy.special import softmax
def ingredients(key,sl):
    a,x=extra(key,sl)
    v=np.load(V/(key+'_content.npy'))[sl]
    zz=np.stack((v,norm(v)),axis=-1)
    return a,np.concatenate((x,zz),axis=-1)
def reference_shift(x,s):
    # The content model cannot use a reference-presence flag. Compare its predicted
    # margins with fused margins for likely non-matches. No query ever crosses cohorts.
    md=.56*x[:,:,25]+.27*x[:,:,3]+.24*x[:,:,18]
    has=x[:,:,23]>0
    err=s-md
    offset=np.where(has,0,err).sum(1,keepdims=True)/np.maximum(1,(~has).sum(1,keepdims=True))
    gap=md-md.max(1,keepdims=True)
    rivals=has & (gap>=-8.) & (gap<-2.5) & ((~has).sum(1,keepdims=True)>=5)
    return float(np.median((err-offset)[rivals]))
def finalize_scores(c,x,config):
    s=x[:,:,:config['channels']]@np.array(config['weights'])
    observed=reference_shift(x,s)
    delta=float(np.clip(observed-config['center'],-1.15,1.15))
    corrected=s-delta*x[:,:,23]
    z=reweight(c,corrected,*config['post'])
    return s,corrected,z,delta
def tune():
    c,x=ingredients('split',slice(0,4200))
    truth=y[dev]
    variants=[]
    for n in [25,27]:
        s=xfit(c,x,truth,n)
        for fn in [('ds',.55,1.),('combined',.42,1.),('combined',.25,1.),('posterior',1.,1.)]:
            r=reweight(c,s,*fn)
            m=evaluate(c,r,truth)
            # Prioritize hits in the requested range, then the nearby ranks.
            value=m[2]+.1*(m[1]+m[3])-20*m[4]
            variants.append([value,n,list(fn),m])
            log('dev',n,fn,m)
    highest=max(a[0] for a in variants)
    best=[a for a in variants if a[0]>=highest-1.5]
    merit,n,fn,metrics=max(best,key=lambda a:(a[1],a[0]))
    weights=calibrate(x[:,:,:n],c,truth)
    center=reference_shift(x,x[:,:,:n]@weights)
    config={'channels':n,'weights':weights.tolist(),'center':center,'post':fn,'oof':metrics,'variants':variants}
    (V/'correction.json').write_text(json.dumps(config,indent=2))
    log('ADAPT_READY',n,fn,metrics,center)
def audit():
    config=json.loads((V/'correction.json').read_text())
    out={}
    for key,sl in [('split',slice(4200,6000)),('blind',slice(None))]:
        c,x=ingredients(key,sl)
        actual=y[val]
        assert len(actual)==len(c)==1800
        orig=post(c,x[:,:,:14]@np.array(cfg0['weights']),cfg0)
        raw,adj,z,b=finalize_scores(c,x,config)
        unshifted=reweight(c,raw,*config['post'])
        h=(sort(c,z)[:,:10]==actual[:,None]).any(1)
        h0=(sort(c,orig)[:,:10]==actual[:,None]).any(1)
        assert int(h0.sum())==json.loads(Path('extension_validation.json').read_text())[key]
        stats={'base':evaluate(c,orig,actual),'before':evaluate(c,unshifted,actual),'after':evaluate(c,z,actual),
               'shift':b,'won':int((h&~h0).sum()),'lost':int((~h&h0).sum())}
        if key=='split':stats.update(with_reference=int(h[1::2].sum()),without_reference=int(h[::2].sum()))
        log('audit',key,stats)
        out[key]=stats
    (V/'check_dev2.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='tune':tune()
    elif sys.argv[1]=='audit':audit()
