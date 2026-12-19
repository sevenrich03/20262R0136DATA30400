"""Cross-fitted comparison of added evidence; no test queries in validation competition."""
from v3_balance import *
from scipy.stats import binomtest
D4=Path('v4');D4.mkdir(exist_ok=True)
params3=json.loads((U/'balance.json').read_text())['params']
def params(k):
    return ('split',slice(0,4200)) if k=='dev' else (('split',slice(4200,6000)) if k=='hold' else (k,slice(None)))
def init4(k):
    q=signals(k)
    i,t=apply(q,params3)
    c=q[0]
    if k=='full':assert np.array_equal(sort(c,t)[:,:10],np.load(U/'top10.npy'))
    else:assert assess(c,t,y[dev if k=='dev' else val])[2]=={'dev':3081,'hold':1313,'blind':1271}[k]
    return c,i,t,q[3],q[4]
def read4(k,f):
    part,sl=params(k)
    return np.load(D4/(part+'_'+f+'.npy'),mmap_mode='r')[sl]
def pair4(k,c,seen):
    rx=read4(k,'rr')
    assert rx.shape==c.shape and np.all(rx[~seen]==0.)
    # Quantile adjustment uses a robust central region of likely non-matches within each split.
    # Bounds limit the influence of a small number of confident mismatches.
    a,b=np.quantile(rx[seen],[.25,.75])
    z=((rx-(a+b)/2)/max(.4,b-a)).clip(-2.4,6.)
    if k=='dev':
        good=c==y[dev,None]
        log('separation',np.round(np.percentile(z[good&seen],[10,25,50,75,90]),3).tolist(),
            np.round(np.percentile(z[~good&seen],[10,25,50,75,90]),3).tolist())
    baseline=np.where(seen,z,-30)
    r=np.partition(baseline,-3,axis=1)[:,[-3]]
    margin=z-np.clip(r,-.5,3)
    return np.stack([(z-.25)*seen,margin.clip(-2.5,4.)*seen,seen*(z>1.2),seen*(z<-.25),seen],axis=-1)
def detail4(k,c,seen):
    z=read4(k,'detail').astype('f')
    assert z.shape==c.shape
    return np.stack([z-z.mean(1,keepdims=True),norm(z),norm(z)*(~seen)],-1)
def scores4(c,s):
    return merge(c,s,(0.,1.,1.))
def delta4(c,old,z,t):
    v=compare(c,old,z,t)
    a,b=v['gain'],v['loss']
    v['paired_p']=round(float(binomtest(a,a+b).pvalue),6) if a+b else 1.
    return v
def branch(name,fn):
    c,s,z,seen,groups=init4('dev')
    X=fn('dev',c,seen)
    new,w=learn(c,s,X,y[dev],lam=.025,bounds=(-.50,.58),basepen=.30)
    log(name,'weights',np.round(w,4).tolist())
    score=scores4(c,new)
    stats=delta4(c,z,score,y[dev])
    log(name,'dev',stats)
    cfg=dict(weights=w.tolist(),dev=stats)
    writearr(D4/(name+'_oof.npy'),new)
    (D4/(name+'_dev.json')).write_text(json.dumps(cfg,indent=2))
    for k in ['hold','blind']:
        c,s,z,seen,bands=init4(k)
        X=fn(k,c,seen)
        fin=predict(w,s,X)
        r=delta4(c,z,scores4(c,fin),y[val])
        log(name,k,r)
        cfg[k]=r
    (D4/(name+'_stats.json')).write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
    for k in sys.argv[1:]:
        branch(k,{'rr':pair4,'detail':detail4}[k])
