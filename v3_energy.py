"""Calibrate hub scores on development only. Controls for the fact that reverse neighbors differ in number."""
from v2_correct import *
U=Path('v3');U.mkdir(exist_ok=True)
basecfg=json.loads((V/'correction.json').read_text())
def view(key):
    p='split' if key in ('dev','hold') else key
    sl={'dev':slice(0,4200),'hold':slice(4200,6000)}.get(key,slice(None))
    c,x=ingredients(p,sl)
    _,s,ref,delta=finalize_scores(c,x,basecfg)
    if p=='full':
        old=np.load(V/'top10.npy')
        assert np.array_equal(sort(c,ref)[:,:10],old)
    return c,x,s,ref
def fields(key):
    c,x,s,ref=view(key)
    r=np.load(U/(key+'_reverse.npy'))
    # Remove the query-document score itself from local scale estimates, keeping the query-independent component.
    fs=[]
    for i in (0,8,16):
        z=r[:,:,i:i+8]
        b=z[:,:,0]
        for j in [1,5,6]:
            h=(z[:,:,j]-b)*32
            fs.append(np.clip(h-h.mean(1,keepdims=True),-5,5))
        fs.append(np.clip(norm(z[:,:,7]),-2,3))
    return c,s,ref,np.stack(fs,-1)
def fit_offset(warm,x,c,t,lam=.025,bounds=(-.45,.6),basepen=.30):
    y=(c==t[:,None])
    ok=y.any(1)
    b=warm[ok].astype('d');m=x[ok].astype('d')
    z=np.concatenate((b[...,None],m),axis=-1)
    z-=z.mean(1,keepdims=True)
    label=y[ok]
    start=np.zeros(z.shape[2]);start[0]=1.
    penalty=np.full(len(start),lam);penalty[0]=basepen
    def obj(w):
        val=z@w
        p=val-logsumexp(val,axis=1,keepdims=True)
        diff=w-start
        cost=-p[label].mean()+np.sum(penalty*diff**2)
        grad=np.einsum('ij,ijk->k',np.exp(p)-label,z)/len(z)+2*penalty*diff
        return cost,grad
    return minimize(obj,start,method='L-BFGS-B',jac=True,bounds=[(.72,1.35)]+[bounds]*x.shape[2]).x
def predict(w,s,x):return s*w[0]+x@w[1:]
def learn(c,s,X,t,**opts):
    arr=np.zeros_like(s,dtype='d')
    for r in np.array_split(np.random.default_rng(222).permutation(len(t)),3):
        j=np.setdiff1d(np.arange(len(t)),r)
        arr[r]=predict(fit_offset(s[j],X[j],c[j],t[j],**opts),s[r],X[r])
    return arr,fit_offset(s,X,c,t,**opts)
def assess(c,s,t):
    z=evaluate(c,s,t)
    top=sort(c,s)[:,:10]
    seen=(top==t[:,None]).any(1)
    return z+[int(seen[1::2].sum()),int(seen[::2].sum())]
def train():
    c,s,ref,f=fields('dev')
    y0=y[dev]
    new,w=learn(c,s,f,y0)
    j=assess(c,ref,y0)
    i=assess(c,reweight(c,new,*basecfg['post']),y0)
    log('reverse OOF',j,i)
    log('weights',np.round(w,4).tolist())
    config={'weights':w.tolist(),'baseline':j,'reverse':i}
    (U/'energy.json').write_text(json.dumps(config,indent=2))
    np.save(U/'energy_oof.npy',new)
    log('frozen reverse')
    for k in ['hold','blind']:
        c,s,ref,f=fields(k)
        a=predict(w,s,f)
        score=reweight(c,a,*basecfg['post'])
        log(k,assess(c,ref,y[val]),assess(c,score,y[val]))
if __name__=='__main__':train()
