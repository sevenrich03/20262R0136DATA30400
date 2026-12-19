"""Study the difference between reference prevalence and model confidence by training-category size."""
from v3_energy import *
from collections import Counter
def get_bands(c,x,k,ns=8):
    # Estimate popularity band from category labels of the nearest available training reviews.
    key='split' if k in ('hold','dev') else k
    active=layout(key)[-1]
    counts=Counter(str(tr[i]['category_path']) for i in np.flatnonzero(active))
    b=np.zeros(50000,'i')-1
    b[y[active]]=[0 if counts[str(tr[i]['category_path'])]<=(24 if key!='split' else 22) else 1 if counts[str(tr[i]['category_path'])]<80 else 2 for i in np.flatnonzero(active)]
    assert (b[c]>=0).astype('f').tolist()==(x[:,:,23]>0).astype('f').tolist()
    ref=b[c]
    stats=.39*x[:,:,18]+.18*x[:,:,3]+.15*x[:,:,25]+.15*x[:,:,20]
    stats=np.where(ref<0,-1000.,stats)
    top=np.argsort(-stats,axis=1)[:,:ns]
    idx=np.take_along_axis(ref,top,axis=1)
    w=np.exp(-.28*np.arange(ns))
    a=np.column_stack([np.sum((idx==i)*w[None,:],axis=1) for i in range(3)])
    return ref,a.argmax(1),a/(.001+a.sum(1,keepdims=True))
def diag(k):
    c,x,s,base=view(k)
    ref,group,belief=get_bands(c,x,k)
    r=ref>=0
    p=softmax(base,axis=1)
    i=np.arange(len(c))
    tops=r[i,base.argmax(1)]
    confident=p.max(1)>.8
    mass=(p*r).sum(1)
    contenders=(np.take_along_axis(r,np.argsort(-base,axis=1)[:,:10],1)).mean(1)
    z=.56*x[:,:,25]+.27*x[:,:,3]+.24*x[:,:,18]
    mc=softmax(z,axis=1)
    sure=mc.max(1)>.70
    choices=r[i,mc.argmax(1)]
    for a in range(3):
        sel=group==a
        cog=sel&confident
        sup=sel&sure
        def rate(y,mask):return round(float(y[mask].mean()),3)
        log(k,a,int(sel.sum()),'s@1',rate(tops,sel),'p',rate(mass,sel),'s@10',rate(contenders,sel),'strong',int(cog.sum()),rate(tops,cog),'meta',int(sup.sum()),rate(choices,sup),'cand',rate(r,sel))
    if k in ('dev','hold'):
        truth=y[dev if k=='dev' else val]
        pos=(truth[:,None]==c)
        actual=(pos & r).any(1)
        for a in range(3):
            sel=(group==a)&pos.any(1)
            log('truth',k,a,rate(actual,sel))
if __name__=='__main__':
    for k in ('dev','blind','full'):diag(k)
