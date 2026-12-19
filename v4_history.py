"""A multi-output kernel predictor of review timing and purchase characteristics from the catalog only."""
from layout import *
import torch, scipy.sparse as sp
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
seed_cuda();cat,tr,te,y=load()
ft,dev,vt=split()
root=Path('v4');root.mkdir(exist_ok=True)
def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def style(d):
    s=clean(d['title'])
    t=clean(d['features'] or '')
    b=clean(d['description'] or '')
    return [np.log1p(len(v)) for v in (s,t,b,d['store'] or '')]+[len(re.findall(p,s+' '+t))/(1+len(s)+len(t)) for p in (r'[A-Z]',r'[0-9]',r'\s',r'[^0-9A-Za-z\s]',r'[^\x00-\x7F]')]+[float('™' in s),float('®' in s)]
def kernel_data():
    title=TfidfVectorizer(strip_accents='unicode',sublinear_tf=True,ngram_range=(1,2),dtype='f',min_df=2,max_df=.025)
    X=title.fit_transform(clean(d['title'])+' '+clean(d['store']) for d in cat)
    store=TfidfVectorizer(analyzer=lambda s:[s] if s else [],dtype=np.float32)
    S=store.fit_transform(clean(d['store']).lower().replace(' ','') for d in cat)
    names=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=4,max_df=.045,sublinear_tf=True,dtype=np.float32)
    Y=names.fit_transform(clean(d['store'])+' '+clean(d['title'])[:80] for d in cat)
    # Remove broad terms prior to sparse products.
    mask=np.bincount(Y.indices,minlength=Y.shape[1])<480
    Y=normalize(Y[:,mask])
    z=np.array([style(d) for d in cat],dtype='f')
    z=np.clip((z-z.mean(0))/z.std(0).clip(.001),-4,4)
    log('metadata kernels',X.shape,Y.shape,S.shape)
    return sp.hstack([.60*X,.65*S,.32*Y],format='csr',dtype='f'),T(z)
def profiles():
    rows=tr+te
    def one(r):
        age=max(0,19611-r['timestamp']/86400000)
        return [np.log1p(age/120),age/1500.,float(r['rating']),float(r['verified_purchase'] or False),np.log1p(r['helpful_vote'] or 0),np.log1p(len(r['text']))]+[float(age<i) for i in (130,365,600,1100,1650,2400,3100)]
    return np.array([[one(r) for r in q['reviews']] for q in rows],dtype='f')
def pred(part,X,z,R):
    pool=np.arange(20000) if part=='full' else ft
    support=y[pool]
    doc=F.normalize(T(np.load(Path(part)/'doc.npy')),dim=1)
    all_d=doc-doc.mean(0);all_d=F.normalize(all_d,dim=1)
    keys=all_d[support]
    right=X[support].T.tocsr()
    def kernel(ix):
        similarity=all_d[ix]@keys.T
        tmp=T((X[ix]@right).toarray())
        tmp+=.65*similarity+.18*similarity.square()+.11*torch.exp(-.086*torch.cdist(z[ix],z[support]).square())
        return tmp
    labels=np.concatenate((R[pool].mean(1),R[pool,:,:6].std(1)),1)
    mean=labels.mean(0);st=labels.std(0).clip(.01)
    target=T((labels-mean)/st)
    n=len(pool)
    gram=torch.empty((n,n),dtype=torch.float32,device='cuda')
    for sl in chunk(pool,1200):gram[sl]=kernel(support[sl])
    gram.diagonal().add_(1.15)
    chol=torch.linalg.cholesky(gram)
    del gram
    coef=torch.cholesky_solve(target,chol)
    # Leave-one-out fitted values for known products.
    diag=torch.cholesky_inverse(chol).diagonal().clone()
    del chol
    fit=target-coef/diag[:,None]
    zz=np.empty((50000,target.size(1)),dtype='f')
    for sl in chunk(cat,1400):zz[sl]=(kernel(np.arange(sl.start,sl.stop))@coef).cpu().numpy()
    zz[support]=fit.cpu().numpy()
    log('predictability',part,np.round((fit*target).mean(0)[:6].cpu().numpy(),3).tolist())
    return zz,mean,st
def features(key,model,R):
    h,mean,st=model
    i,j,a,b,active=layout(key)
    c=np.load(Path(key)/'short.npy')[:,:64]
    i=i[:len(c)];a=a[:len(c),a[0]>=0]
    x=R[i[:,None],a]
    target=np.concatenate([x.mean(1),x[:,:,:6].std(1)],axis=1)
    q=((target-mean)/st).clip(-3.0,3.0)
    v=h[c].clip(-2.,2.)
    def affinity(a,b):
        return (a[:,None,:]*b-.6*b*b).astype('f')
    g=affinity(q,v)
    z=[g[:,:,j] for j in (0,1,2,3,4,5,13,15,17,18)]
    z+=[g[:,:,6:13].mean(2),-np.abs(q[:,None,0]-v[:,:,0]),-np.abs(q[:,None,1]-v[:,:,1]),v[:,:,0],v[:,:,3],v[:,:,4],v[:,:,5]]
    r=np.stack(z,-1).astype('f')
    assert np.isfinite(r).all() and r.shape[:2]==c.shape
    writearr(root/(key+'_history.npy'),r)
    if key!='full':log('history available',key,r.shape)
    else:log('history complete',key,r.shape)
if __name__=='__main__':
    with threadpool_limits(limits=4):
        X,z=kernel_data();R=profiles()
        for p in sys.argv[1:]:
            model=pred(p,X,z,R)
            for k in (['full'] if p=='full' else ['split','blind']):features(k,model,R)
