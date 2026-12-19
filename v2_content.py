"""Fit an auxiliary score without features that depend on availability of a reference review."""
from layout import *
import lightgbm as lgb
V=Path('v2')
full=sys.argv[1]=='full'
cat,tr,te,y=load()
def collect(part):
    c=np.load(Path(part)/'candidates.npy')
    # 0 is the combined retrieval vote, 5,6 and 23:35 are reference-review channels.
    # Old lexical features end at 76. Product dimensions and specification overlap start at 94.
    def cols(path,ids):
        a=np.load(path,mmap_mode='r')
        return np.take(a,ids,axis=2)
    old=np.r_[1:5,7:23,35:76,94:105]
    ctx=np.r_[0:6,8:21]
    x=np.concatenate([cols(Path(part)/'features.npy',old),cols(V/(part+'_context.npy'),ctx),
         cols(V/(part+'_words.npy'),np.arange(28))],axis=2)
    return c,x
def projection(part,c):
    order=np.load(Path(part)/'short.npy')[:,:64]
    ix=np.empty_like(order)
    for i in range(len(c)):
        m=c[i].argsort()
        ix[i]=m[c[i,m].searchsorted(order[i])]
    assert np.array_equal(order,c[np.arange(len(c))[:,None],ix])
    return ix
def fit(rows):
    rows=rows[truth[rows].any(1)]
    ids=np.tile(np.arange(104),(len(rows),1))
    ids[:,-1]=np.maximum(ids[:,-1],truth[rows].argmax(1))
    data=X[rows[:,None],ids].reshape(-1,X.shape[-1]);t=truth[rows[:,None],ids].ravel()
    config=dict(objective='binary',seed=42,num_threads=5,deterministic=True,force_col_wise=True,
                verbosity=-1,max_depth=7,num_leaves=22,feature_fraction=.75,learning_rate=.06,
                max_bin=100,lambda_l2=1.8,min_data_in_leaf=35)
    return lgb.train(config,lgb.Dataset(data,label=t),num_boost_round=185)
def score(m,x,ix):
    res=[]
    for s in chunk(range(len(x)),420):
        d=x[s][np.arange(s.stop-s.start)[:,None],ix[s]]
        out=m.predict(d.reshape(-1,d.shape[2]),raw_score=True,num_threads=5)
        res.append(out.reshape(d.shape[:2]))
    return np.vstack(res).astype('f')
parts=['split','folda','foldb'] if full else ['split']
rows=np.concatenate([layout(p)[0][:6000] if p=='split' else layout(p)[0] for p in parts])
C,X=[np.concatenate(g,0) for g in zip(*[collect(p) for p in parts])]
truth=(C==y[rows,None]).astype('i')
log('content',len(C),X.shape)
if full:
    assert np.array_equal(np.sort(rows),np.arange(20000))
    m=fit(np.arange(20000))
    m.save_model(str(V/'metadata_model.txt'))
    del X
    c,x=collect('full')
    writearr(V/'full_content.npy',score(m,x,projection('full',c)))
else:
    dev=np.arange(4200)
    z=projection('split',C)
    a=np.empty(z.shape,'f')
    for k,idx in enumerate(np.array_split(np.random.default_rng(42).permutation(dev),3)):
        a[idx]=score(fit(np.setdiff1d(dev,idx)),X[idx],z[idx])
        log('metadata predictions fold',k)
    m=fit(dev)
    a[4200:]=score(m,X[4200:],z[4200:])
    writearr(V/'split_content.npy',a)
    c,x=collect('blind')
    writearr(V/'blind_content.npy',score(m,x,projection('blind',c)))
log('content complete')
