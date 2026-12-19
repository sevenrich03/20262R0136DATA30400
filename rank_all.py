"""Select CE candidates using OOF rankings. A catalog product is never excluded by its label history."""
from layout import *
import lightgbm as lgb

cat,tr,te,y=load()
parts=['split','folda','foldb']
rows=np.concatenate([layout(p)[0][:6000] if p=='split' else layout(p)[0] for p in parts])
assert len(rows)==20000 and len(np.unique(rows))==20000 and np.array_equal(np.sort(rows),np.arange(20000))
X=np.concatenate([np.load(Path(p)/'features.npy',mmap_mode='r') for p in parts],axis=0)
C=np.concatenate([np.load(Path(p)/'candidates.npy') for p in parts])
assert X.shape[:2]==C.shape==(20000,160)
target=(C==y[rows,None]).astype('i')
log('out of fold list shapes',X.shape,'positive containing lists',target.any(1).sum())
def models(rows):
    train=rows[target[rows].any(1)]
    data=X[train].reshape(-1,X.shape[2]); labels=target[train].ravel()
    for m in ('binary','lambdarank'):
        cfg=dict(objective=m,learning_rate=.055,num_leaves=23,max_depth=7,min_data_in_leaf=45,
             seed=42,deterministic=True,force_col_wise=True,feature_fraction=.78,verbosity=-1,num_threads=6,
             lambda_l2=1.2,max_bin=127,metric='None')
        extra={}
        if m=='lambdarank':
            cfg.update(lambdarank_truncation_level=13,label_gain=[0,1])
            extra=dict(group=np.full(len(train),C.shape[1],int))
        ds=lgb.Dataset(data,label=labels,**extra)
        yield lgb.train(cfg,ds,num_boost_round=185 if m=='binary' else 205)
def estimate(models,x):
    pred=[]
    for model in models:
        z=[]
        for sl in chunk(range(len(x)),400):
            block=x[sl]
            z.append(model.predict(block.reshape(-1,x.shape[2]),raw_score=True,num_threads=6).reshape(block.shape[:2]))
        pred.append(np.vstack(z))
    return np.stack(pred,axis=-1).astype('f')
def normalize(z):
    return (z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),.01)

P=Path('full')
x=np.load(P/'features.npy',mmap_mode='r')
classifiers=list(models(np.arange(len(X))))
for j,m in enumerate(classifiers):m.save_model(str(P/f'all_ranker_{j}.txt'))
result=estimate(classifiers,x)
Cfull=np.load(P/'candidates.npy')
short=np.load(P/'short.npy')[:,:64]
assert len(short)==len(te)
marks=np.argsort(Cfull,axis=1)
row=np.arange(len(short))[:,None]
indices=np.empty_like(short)
for i in range(len(short)):
    indices[i]=marks[i,np.searchsorted(Cfull[i,marks[i]],short[i])]
assert np.array_equal(Cfull[row,indices],short)
new=result[row,indices]
writearr(P/'all_rank64.npy',new)
log('ALL_RANK_READY',new.shape)
