"""Select CE candidates using OOF rankings. A catalog product is never excluded by its label history."""
from layout import *
import lightgbm as lgb
part=sys.argv[1]
full=part!='split'
P=Path(part)
cat,tr,te,y=load()
I=layout()[0][:6000];truth=y[I]
X=np.load('split/features.npy',mmap_mode='r')
C=np.load('split/candidates.npy')
target=(C==truth[:,None]).astype('i')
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
if not full:
    result=np.zeros((*C.shape,2),'f')
    dev=np.arange(4200)
    for fold,idx in enumerate(np.array_split(np.random.default_rng(SEED).permutation(dev),3)):
        result[idx]=estimate(models(np.setdiff1d(dev,idx)),X[idx])
        log('rank fold',fold,len(idx))
    result[4200:]=estimate(models(dev),X[4200:])
    x=X
else:
    C=np.load(P/'candidates.npy')
    x=np.load(P/'features.npy',mmap_mode='r')
    classifiers=list(models(np.arange(4200 if part=='blind' else len(X))))
    for j,m in enumerate(classifiers):m.save_model(str(P/f'ranker_{j}.txt'))
    result=estimate(classifiers,x)
z=normalize(result)
score=.58*z[:,:,0]+.32*z[:,:,1]+.10*normalize(x[:,:,7])
order=np.argsort(-score,axis=1,kind='stable')
short=np.take_along_axis(C,order,axis=1)
if not full:
    for typ,sc in [('base',x[:,:,7]),('binary',result[:,:,0]),('lambda',result[:,:,1]),('fusion',score)]:
        r=C[:4200][np.arange(4200)[:,None],np.argsort(-sc[:4200],axis=1,kind='stable')]
        log('dev',typ,recall(r,truth[:4200],ks=[1,10,40,64,80,160]))
writearr(P/'short.npy',short)
writearr(P/'rank_scores.npy',np.take_along_axis(result,order[:,:,None],axis=1))
writearr(P/'d_scores.npy',np.take_along_axis(x[:,:,7],order,axis=1))
log('RANK_READY',short.shape)
