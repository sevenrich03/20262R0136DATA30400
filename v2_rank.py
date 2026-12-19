"""Additional OOF rank scores. Fixed validation uses only the first 4200 development lists."""
from layout import *
import lightgbm as lgb
import gc
cat,tr,te,y=load()
V=Path('v2')
full=sys.argv[1]=='full'
def sample(part):
    p=Path(part)
    c=np.load(p/'candidates.npy')
    ii=layout(part)[0][:len(c)]
    def m(name):return np.load(name,mmap_mode='r')
    f=np.concatenate([m(p/'features.npy'),m(V/(part+'_context.npy')),m(V/(part+'_words.npy'))],-1)
    assert f.shape==(*c.shape,197)
    return ii,c,f
def align(part,c):
    short=np.load(Path(part)/'short.npy')[:,:64]
    ix=np.zeros_like(short)
    for i in range(len(short)):
        order=np.argsort(c[i])
        ix[i]=order[np.searchsorted(c[i,order],short[i])]
    assert np.array_equal(short,c[np.arange(len(c))[:,None],ix])
    return ix
def take(x,idx):
    return x[np.arange(len(x))[:,None],idx]
if full:
    z=[sample(p) for p in ('split','folda','foldb')]
    ii,c,f=[np.concatenate(xs,0) for xs in zip(*z)]
    assert np.array_equal(np.sort(ii),np.arange(20000))
    del z
else:
    ii,c,f=sample('split')
    short=align('split',c)
assert len(np.unique(ii))==len(ii)
truth=(c==y[ii,None]).astype('i')
def train(rows):
    rows=rows[truth[rows].any(1)]
    # Every query contributes a positive and the 95 highest-ranked non-gold negatives.
    # Downsample the tail of the first pass only for fitting, never when predicting.
    m=96
    keep=np.tile(np.arange(m),(len(rows),1))
    keep[:,-1]=np.maximum(keep[:,-1],truth[rows].argmax(1))
    data=f[rows[:,None],keep].reshape(-1,f.shape[2])
    target=truth[rows[:,None],keep].ravel()
    assert target.sum()==len(rows)
    log('rank training',len(rows),data.shape)
    out=[]
    for j,(loss,nround) in enumerate([('binary',190),('lambdarank',220)]):
        config=dict(objective=loss,metric='None',seed=42,deterministic=True,num_threads=6,
                    max_bin=127,force_col_wise=True,verbosity=-1,feature_fraction=.68,learning_rate=.052,
                    lambda_l2=2.,min_data_in_leaf=45,num_leaves=27,max_depth=8)
        grp=None
        if j:
            grp=np.full(len(rows),m,'i')
            config.update(lambdarank_truncation_level=13,label_gain=[0,1])
        out.append(lgb.train(config,lgb.Dataset(data,label=target,group=grp),num_boost_round=nround))
        log('fit',loss)
    return out
def predict(part,models,a):
    both=[]
    for k,model in enumerate(models):
        z=[model.predict(a[sl].reshape(-1,a.shape[2]),raw_score=True,num_threads=6).reshape(a[sl].shape[:2]) for sl in chunk(range(len(a)),360)]
        both.append(np.vstack(z).astype('f'))
    return np.stack(both,axis=-1)
if full:
    classifiers=train(np.arange(len(ii)))
    for k,m in enumerate(classifiers):m.save_model(str(V/f'model{k}.txt'))
    del f;gc.collect()
    _,p,x=sample('full')
    mark=align('full',p)
    r=predict('full',classifiers,take(x,mark))
    writearr(V/'full_rank.npy',r)
    log('ready full',r.shape)
else:
    res=np.empty((6000,64,2),'f')
    dev=np.arange(4200)
    for fold,left in enumerate(np.array_split(np.random.default_rng(42).permutation(dev),3)):
        classifiers=train(np.setdiff1d(dev,left))
        res[left]=predict('split',classifiers,take(f[left],short[left]))
        log('OOF fold',fold,'done')
    classifiers=train(dev)
    res[4200:]=predict('split',classifiers,take(f[4200:],short[4200:]))
    writearr(V/'split_rank.npy',res)
    _,p,x=sample('blind')
    writearr(V/'blind_rank.npy',predict('blind',classifiers,take(x,align('blind',p))))
    log('ready development',res.shape)
