"""Fit residuals to a listwise loss. Select combinations on cross-predictions from development only."""
from v4_style import *
import lightgbm as lgb
from v4_history import profiles
from functools import lru_cache
@lru_cache(maxsize=1)
def summary():return profiles()
def time_features(k,c,seen):
    part,sl=params(k)
    I,J,A,B,active=layout(part)
    i=I[sl];qslot=A[sl,:3] if part=='split' else A[sl]
    v=summary()[i[:,None],qslot,:6]
    mean=v.mean(1);std=v.std(1)
    hist=read4(k,'history')
    extra=read4(k,'format')
    values=np.stack([mean[:,0],std[:,0],mean[:,1],mean[:,2],mean[:,3],mean[:,4],mean[:,5]],1)
    qt=np.broadcast_to(values[:,None,:],(*c.shape,values.shape[1]))
    data=np.concatenate([hist,extra,qt,seen[:,:,None]],-1)
    assert data.shape[:2]==c.shape
    return data.astype('f',copy=False)
def train_meta(x,s,c,t,seed):
    target=(c==t[:,None])
    ok=target.any(1)
    start=np.asarray(s[ok],dtype='d')
    label=target[ok].astype('d')
    ds=lgb.Dataset(x[ok].reshape(-1,x.shape[-1]),label=label.ravel())
    def grad(raw,data):
        logits=raw.reshape(start.shape)+start
        p=softmax(logits,axis=1)
        return (p-label).ravel(),np.maximum(.0002,p*(1-p)).ravel()
    cfg=dict(objective=grad,metric='None',seed=seed,num_threads=5,deterministic=True,force_col_wise=True,
              max_bin=80,verbosity=-1,max_depth=5,num_leaves=11,min_data_in_leaf=160,
              min_sum_hessian_in_leaf=4,learning_rate=.071,lambda_l2=6.,feature_fraction=.63)
    return lgb.train(cfg,ds,num_boost_round=108)
def pred(m,x):
    return np.vstack([m.predict(x[sl].reshape(-1,x.shape[-1]),raw_score=True,num_threads=5).reshape(x[sl].shape[:2])
                      for sl in chunk(range(len(x)),550)])
def treefit(k,c,s,seen,t=None):
    x=time_features(k,c,seen)
    if k=='dev':
        z=np.zeros(c.shape)
        for fold,rows in enumerate(np.array_split(np.random.default_rng(114).permutation(len(t)),3)):
            i=np.setdiff1d(np.arange(len(t)),rows)
            m=train_meta(x[i],s[i],c[i],t[i],41+fold)
            z[rows]=pred(m,x[rows])
        for seed in [42,81]:
            m=train_meta(x,s,c,t,seed);m.save_model(str(D4/f'date_{seed}.txt'))
        return z
    return sum(pred(lgb.Booster(model_file=str(D4/f'date_{seed}.txt')),x)*.5 for seed in [42,81])
def residuals(k,c,s,seen):
    if k=='dev':
        v=[np.load(D4/(key+'_oof.npy'))-s for key in ['history','format','rr','detail']]
    else:
        v=[]
        for key,fn in [('history',time4),('format',style4),('rr',pair4),('detail',detail4)]:
            w=json.loads((D4/(key+'_dev.json')).read_text())['weights']
            v.append(predict(np.asarray(w),s,fn(k,c,seen))-s)
    v.append(treefit(k,c,s,seen,y[dev] if k=='dev' else None))
    signals=np.stack(v,-1)
    signals-=signals.mean(1,keepdims=True)
    assert np.isfinite(signals).all()
    return signals
def mix(c,s,x,combo):
    weights,exposure,bp=combo
    raw=s+x@np.asarray(weights)
    return raw,merge(c,raw,(exposure,bp,1.))
def evaluate_choices():
    c,s,z,seen,band=init4('dev')
    x=residuals('dev',c,s,seen)
    writearr(D4/'dev_all.npy',x)
    t=y[dev]
    for n in range(x.shape[-1]):
        log('component',n,assess(c,scores4(c,s+x[:,:,n]),t))
    w=fit_offset(s,x,c,t,lam=.003,bounds=(0,1.6),basepen=1e5)[1:]
    log('dev coefficients',w.round(3).tolist())
    # Evaluate a small grid, with shrinkage towards a balanced model for nearly tied results.
    options=[]
    for base in [w,.82*w,np.array([.65,.5,.65,.65,.4]),np.array([.75,.55,.35,.6,.15]),
                 np.array([.8,.45,.55,.4,.35]),np.array([.6,.4,.45,.4,.30]),np.array([1.,0,0,0,0])]:
        for a,b in [(0.,1.),(.14,.86),(.26,.77)]:
            coeff=[base.tolist(),a,b]
            raw,sc=mix(c,s,x,coeff)
            m=assess(c,sc,t)
            low=parts(c,sc,band,t)
            value=m[2]+.15*m[1]+.10*m[3]+.17*low[0]-120*m[4]
            options.append([value,coeff,m,low])
    options.sort(key=lambda u:-u[0])
    close=options[:3]
    # Smooth the near-optimal configurations to reduce cutoff-specific fluctuations.
    weight=np.array([.55,.30,.15])
    params=[np.average([a[1][j] for a in close],weights=weight,axis=0).tolist() for j in range(3)]
    r,zz=mix(c,s,x,params)
    stats=delta4(c,z,zz,t)
    log('dev alternative',options[0][1],options[0][2])
    log('fixed',params)
    log('dev results',stats)
    cfg=dict(params=params,component_weights=w.tolist(),dev=stats,choices=options)
    (D4/'locked.json').write_text(json.dumps(cfg,indent=2))
def check():
    cfg=json.loads((D4/'locked.json').read_text())
    results={}
    for k in ('hold','blind'):
        c,s,z,seen,band=init4(k)
        x=residuals(k,c,s,seen)
        writearr(D4/(k+'_all.npy'),x)
        raw,score=mix(c,s,x,cfg['params'])
        out=delta4(c,z,score,y[val])
        log(k,out)
        results[k]=out
    (D4/'compare.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    evaluate_choices()
    check()
