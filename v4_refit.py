"""After locking weights, include the 1,800 evaluation rows in the last calibration fit."""
from v4_mix import *
from v4_lang import addlang
def get(name):return json.loads((D4/(name+'.json')).read_text())
components=[('history',time4),('format',style4),('rr',pair4),('detail',detail4)]
def refit():
    cfg=get('locked');lang=get('lang_lock')
    # The two cohorts remain separate for all between-query normalization.
    data=[(k,init4(k)) for k in ['dev','hold']]
    c,s=[np.concatenate([values[j] for k,values in data]) for j in (0,1)]
    t=y[np.r_[dev,val]]
    assert len(c)==6000 and len(np.unique(t))==6000 and not np.intersect1d(dev,val).size
    state={'params':cfg['params'],'alpha':lang['scale'],'fit_rows':len(c)}
    for key,fn in components:
        m=np.concatenate([fn(k,a[0],a[3]) for k,a in data])
        w=fit_offset(s,m,c,t,lam=.025,bounds=(-.50,.58),basepen=.30)
        state[key]=w.tolist()
        log('calibrated',key,len(t))
    tree=np.concatenate([time_features(k,a[0],a[3]) for k,a in data])
    for seed in [42,81]:
        m=train_meta(tree,s,c,t,seed)
        m.save_model(str(D4/f'final_date_{seed}.txt'))
    if state['alpha']>0:
        x=np.concatenate([addlang(k) for k,_ in data])
        base=np.concatenate([mix(a[0],a[1],np.load(D4/(k+'_all.npy')),cfg['params'])[0] for k,a in data])
        state['lang']=fit_offset(base,x,c,t,lam=.029,bounds=(-.48,.55),basepen=.48).tolist()
    (D4/'refit.json').write_text(json.dumps(state,indent=2))
    log('calibration complete',len(t),state['alpha'])
def pipeline():
    cfg=get('refit')
    c,s,ref,seen,band=init4('full')
    v=[]
    for name,fn in components:
        x=fn('full',c,seen)
        z=predict(np.array(cfg[name]),s,x)
        v.append(z-s)
        log('full component',name,np.round(np.quantile(z-s,[.05,.50,.95]),3).tolist())
        del x
    x=time_features('full',c,seen)
    v.append(sum(pred(lgb.Booster(model_file=str(D4/f'final_date_{seed}.txt')),x)*.5 for seed in [42,81]))
    stack=np.stack(v,-1)
    stack-=stack.mean(1,keepdims=True)
    raw,intermediate=mix(c,s,stack,cfg['params'])
    if cfg['alpha']>0:
        adjusted=predict(np.array(cfg['lang']),raw,addlang('full'))
        raw=raw+cfg['alpha']*(adjusted-raw)
    z=merge(c,raw,(*cfg['params'][-2:],1.))
    return c,raw,z,ref,seen,band,cfg
if __name__=='__main__':refit()
