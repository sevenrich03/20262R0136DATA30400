"""Cross-fitted catalog style, age, and review distribution. No item or query identifiers are features."""
from v4_history import profiles,root,load,ft,dev,vt,cat,tr,te,y,layout,log,sys,writearr,clean,Path
import string, re
import numpy as np
from collections import Counter
from sklearn.ensemble import ExtraTreesRegressor
import lightgbm as lgb
from threadpoolctl import threadpool_limits
years=re.compile(r'(?<!\d)((?:19[89]|20[012])\d)(?!\d)')
words=re.compile(r'\w+')
def field(s):
    z=words.findall(s) or ['']
    sz=max(1,len(s))
    m=len(z)
    chars=Counter(s)
    y0=[int(n) for n in years.findall(s) if int(n)<=2024]
    low=s.lower()
    return [len(s),m,len(set(z))/m,len(set(s)),sum(t.isupper() for t in z)/m,
            sum(t.istitle() for t in z)/m,sum(t.islower() for t in z)/m,
            sum(len(t)>=9 for t in z)/m,sum(1 for t in z if any(a.isdigit() for a in t))/m,
            sum(t.isdigit() for t in z)/m,sum(v for k,v in chars.items() if ord(k)>127)/sz,
            sum(v for k,v in chars.items() if k in string.punctuation)/sz,
            max(map(len,z)),sz/m,len(s.split('  ')),s.count('\n'),max(y0,default=0),
            len(y0),int(s.endswith('.')),int(bool(s) and s[0].isupper()),int(bool(s) and not s[0].isalnum())]+[
                chars[t]/sz for t in ' ,:().-;|+&"™®【】/!%']+[low.count(a) for a in (' with ',' for ',' and ',' of ','-','pack','new','inch','warranty','free','quality','gift','perfect','service','product','compatible','easy','support','100%','we ','customer','year','used','please','your ','package','guarantee','designed')]
def style_vectors():
    counts=Counter(clean(x['store']).lower() for x in cat)
    features=[]
    for d in cat:
        title,shop,feat,desc=[d[k] or '' for k in ['title','store','features','description']]
        st=clean(shop).lower()
        r=[counts[st],len(shop),shop.isupper(),shop.istitle(),st in title.lower(),title.lower().startswith(st),
            st in desc.lower(),st in feat.lower(),len(feat)/(1+len(title)),len(desc)/(1+len(title))]
        features.append(r+field(title)+field(feat)+field(desc))
    return np.asarray(features,dtype='f')
def fit(part,X,R):
    ids=np.arange(20000) if part=='full' else ft
    target=np.hstack([R[ids,:,:6].mean(1),R[ids,:,:6].std(1),R[ids,:,0].min(1)[:,None],
            R[ids,:,0].max(1)[:,None],R[ids,:,7:12].mean(1)])
    center,scale=target.mean(0),target.std(0).clip(.01)
    target=(target-center)/scale
    folds=np.array_split(np.random.default_rng(223).permutation(len(ids)),4)
    pred=np.zeros((len(cat),target.shape[1]),'f')
    tree=np.zeros((len(cat),4),'f')
    loo=np.zeros_like(target);bs=np.zeros((len(ids),4),'f')
    for fold,valid in enumerate(folds):
        train=np.setdiff1d(np.arange(len(ids)),valid)
        ix=y[ids[train]]
        model=ExtraTreesRegressor(n_estimators=112,min_samples_leaf=6,max_features=.19,n_jobs=5,
            random_state=102+fold,bootstrap=False,max_depth=23)
        model.fit(X[ix],target[train])
        pp=model.predict(X)
        pred+=pp/len(folds)
        loo[valid]=pp[y[ids[valid]]]
        xs=lgb.Dataset(X[ix],label=target[train,0])
        for m,col in enumerate([0,1,4,6]):
            xs.set_label(target[train,col])
            opt=dict(objective='regression',seed=2026,num_threads=4,deterministic=True,force_col_wise=True,
                verbosity=-1,max_depth=7,num_leaves=21,feature_fraction=.72,learning_rate=.066,max_bin=95,
                lambda_l2=3.,min_data_in_leaf=38)
            t=lgb.train(opt,xs,num_boost_round=105)
            r=t.predict(X,num_threads=5)
            tree[:,m]+=r/len(folds)
            bs[valid,m]=r[y[ids[valid]]]
        log('style fold',part,fold)
    pred[y[ids]]=loo;tree[y[ids]]=bs
    log('style agreement',part,np.round((loo*target).mean(0)[:6],3).tolist())
    return pred,tree,center,scale
def score(k,data,R):
    h,g,center,scale=data
    i,_,a,_,_=layout(k);c=np.load(Path(k)/'short.npy')[:,:64]
    i=i[:len(c)];a=a[:len(c),a[0]>=0]
    m=R[i[:,None],a]
    q=np.hstack([m[:,:,:6].mean(1),m[:,:,:6].std(1),m[:,:,0].min(1)[:,None],m[:,:,0].max(1)[:,None],m[:,:,7:12].mean(1)])
    q=((q-center)/scale).clip(-3,3)
    b=h[c].clip(-2.5,2.5);p=g[c].clip(-2.5,2.5)
    u=.55*b[:,:,[0,1,4,6]]+.45*p
    v=q[:,None,[0,1,4,6]]
    f=b*(q[:,None,:]-.53*b)
    fields=[u*(v-.58*u),-np.abs(v-u),u,f[:,:,[2,3,5,8,9,10,11,12,13]],f[:,:,14:].mean(2,keepdims=True)]
    rank=np.concatenate(fields,axis=2).astype('f')
    assert np.isfinite(rank).all()
    writearr(root/(k+'_format.npy'),rank)
    log('style complete',k,rank.shape)
if __name__=='__main__':
    with threadpool_limits(limits=5):
        R=profiles()
        cache=root/'style_vectors.npy'
        if not cache.exists():writearr(cache,style_vectors())
        X=np.load(cache)
        log('catalog signals',X.shape)
        for part in sys.argv[1:]:
            prediction=fit(part,X,R)
            for name in (['full'] if part=='full' else ['split','blind']):score(name,prediction,R)
