"""Expanded candidate pool and cross-fitted, review-aware ranking."""
import json
import gc
import numpy as np
import lightgbm as lgb
from scipy import sparse
from dataset import CACHE,RESULTS,export,load,seed,split
from lexical import weighted
from rerank import overlap, vecsum

CHANNELS=("bm25","title","word","phrases","dense","finetuned","metric","consensus","titlephrase","chars")
WEIGHTS=(.3,.9,1.,1.4,.4,.6,.3,1.1,1.25,.7)
DEPTH=150

def fuse():
    old=[np.load(CACHE/(name+'.npz')) for name in CHANNELS]
    idx=np.stack([v['idx'] for v in old],1)
    scores=np.stack([v['scores'] for v in old],1)
    rr=1/(12+np.arange(100,dtype='f'))
    votes=np.asarray(WEIGHTS,'f')[:,None]*rr
    c=np.empty((len(idx),DEPTH),np.int32)
    f=np.zeros((len(idx),DEPTH,1+3*len(old)),dtype='f')
    channels=np.arange(len(old))[:,None]
    for i,row in enumerate(idx):
        items,inv=np.unique(row.ravel(),return_inverse=True)
        total=np.bincount(inv,weights=votes.ravel())
        sel=np.argsort(-total,kind='stable')[:DEPTH]
        assert len(sel)==DEPTH
        c[i]=items[sel];f[i,:,0]=total[sel]
        buf=np.zeros((len(items),len(old),3),'f')
        at=inv.reshape(row.shape)
        buf[at,channels,0]=scores[i]
        buf[at,channels,1]=scores[i]/np.maximum(1e-7,scores[i,:,:1])
        buf[at,channels,2]=rr
        f[i,:,1:]=buf[sel].reshape(DEPTH,-1)
    return c,f

def dot(a,b):
    return vecsum(a.multiply(b))

def pair_features(candidates,raw,start,end,groups=None):
    def read(name):return sparse.load_npz(CACHE/(name+'.npz'))
    q=read('q')
    fields=[read(k) for k in ('doc','title_doc','store')]
    idf=np.log((50001)/(1+np.load(CACHE/'df.npy'))).astype('f')
    z=np.load(CACHE/'vectors.npz')
    doc=z['d']; dg=[z['q'],z['tuned']]
    net=np.load(CACHE/'metric_vectors.npz')
    nd,nq,nc,nqc,fold=[net[k] for k in ('d','q','dc','qc','fold')]
    title=[(read(k+'_d'),read(k+'_q'),read(k+'_qsum'),read(k+'_dw'),read(k+'_qw'),np.load(CACHE/(k+'_idf.npy'))) for k in ('consensus','titlephrase')]
    chard,charq=read('chars_dw'),read('chars_qw')
    fd,fq,fdw,fqw=[read('fullphrase_'+k) for k in ('d','q','dw','qw')]
    fi=np.load(CACHE/'fullphrase_idf.npy')
    rev=weighted(read('consensus_q5'),title[0][-1],1.2)
    out=None
    indices=np.arange(start,end) if groups is None else np.asarray(groups)
    for batch in range(0,len(indices),64):
        ids=indices[batch:batch+64]
        items=candidates[ids]
        flat=items.ravel()
        ii=np.repeat(ids,DEPTH)
        text=q[ii]
        ff=[]
        for field in fields:
            ff.extend(overlap(text,field[flat],idf))
        for enc in dg:
            ff.append(np.einsum('bkd,bd->bk',doc[items],enc[ids]).ravel())
        for d,u,s,dw,qw,idf2 in title:
            mat=d[flat];query=u[ii];freq=s[ii]
            ff.extend(overlap(query,mat,idf2))
            ff.append(dot(qw[ii],dw[flat]))
            # Directional coverage of frequent and independently repeated words.
            ff.append(dot(query,mat.sign().multiply(idf2)))
            ff.append(dot(freq,mat.sign().multiply(idf2)))
            for threshold in (2,3):
                qq=query.copy();qq.data=(qq.data>=threshold).astype('f');qq.eliminate_zeros()
                ff.append(dot(qq,mat.sign().multiply(idf2)))
            # Maximum rarity of matched versus missing title terms
            missing=mat.sign()-mat.sign().multiply(query.sign())
            missing.eliminate_zeros()
            ff.append(missing.multiply(idf2).max(axis=1).toarray().ravel())
        ff.append(dot(charq[ii],chard[flat]))
        ff.append(dot(fqw[ii],fdw[flat]))
        ff.extend(overlap(fq[ii],fd[flat],fi))
        # A strong match in one review can compensate for weaker other reviews.
        dw=title[0][3][flat]
        individual=np.stack([dot(rev[ii*5+j],dw) for j in range(5)],1)
        sr=np.sort(individual,axis=1)
        ff.extend([sr[:,0],sr[:,-1],sr[:,-2],sr.mean(1),sr.std(1),(sr>0).sum(1)])
        # Dense and category scores with cross-fitted encoders.
        nscore=np.empty(items.shape,'f');cscore=np.empty_like(nscore)
        for k in np.unique(fold[ids]):
            m=fold[ids]==k
            nscore[m]=np.einsum('bkd,bd->bk',nd[k,items[m]],nq[ids[m]])
            cscore[m]=np.einsum('bkd,bd->bk',nc[k,items[m]],nqc[ids[m]])
        ff.extend([nscore.ravel(),cscore.ravel()])
        extras=np.stack(ff,1).reshape(len(ids),DEPTH,-1)
        base=raw[ids]
        # Relative score and margin within the candidate group.
        key=np.concatenate([base[:,:,0:1],base[:,:,1::3],extras[:,:,-2:]],2)
        relative=(key-key.max(1,keepdims=True))/(np.abs(key.max(1,keepdims=True))+1e-6)
        allf=np.concatenate([base,extras,relative],axis=2).astype('f')
        if out is None:out=np.empty((len(indices),DEPTH,allf.shape[-1]),'f')
        out[batch:batch+len(ids)]=allf
        if batch%2048==0:print('features',batch,'/',len(indices),allf.shape[-1],flush=True)
    return out

def metrics(pred,labels,idx):
    return (pred[idx,:10]==labels[idx,None]).any(1).mean()

def main():
    seed()
    import time
    while not (CACHE/'fullphrase_idf.npy').exists():time.sleep(5)
    catalog,rows,y=load();tr,va=split(y)
    c,raw=fuse()
    cap=(c[va]==y[va,None]).any(1).mean()
    print('candidate ceiling',cap,flush=True)
    export('fusion_plus',c,catalog,rows,y)
    # Persist labeled features to permit inexpensive ranker experiments.
    x=pair_features(c,raw,0,len(y))
    np.save(CACHE/'plus_train.npy',x);np.save(CACHE/'plus_candidates.npy',c);np.save(CACHE/'plus_raw.npy',raw)
    eligible=tr[(c[tr]==y[tr,None]).any(1)]
    target=(c[eligible]==y[eligible,None]).astype(np.int8)
    print('fit',len(eligible),x.shape,flush=True)
    train_x=x[eligible].reshape(-1,x.shape[-1])
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=360,learning_rate=.04,num_leaves=31,max_depth=8,
        min_child_samples=90,max_bin=63,reg_lambda=2.,lambdarank_truncation_level=15,n_jobs=5,
        verbosity=-1,deterministic=True,force_col_wise=True,random_state=42)
    val_x=x[va].reshape(-1,x.shape[-1])
    model.fit(train_x,target.ravel(),group=[DEPTH]*len(eligible),eval_set=[(val_x,(c[va]==y[va,None]).ravel().astype(int))],eval_group=[[DEPTH]*len(va)],eval_at=[10],callbacks=[lgb.log_evaluation(60)])
    del train_x,val_x;gc.collect()
    model.booster_.save_model(str(CACHE/'plus_model.txt'))
    order=np.empty_like(c)
    vscore=model.predict(x[va].reshape(-1,x.shape[-1])).reshape(len(va),DEPTH)
    order[va]=np.take_along_axis(c[va],np.argsort(-vscore,axis=1,kind='stable'),axis=1)
    print('enhanced validation',metrics(order,y,va),flush=True)
    # Predict train and test in batches.
    for ids in (tr,):
        score=model.predict(x[ids].reshape(-1,x.shape[-1])).reshape(len(ids),DEPTH)
        order[ids]=np.take_along_axis(c[ids],np.argsort(-score,axis=1,kind='stable'),axis=1)
    del x;gc.collect()
    for start in range(len(y),len(rows),4096):
        end=min(start+4096,len(rows))
        feat=pair_features(c,raw,start,end)
        score=model.predict(feat.reshape(-1,feat.shape[-1])).reshape(end-start,DEPTH)
        order[start:end]=np.take_along_axis(c[start:end],np.argsort(-score,axis=1,kind='stable'),axis=1)
    export('enhanced',order,catalog,rows,y,{'recall_at_150':float(cap)})
    np.save(CACHE/'enhanced_order.npy',order)
if __name__=='__main__':main()
