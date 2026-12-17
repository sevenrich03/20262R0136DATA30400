"""Self-contained source bundle for the enhanced pipeline.
Run python enhanced_bundle.py --extract-only to write the source files.
Then follow ENHANCED.md or use bash run_enhanced.sh.
No dataset, model weights or outputs are bundled.
"""
from pathlib import Path
import argparse

FILES = {
'metric.py': r'''"""In-domain supervised dense retrieval with hard negatives and category supervision."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dataset import CACHE, load, seed, split, export

class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.1),nn.Linear(384,256))
        self.cat = nn.Linear(256,500)
    def forward(self,x):
        return F.normalize(x + .5*self.net(x),dim=-1)

def fit(q,d,negatives,y,cat,indices):
    qt,dt=Tower(),Tower()
    opt=torch.optim.AdamW(list(qt.parameters())+list(dt.parameters()),lr=.001,weight_decay=.02)
    rng=np.random.default_rng(42)
    for epoch in range(12):
        for batch in np.array_split(rng.permutation(indices),int(np.ceil(len(indices)/128))):
            hard=negatives[batch[:,None],rng.integers(0,80,size=(len(batch),12))]
            hard=np.where(hard==y[batch,None],negatives[batch,-1:],hard)
            pos=dt(d[y[batch]])
            a=qt(q[batch])
            b=dt(d[hard.reshape(-1)]).reshape(len(batch),12,-1)
            logits=30*a@pos.T
            extra=30*torch.einsum('bd,bhd->bh',a,b)
            extra=extra.masked_fill(torch.from_numpy(hard==y[batch,None]),-100)
            loss=F.cross_entropy(torch.cat([logits,extra],1),torch.arange(len(batch)))
            loss+=.16*(F.cross_entropy(qt.cat(a),cat[batch])+F.cross_entropy(dt.cat(pos),cat[batch]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (3,7,11): print("metric epoch",epoch+1,round(loss.item(),4),flush=True)
    qt.eval();dt.eval()
    with torch.no_grad():
        qv=torch.cat([qt(x) for x in q.split(512)])
        dv=torch.cat([dt(x) for x in d.split(512)])
        qc=F.normalize(torch.softmax(qt.cat(qv),dim=1))
        dc=F.normalize(torch.softmax(dt.cat(dv),dim=1))
    return qv,dv,qc,dc

def main():
    seed()
    catalog,rows,y=load()
    tr,va=split(y)
    cats=torch.tensor(np.unique([r['category_path'] for r in rows[:len(y)]],return_inverse=True)[1])
    z=np.load(CACHE/'vectors.npz')
    q,d=torch.from_numpy(z['q']),torch.from_numpy(z['d'])
    negatives=np.load(CACHE/'candidates.npy')
    # Cross-fit rankings and pair scores for training queries.
    idx=np.empty((len(q),100),np.int32);scores=np.empty_like(idx,dtype='f')
    qout=np.empty((len(q),256),'f');cout=np.empty((len(q),500),'f')
    dc_all=[]
    masks=np.full(len(q),2,np.int8)
    for fold in range(3):
        a,b=np.array_split(tr,2)
        learn,apply=[(b,a),(a,b),(tr,np.concatenate([va,np.arange(len(y),len(q))]))][fold]
        qv,dv,qc,dc=fit(q,d,negatives,y,cats,learn)
        dc_all.append((dv.numpy(),dc.numpy()))
        masks[apply]=fold
        qout[apply]=qv[apply].numpy()
        cout[apply]=qc[apply].numpy()
        for j in range(0,len(apply),256):
            ids=apply[j:j+256]
            v,k=(qv[ids]@dv.T).topk(100,dim=1)
            idx[ids]=k.numpy();scores[ids]=v.numpy()
        print('fold',fold,'done',flush=True)
    export('metric',idx,catalog,rows,y)
    np.savez(CACHE/'metric',idx=idx,scores=scores)
    np.savez(CACHE/'metric_vectors',q=qout,qc=cout,d=np.stack([x[0] for x in dc_all]),dc=np.stack([x[1] for x in dc_all]),fold=masks)

if __name__=='__main__':main()
''',
'review_channels.py': r'''"""Catalog-only title, consensus phrase, and character retrieval."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from dataset import CACHE,clean,load,seed,export
from lexical import retrieve,weighted
from phrases import tokens

def stemwords(s):
    for w in s.split():
        if w not in ENGLISH_STOP_WORDS and len(w)>1:
            if len(w)>4 and w.endswith('ies'):w=w[:-3]+'y'
            elif len(w)>4 and w.endswith('s') and not w.endswith(('ss','us','is')):w=w[:-1]
            yield w

def main():
    seed()
    catalog,rows,y=load()
    titles=[clean(x['title']+' '+x['store']) for x in catalog]
    reviews=[clean(r['text']) for row in rows for r in row['reviews']]
    for name, analyzer, minimum in [('consensus',stemwords,1),('titlephrase',tokens,1)]:
        v=CountVectorizer(analyzer=analyzer,min_df=minimum,dtype=np.float32)
        d=v.fit_transform(titles)
        q5=v.transform(reviews)
        q=sum(q5[i::5].sign() for i in range(5)).tocsr()
        qsum=sum(q5[i::5] for i in range(5)).tocsr()
        idf=np.log1p((len(catalog)+.5)/(np.bincount(d.indices,minlength=d.shape[1])+.5)).astype('f')
        doc=weighted(d,idf,.75)
        query=weighted(q,idf,1.2)
        pred=retrieve(query,doc,name)
        export(name,pred,catalog,rows,y)
        for key,m in [('d',d),('q',q),('qsum',qsum),('q5',q5),('dw',doc),('qw',query)]:
            sparse.save_npz(CACHE/(name+'_'+key+'.npz'),m)
        np.save(CACHE/(name+'_idf.npy'),idf)
    del q5,qsum,q,doc,query,d
    # Use character n-grams on title terms; unique words limit long-review repetition.
    v=CountVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=3,max_features=100000,dtype=np.float32)
    d=v.fit_transform(titles)
    q=v.transform(' '.join(sorted(set(' '.join(reviews[i:i+5]).split())-ENGLISH_STOP_WORDS)) for i in range(0,len(reviews),5))
    idf=np.log1p((len(catalog)+.5)/(np.bincount(d.indices,minlength=d.shape[1])+.5)).astype('f')
    dw=weighted(d,idf,.9)
    qw=weighted(q,idf,1.15)
    pred=retrieve(qw,dw,'chars')
    export('chars',pred,catalog,rows,y)
    sparse.save_npz(CACHE/'chars_dw.npz',dw)
    sparse.save_npz(CACHE/'chars_qw.npz',qw)
if __name__=='__main__':main()
''',
'phrase_features.py': r'''"""Exact phrase evidence for every reranking candidate, beyond retrieval depth."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from dataset import CACHE, clean, load, seed
from phrases import tokens
from lexical import weighted

def main():
    seed()
    catalog,rows,_=load()
    v=CountVectorizer(analyzer=tokens,dtype=np.float32,min_df=2)
    d=v.fit_transform(clean(" ".join([x["title"]]*3+[x["store"],x["features"],x["description"]])) for x in catalog)
    q=sum(v.transform(clean(row['reviews'][i]['text']) for row in rows).sign() for i in range(5))
    idf=np.log((50001)/(1+np.bincount(d.indices,minlength=d.shape[1]))).astype('f')
    for k,m in [('d',d),('q',q),('dw',weighted(d,idf,.65)),('qw',weighted(q,idf,1.15))]:
        sparse.save_npz(CACHE/('fullphrase_'+k+'.npz'),m)
    np.save(CACHE/'fullphrase_idf.npy',idf)
if __name__=='__main__':main()
''',
'rerank_plus.py': r'''"""Expanded candidate pool and cross-fitted, review-aware ranking."""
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
''',
'categories.py': r'''"""Cross-fitted category prototypes derived only from matched training pairs."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from dataset import CACHE,load,seed,split
from lexical import weighted

def main():
    seed()
    catalog,rows,y=load();tr,va=split(y)
    names,cat=np.unique([r['category_path'] for r in rows[:len(y)]],return_inverse=True)
    q=sparse.load_npz(CACHE/'q.npz')
    d=sparse.load_npz(CACHE/'doc.npz')
    t=sparse.load_npz(CACHE/'title_doc.npz')
    idf=np.log1p(50000/(1+np.load(CACHE/'df.npy'))).astype('f')
    q=weighted(q,idf,.7)
    d=normalize(weighted(d,idf,.7)+2*weighted(t,idf,.7),copy=False)
    ds=[];qs=np.empty((len(rows),len(names)),np.float32)
    fold=np.empty(len(rows),np.int8)
    a,b=np.array_split(tr,2)
    for f,(learn,apply) in enumerate([(b,a),(a,b),(tr,np.r_[va,np.arange(len(y),len(rows))])]):
        scale=sparse.csr_matrix((np.ones(len(learn),'f'),(cat[learn],np.arange(len(learn)))),shape=(len(names),len(learn)))
        cq=normalize(scale@q[learn])
        cd=normalize(scale@d[y[learn]])
        # Combine within-domain and cross-domain centroid similarities.
        both=normalize(cq+cd)
        qscore=(.8*(q[apply]@cq.T)+.2*(q[apply]@both.T)).toarray()
        dscore=(.8*(d@cd.T)+.2*(d@both.T)).toarray()
        qs[apply]=qscore;ds.append(dscore);fold[apply]=f
        if f==2:
            print('prototype validation top1', (qscore[:len(va)].argmax(1)==cat[va]).mean(),flush=True)
            print('catalog labeled validation top1',(dscore[y[va]].argmax(1)==cat[va]).mean(),flush=True)
    np.savez(CACHE/'categories',q=qs,d=np.stack(ds),fold=fold)

def align(c):
    z=np.load(CACHE/'categories.npz')
    q,d,fold=z['q'],z['d'],z['fold']
    out=np.empty((*c.shape,6),dtype='f')
    for a in range(0,len(c),32):
        b=min(a+32,len(c))
        ids=np.arange(a,b)
        for f in np.unique(fold[ids]):
            ii=ids[fold[ids]==f];dv=d[f,c[ii]];qv=q[ii]
            dot=np.einsum('bkd,bd->bk',dv,qv)
            qtop=qv.argmax(1);dtop=dv.argmax(2)
            out[ii,:,0]=dot/(np.linalg.norm(dv,axis=2)*np.linalg.norm(qv,axis=1)[:,None]+1e-7)
            out[ii,:,1]=dot
            out[ii,:,2]=dtop==qtop[:,None]
            out[ii,:,3]=np.take_along_axis(dv,qtop[:,None,None],axis=2).squeeze(2)
            out[ii,:,4]=np.take_along_axis(np.broadcast_to(qv[:,None,:],dv.shape),dtop[:,:,None],axis=2).squeeze(2)
            out[ii,:,5]=np.minimum(dv,qv[:,None,:]).sum(2)
    return out
if __name__=='__main__':main()
''',
'inverse.py': r'''"""Document-side score calibration across the supplied query groups."""
import numpy as np
from dataset import CACHE
from rerank_plus import CHANNELS

def compute():
    for key in CHANNELS:
        if (CACHE/("inverse_"+key+".npz")).exists(): continue
        z=np.load(CACHE/(key+'.npz'))
        idx,score=z['idx'],z['scores']
        d,s=idx.ravel(),score.ravel()
        # Sort by document, then descending similarity, then stable position.
        p=np.lexsort((np.arange(len(d)), -s,d))
        sd=d[p]; ss=s[p]
        boundary=np.r_[True,sd[1:]!=sd[:-1]]
        start=np.maximum.accumulate(np.where(boundary,np.arange(len(d)),0))
        rank=np.empty(len(d),'f');ratio=rank.copy();count=rank.copy()
        rank[p]=1/(1+np.arange(len(d))-start)
        ratio[p]=ss/np.maximum(1e-6,ss[start])
        totals=np.bincount(d,minlength=50000)
        count[p]=np.log1p(totals[sd])
        np.savez(CACHE/('inverse_'+key+'.npz'),idx=idx,rank=rank.reshape(idx.shape),ratio=ratio.reshape(idx.shape),count=count.reshape(idx.shape))
        print('inverse',key,flush=True)

def align(c):
    # Within each query, map inverse scores to the expanded candidate IDs.
    out=np.zeros((*c.shape,3*len(CHANNELS)),np.float32)
    for k,key in enumerate(CHANNELS):
        z=np.load(CACHE/('inverse_'+key+'.npz'))
        idx=z['idx'];features=np.stack([z['rank'],z['ratio'],z['count']],-1)
        for i,row in enumerate(c):
            p=np.argsort(row)
            a=np.searchsorted(row[p],idx[i])
            a=np.minimum(a,len(row)-1)
            valid=row[p[a]]==idx[i]
            out[i,p[a[valid]],k*3:k*3+3]=features[i,valid]
    return out
if __name__=='__main__':compute()
''',
'pretrained.py': r'''"""Local MiniLM semantic retrieval. No text is sent to a model service."""
import hashlib
from pathlib import Path
import time
import urllib.request
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
import torch
from dataset import CACHE,clean,load,seed,split,export
from sklearn.preprocessing import normalize

MODEL='sentence-transformers/msmarco-MiniLM-L6-cos-v5'
REV='14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3'

def setup():
    path=CACHE/'minilm';path.mkdir(exist_ok=True)
    for remote,name in [('tokenizer.json','tokenizer.json'),('onnx/model_qint8_avx512_vnni.onnx','model_vnni.onnx')]:
        f=path/name
        if not f.exists():
            urllib.request.urlretrieve(f'https://huggingface.co/{MODEL}/resolve/{REV}/{remote}',str(f)+'.part')
            Path(str(f)+'.part').replace(f)
    tok=Tokenizer.from_file(str(path/'tokenizer.json'))
    tok.enable_truncation(max_length=72)
    tok.enable_padding(pad_id=0,pad_token='[PAD]')
    op=ort.SessionOptions();op.intra_op_num_threads=3;op.inter_op_num_threads=1
    sess=ort.InferenceSession(str(path/'model_vnni.onnx'),sess_options=op,providers=['CPUExecutionProvider'])
    print('model loaded',flush=True)
    return tok,sess

def encode(texts,tok,sess):
    data=np.empty((len(texts),384),np.float32)
    for a in range(0,len(texts),64):
        batch=tok.encode_batch(texts[a:a+64])
        ids=np.asarray([r.ids for r in batch],np.int64)
        mask=np.asarray([r.attention_mask for r in batch],np.int64)
        types=np.asarray([r.type_ids for r in batch],np.int64)
        values={'input_ids':ids,'attention_mask':mask,'token_type_ids':types}
        z=sess.run(None,{i.name:values[i.name] for i in sess.get_inputs()})[0]
        if z.ndim==3:z=(z*mask[:,:,None]).sum(1)/np.maximum(1,mask.sum(1)[:,None])
        data[a:a+len(batch)]=normalize(z.astype('f'))
        if a%4096==0:print('encoded',a,'/',len(texts),flush=True)
    return data

def main():
    import sys
    seed()
    cat,rows,y=load()
    tok,sess=setup()
    # Retain evidence from all five reviewers before truncation.
    q=[' '.join(' '.join(clean(r['text']).split()[:12]) for r in row['reviews']) for row in rows]
    d=[clean(x['title']+' '+x['store']+' '+x['features']+' '+x['description']) for x in cat]
    if '--benchmark' in sys.argv:
        t=time.monotonic()
        encode(q[:512],tok,sess)
        print('seconds per 512',time.monotonic()-t,flush=True)
        return
    p=CACHE/'pretrained_vectors.npz'
    if p.exists():
        data=np.load(p);dv,qv=data['d'],data['q']
    else:
        dv=encode(d,tok,sess)
        qv=encode(q,tok,sess)
        np.savez(p,d=dv,q=qv)
    d=torch.from_numpy(dv);q=torch.from_numpy(qv)
    idx=[];scores=[]
    for b in q.split(256):
        v,k=(b@d.T).topk(100,dim=1)
        idx.append(k.int().numpy());scores.append(v.numpy())
    idx=np.concatenate(idx);scores=np.concatenate(scores)
    export('pretrained',idx,cat,rows,y)
    np.savez(CACHE/'pretrained',idx=idx,scores=scores)
if __name__=='__main__':main()
''',
'semantic_tune.py': r'''"""Cross-fitted residual adaptation of the allowed pretrained search encoder."""
import numpy as np
import torch
from dense import fit
from dataset import CACHE,load,seed,split,export

def main():
    seed()
    c,r,y=load();tr,va=split(y)
    z=np.load(CACHE/'pretrained_vectors.npz')
    q,d=torch.from_numpy(z['q']),torch.from_numpy(z['d'])
    ix=np.empty((len(q),100),np.int32);sc=np.empty(ix.shape,'f')
    qo=np.empty(q.shape,'f')
    a,b=np.array_split(tr,2)
    for f,(learn,apply) in enumerate([(b,a),(a,b),(tr,np.r_[va,np.arange(len(y),len(q))])]):
        qt=fit(q,d,learn,y)
        qo[apply]=qt[apply].numpy()
        for j in range(0,len(apply),256):
            ids=apply[j:j+256]
            v,k=(qt[ids]@d.T).topk(100,dim=1)
            ix[ids]=k.int().numpy();sc[ids]=v.numpy()
        print('semantic adaptation fold',f,flush=True)
    export('semantic_tuned',ix,c,r,y)
    np.savez(CACHE/'semantic_tuned',idx=ix,scores=sc)
    np.save(CACHE/'semantic_tuned_q.npy',qo)
if __name__=='__main__':main()
''',
'backward.py': r'''"""Retrieve query groups from each catalog product, then invert the top lists."""
import numpy as np
from scipy import sparse
from sparse_dot_topn import sp_matmul_topn
import torch
from dataset import CACHE,load,seed,export

def invert(dids,qids,scores,ranks,forward,name,nq,cat,rows,y):
    # Reciprocal rank weighted by absolute similarity. This retrieval does not
    # impose a one-product-per-query or unique-query-per-product assignment.
    value=np.maximum(scores,0)/(1+ranks)**.65
    p=np.lexsort((dids,-value,qids))
    qi,di,vs=qids[p],dids[p],value[p]
    edges=np.searchsorted(qi,np.arange(nq+1))
    idx=np.empty((nq,100),np.int32);sc=np.zeros(idx.shape,'f')
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        selected=di[a:min(a+100,b)]
        idx[i,:len(selected)]=selected;sc[i,:len(selected)]=vs[a:a+len(selected)]
        if len(selected)<100:
            remaining=forward[i][~np.isin(forward[i],selected)]
            idx[i,len(selected):]=remaining[:100-len(selected)]
    export(name,idx,cat,rows,y)
    np.savez(CACHE/name,idx=idx,scores=sc)

def phrase(cat,rows,y):
    d=sparse.load_npz(CACHE/'fullphrase_dw.npz')
    q=sparse.load_npz(CACHE/'fullphrase_qw.npz')
    out=sp_matmul_topn(d,q.T.tocsr(),top_n=40,sort=True,n_threads=4)
    did=np.repeat(np.arange(len(cat)),np.diff(out.indptr))
    rank=np.arange(out.nnz)-np.repeat(out.indptr[:-1],np.diff(out.indptr))
    invert(did,out.indices,out.data,rank,np.load(CACHE/'phrases.npz')['idx'],'backphrase',len(rows),cat,rows,y)

def dense(cat,rows,y):
    z=np.load(CACHE/'pretrained_vectors.npz')
    q,d=torch.from_numpy(z['q']),torch.from_numpy(z['d'])
    qq=[];ss=[]
    for b in d.split(256):
        v,k=(b@q.T).topk(40,dim=1)
        qq.append(k.int().numpy());ss.append(v.numpy())
    ii=np.concatenate(qq);vv=np.concatenate(ss)
    invert(np.repeat(np.arange(len(d)),40),ii.ravel(),vv.ravel(),np.tile(np.arange(40),len(d)),
           np.load(CACHE/'pretrained.npz')['idx'],'backsemantic',len(rows),cat,rows,y)

if __name__=='__main__':
    import sys
    seed()
    cat,rows,y=load()
    if sys.argv[-1]=='phrase':phrase(cat,rows,y)
    else:dense(cat,rows,y)
''',
'semantic_rank.py': r'''"""Combine retrieval, exact lexical features, semantic embeddings and reverse ranking."""
import gc
import numpy as np
import lightgbm as lgb
from dataset import CACHE,load,seed,split,export
import rerank_plus as base
import inverse
import categories

NAMES=base.CHANNELS+('pretrained','semantic_tuned','backphrase','backsemantic')
W=base.WEIGHTS+(1.3,1.5,1.3,1.)
DEPTH=160

def extra_dense(c,ids,q,d,qt):
    dd=d[c[ids]]
    a=np.einsum('bkd,bd->bk',dd,q[ids])
    b=np.einsum('bkd,bd->bk',dd,qt[ids])
    return np.stack([a,b,a-a.max(1,keepdims=True),b-b.max(1,keepdims=True)],axis=2)

def main():
    seed()
    import time
    while not all((CACHE/(k+'.npz')).exists() for k in ('backphrase','backsemantic')):time.sleep(5)
    cat,rows,y=load();tr,va=split(y)
    base.CHANNELS=NAMES;base.WEIGHTS=W;base.DEPTH=DEPTH
    inverse.CHANNELS=NAMES
    inverse.compute()
    c,raw=base.fuse()
    cap=(c[va]==y[va,None]).any(1).mean()
    print('semantic candidate ceiling',cap,flush=True)
    export('semantic_fusion',c,cat,rows,y)
    np.save(CACHE/'sem_c.npy',c);np.save(CACHE/'sem_raw.npy',raw)
    del raw;gc.collect()
    raw=np.load(CACHE/'sem_raw.npy',mmap_mode='r')
    rev=inverse.align(c)
    np.save(CACHE/'sem_inverse.npy',rev);del rev;gc.collect()
    rev=np.load(CACHE/'sem_inverse.npy',mmap_mode='r')
    cf=categories.align(c);np.save(CACHE/'sem_categories.npy',cf);del cf;gc.collect()
    cf=np.load(CACHE/'sem_categories.npy',mmap_mode='r')
    z=np.load(CACHE/'pretrained_vectors.npz')
    q,d,qt=z['q'],z['d'],np.load(CACHE/'semantic_tuned_q.npy')
    def batch(ids):
        x=base.pair_features(c,raw,0,0,groups=ids)
        # Dense exact scores in small blocks to limit temporary storage.
        dense=np.concatenate([extra_dense(c,ids[j:j+64],q,d,qt) for j in range(0,len(ids),64)],0)
        return np.concatenate([x,rev[ids],cf[ids],dense],axis=2).astype('f')
    # Use a disk-backed feature matrix, so only selected rows are copied for fitting.
    train_file=CACHE/'semantic_features.npy'
    if train_file.exists():
        x=np.load(train_file,mmap_mode='r+')
    else:
        x=None
        for a in range(0,len(y),2048):
            b=min(a+2048,len(y));f=batch(np.arange(a,b))
            if x is None:x=np.lib.format.open_memmap(train_file,mode='w+',dtype='f',shape=(len(y),DEPTH,f.shape[2]))
            x[a:b]=f;x.flush()
            print('semantic labeled',b,flush=True)
            del f;gc.collect()
    elig=tr[(c[tr]==y[tr,None]).any(1)]
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=320,learning_rate=.045,num_leaves=31,max_depth=8,
        min_child_samples=90,max_bin=63,reg_lambda=2.,lambdarank_truncation_level=15,n_jobs=5,
        verbosity=-1,deterministic=True,force_col_wise=True,random_state=42)
    print('semantic fitting',x.shape,len(elig),flush=True)
    model.fit(x[elig].reshape(-1,x.shape[-1]),(c[elig]==y[elig,None]).ravel().astype(np.int8),
              group=[DEPTH]*len(elig),
              eval_set=[(x[va].reshape(-1,x.shape[-1]),(c[va]==y[va,None]).ravel().astype(np.int8))],
              eval_group=[[DEPTH]*len(va)],eval_at=[10],callbacks=[lgb.log_evaluation(40)])
    model.booster_.save_model(str(CACHE/'semantic_ranker.txt'))
    order=np.empty_like(c)
    for a in range(0,len(y),2048):
        b=min(a+2048,len(y))
        s=model.predict(x[a:b].reshape(-1,x.shape[-1])).reshape(b-a,DEPTH)
        order[a:b]=np.take_along_axis(c[a:b],np.argsort(-s,axis=1,kind='stable'),axis=1)
    print('semantic R10', (order[va,:10]==y[va,None]).any(1).mean(),flush=True)
    del x;gc.collect()
    for a in range(len(y),len(c),2048):
        b=min(a+2048,len(c));f=batch(np.arange(a,b))
        s=model.predict(f.reshape(-1,f.shape[-1])).reshape(b-a,DEPTH)
        order[a:b]=np.take_along_axis(c[a:b],np.argsort(-s,axis=1,kind='stable'),axis=1)
        del f;gc.collect()
        print('semantic test',b,flush=True)
    export('semantic_final',order,cat,rows,y,{'recall_at_160':float(cap)})
    np.save(CACHE/'semantic_final_order.npy',order)
if __name__=='__main__':main()
''',
'probability.py': r'''"""Calibrated pair classification and capacity-aware reranking."""
import numpy as np
import lightgbm as lgb
import gc
from dataset import CACHE,load,seed,split,export

def adjust(c,score,y,tr,va,alpha,cap,known,iterations=40,rank_order=None):
    unknown=np.r_[va,np.arange(len(y),len(c))]
    items=c[unknown]
    p=np.exp(alpha*(score[unknown]-score[unknown].max(1,keepdims=True))).astype('d')
    if rank_order is not None:
        r=np.empty(c.shape,np.int16)
        for i in unknown:
            # Align the separate ranking model to the same candidate IDs.
            a=np.argsort(c[i]);r[i,a[np.searchsorted(c[i,a],rank_order[i])]]=np.arange(c.shape[1])
        p*=((1+r[unknown])**(-.6))
    capacity=np.full(50000,cap)
    capacity[y[tr]]=known
    w=np.ones(50000)
    for _ in range(iterations):
        mat=p*w[items]
        mat/=mat.sum(1,keepdims=True).clip(1e-30)
        mass=np.bincount(items.ravel(),weights=mat.ravel(),minlength=50000)
        w*=np.minimum(1,capacity/mass.clip(1e-30))
    res=c.copy()
    res[unknown]=np.take_along_axis(items,np.argsort(-(p*w[items]),axis=1,kind='stable'),axis=1)
    return res

def main():
    seed()
    cat,rows,y=load();tr,va=split(y)
    c=np.load(CACHE/'sem_c.npy')
    raw=np.load(CACHE/'sem_raw.npy',mmap_mode='r')
    inv=np.load(CACHE/'sem_inverse.npy',mmap_mode='r')
    categories=np.load(CACHE/'sem_categories.npy',mmap_mode='r')
    # Complement the calibrated raw features with local semantic cosine scores.
    z=np.load(CACHE/'pretrained_vectors.npz');q,d=z['q'],z['d']
    qt=np.load(CACHE/'semantic_tuned_q.npy')
    def feat(ids):
        sv=[]
        for j in range(0,len(ids),32):
            ii=ids[j:j+32];dv=d[c[ii]]
            sv.append(np.stack([np.einsum('bkd,bd->bk',dv,q[ii]),np.einsum('bkd,bd->bk',dv,qt[ii])],2))
        s=np.concatenate(sv)
        return np.concatenate([raw[ids],inv[ids],categories[ids],s],2)
    x=feat(tr)
    model=lgb.LGBMClassifier(objective='binary',n_estimators=300,learning_rate=.055,num_leaves=31,max_depth=7,
        min_child_samples=100,max_bin=63,reg_lambda=3.,n_jobs=5,verbosity=-1,deterministic=True,force_col_wise=True,random_state=42)
    print('prob fit',x.shape,flush=True)
    model.fit(x.reshape(-1,x.shape[-1]),(c[tr]==y[tr,None]).ravel().astype(np.int8))
    model.booster_.save_model(str(CACHE/'probability_model.txt'))
    del x;gc.collect()
    score=np.empty(c.shape,'f')
    for a in range(0,len(c),1024):
        b=min(a+1024,len(c));f=feat(np.arange(a,b))
        score[a:b]=model.predict(f.reshape(-1,f.shape[-1]),raw_score=True).reshape(b-a,-1)
    np.save(CACHE/'probability_scores.npy',score)
    out=np.take_along_axis(c,np.argsort(-score,axis=1),axis=1)
    export('probability',out,cat,rows,y)
    select(cat,rows,y,tr,va,c,score)

def select(cat,rows,y,tr,va,c,score):
    baseline=np.load(CACHE/'semantic_final_order.npy')
    best=(-1,None,None)
    for blend in (False,True):
        for alpha in (.35,.65,1.0):
            for cap in (1.,1.5):
                for known in (.01,.03,.10,.25):
                    pred=adjust(c,score,y,tr,va,alpha,cap,known,35,baseline if blend else None)
                    hit=(pred[va,:10]==y[va,None]).any(1).mean()
                    print('probability capacity',blend,alpha,cap,known,round(hit,6),flush=True)
                    if hit>best[0]:best=(hit,(blend,alpha,cap,known),pred)
    hit,(blend,alpha,cap,known),pred=best
    print('selected',best[:2],flush=True)
    export('probability_competition',pred,cat,rows,y,{'blend':blend,'alpha':alpha,'capacity':cap,'known_capacity':known})
    np.save(CACHE/'probability_competition_order.npy',pred)
if __name__=='__main__':main()
''',
'transductive.py': r'''"""Soft product competition with an explicit, empirical uniqueness prior.

All catalog items stay eligible. The observed training pairs establish an
item-frequency prior, not a guarantee about the unknown instances.
"""
import numpy as np
from dataset import CACHE, load, seed, split, export

def adjust(order,y,tr,va,alpha,cap,known_cap,iterations=50):
    unknown=np.r_[va,np.arange(len(y),len(order))]
    c=order[unknown]
    flat=c.ravel()
    # A tempered rank distribution assigns mass to every candidate.
    p=(1+np.arange(c.shape[1],dtype=np.float64))**(-alpha)
    capacity=np.full(50000,cap)
    capacity[y[tr]]=known_cap
    w=np.ones(50000,dtype='d')
    for _ in range(iterations):
        mat=p*w[c]
        mat/=np.maximum(mat.sum(1,keepdims=True),1e-30)
        mass=np.bincount(flat,weights=mat.ravel(),minlength=50000)
        factor=np.minimum(1,capacity/np.maximum(mass,1e-30))
        w*=factor
    score=p*w[c]
    out=order.copy()
    out[unknown]=np.take_along_axis(c,np.argsort(-score,axis=1,kind='stable'),axis=1)
    return out

def main():
    seed()
    catalog,rows,y=load();tr,va=split(y)
    import sys
    key=sys.argv[1] if len(sys.argv)>1 else 'enhanced'
    order=np.load(CACHE/(key+'_order.npy'))
    for alpha in (.8,1.2,1.8,2.5,4):
        for cap in (1.,1.5,2.):
            for known in (.08,.25,.6):
                pred=adjust(order,y,tr,va,alpha,cap,known,30)
                hits=(pred[va,:10]==y[va,None]).any(1).mean()
                print(key,alpha,cap,known,round(hits,6),flush=True)
    if len(sys.argv)>4:
        alpha,cap,known=map(float,sys.argv[2:5])
        pred=adjust(order,y,tr,va,alpha,cap,known,30)
        export('competition_'+key,pred,catalog,rows,y,{'alpha':alpha,'capacity':cap,'known_capacity':known})
        np.save(CACHE/('competition_'+key+'_order.npy'),pred)
if __name__=='__main__':main()
''',
'assignment_variant.py': r'''"""Optional bipartite matching prior; final predictions still allow every item."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from dataset import CACHE,load,seed,split,export

def main():
 seed();cat,rows,y=load();tr,va=split(y);u=np.r_[va,np.arange(len(y),len(rows))]
 c=np.load(CACHE/'sem_c.npy');s=np.load(CACHE/'probability_scores.npy')
 items=c[u];score=s[u].astype('d');known=np.zeros(50000,bool);known[y[tr]]=True
 for penalty in [3.,6.]:
    v=score-penalty*known[items]
    cost=(v.max(1,keepdims=True)-v+1e-4)
    matrix=csr_matrix((cost.ravel(),items.ravel(),np.arange(0,items.size+1,items.shape[1])),shape=(len(u),50000))
    ii,jj=min_weight_full_bipartite_matching(matrix)
    owner=np.full(50000,-1);owner[jj]=ii
    print('matching',penalty,(jj[:len(va)]==y[va]).mean(),flush=True)
    for other in [1.,2.,3.,4.,6.]:
        own=owner[items]
        a=v-other*((own>=0)&(own!=np.arange(len(u))[:,None]))
        # Ensure each row's assigned candidate receives priority.
        a+=other*(own==np.arange(len(u))[:,None])
        out=np.take_along_axis(items,np.argsort(-a,axis=1,kind='stable'),axis=1)
        h=(out[:len(va),:10]==y[va,None]).any(1).mean()
        print('matching',penalty,other,h,flush=True)
        if 'best' not in locals() or h>best[0]:best=(h,penalty,other,out)
 h,penalty,other,out=best
 pred=c.copy();pred[u]=out
 export('assignment_variant',pred,cat,rows,y,{'known_penalty':penalty,'competition_penalty':other})
 np.save(CACHE/'assignment_variant_order.npy',pred)

if __name__=='__main__':main()
''',
'combine_final.py': r'''"""Evaluate probability, ranking and rank-calibrated candidate combinations."""
import numpy as np
from dataset import CACHE,load,seed,split,export
from transductive import adjust

def blend(a,b,base,weight=.5):
    # Both ranked inputs consist of permutations of the same union.
    out=base.copy()
    for i in range(len(base)):
        s=np.argsort(base[i]);sorted_ids=base[i,s]
        score=np.zeros(base.shape[1],np.float32)
        score[s[np.searchsorted(sorted_ids,a[i])]]+=(1-weight)/(6+np.arange(base.shape[1]))
        score[s[np.searchsorted(sorted_ids,b[i])]]+=weight/(6+np.arange(base.shape[1]))
        out[i]=base[i,np.argsort(-score,kind='stable')]
    return out

def main():
    seed();cat,rows,y=load();tr,va=split(y)
    raw=np.load(CACHE/'semantic_final_order.npy')
    base=np.load(CACHE/'sem_c.npy')
    rank_best=(-1,None,None)
    for alpha in (.55,.8,1.2):
        for cap in (1.,1.4):
            for known in (.01,.05,.1):
                p=adjust(raw,y,tr,va,alpha,cap,known,30)
                h=(p[va,:10]==y[va,None]).any(1).mean()
                print('rank competition',alpha,cap,known,h,flush=True)
                if h>rank_best[0]:rank_best=(h,(alpha,cap,known),p)
    print('best rank capacity',rank_best[:2],flush=True)
    p=rank_best[2]
    export('semantic_competition',p,cat,rows,y,{'alpha':rank_best[1][0],'cap':rank_best[1][1],'known':rank_best[1][2]})
    np.save(CACHE/'semantic_competition_order.npy',p)
    prob=np.load(CACHE/'probability_competition_order.npy')
    best=(-1,None,None)
    for w in (.25,.5,.75):
        # Training rows have no role in evaluation, but need common permutations.
        prob[tr]=base[tr];p[tr]=base[tr]
        out=blend(p,prob,base,w)
        h=(out[va,:10]==y[va,None]).any(1).mean()
        print('ensemble',w,h,flush=True)
        if h>best[0]:best=(h,w,out)
    export('calibrated_ensemble',best[2],cat,rows,y,{'weight_probability':best[1]})
    np.save(CACHE/'calibrated_ensemble_order.npy',best[2])
if __name__=='__main__':main()
''',
'audit_enhanced.py': r'''"""Validate every generated CSV, and record the final comparison."""
import csv
import hashlib
import json
from dataset import load,split,RESULTS,STUDENT
import numpy as np

def main():
    catalog,rows,y=load()
    _,v=split(y)
    ids={p['item_id'] for p in catalog}
    expected=[r['query_id'] for r in rows[len(y):]]
    summary={}
    for folder in sorted(RESULTS.iterdir()):
        path=folder/(STUDENT+'_final.csv')
        if not path.is_file():continue
        with path.open(encoding='utf-8',newline='') as f:
            reader=csv.reader(f)
            assert next(reader)==['query_id',*[f'item_id_{i}' for i in range(1,11)]]
            for q,row in zip(expected,reader,strict=True):
                assert row[0]==q and len(row)==11 and len(set(row[1:]))==10 and set(row[1:])<=ids
        hit=(np.load(folder/'validation.npy')==y[v,None]).any(1)
        metrics=json.loads((folder/'metrics.json').read_text())
        assert metrics['recall']['10']==hit.mean()
        summary[folder.name]={'recall':metrics['recall'],'extra':metrics['extra'],'hits':int(hit.sum()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    assert 'calibrated_ensemble' in summary and 'semantic_final' in summary
    (RESULTS/'enhanced_audit.json').write_text(json.dumps({'test_queries':len(expected),'validation_queries':len(v),'methods':summary},indent=2))
    print('Validated',len(summary),'prediction files')
    for name,row in sorted(summary.items(),key=lambda x:x[1]['recall']['10'],reverse=True):
        print(name,row['hits'],row['recall']['10'])
if __name__=='__main__':main()
''',
'requirements-enhanced.txt': r'''-r requirements.txt
onnxruntime==1.23.2
tokenizers==0.22.1
''',
'run_enhanced.sh': r'''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Run in a clean clone with an original project_release.zip.
bash run.sh "${1:-project_release.zip}"
export OPENBLAS_NUM_THREADS=2
OPENBLAS_NUM_THREADS=4 python metric.py
python review_channels.py
python phrase_features.py
python rerank_plus.py
python categories.py
python pretrained.py
sha256sum -c <<'HASHES'
ad079b2f50c403660a89403f9bc736fbcf1e48383ae215f2cdd2251e9f2388fb  cache/minilm/model_vnni.onnx
5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b  cache/minilm/tokenizer.json
HASHES
OPENBLAS_NUM_THREADS=4 python semantic_tune.py
python backward.py phrase
OPENBLAS_NUM_THREADS=4 python backward.py dense
python semantic_rank.py
python probability.py
OPENBLAS_NUM_THREADS=1 python assignment_variant.py
OPENBLAS_NUM_THREADS=1 python combine_final.py
python audit_enhanced.py
''',
'ENHANCED.md': r'''# Enhanced DATA304 pipeline

Student 2022320074, Kaggle team korea-dt-70.

**Selected submission:** results/calibrated_ensemble/2022320074_final.csv (local validation R@10 0.7136666667, 2,141 of 3,000).
**No-uniqueness-prior alternative:** results/semantic_final/2022320074_final.csv (0.6293333333).

The final model includes a soft product-capacity prior inferred from the distinct training product IDs. It does not assume any test labels are known, forbid any catalog ID, or force an exclusive final assignment. If the competition does not support that empirical assumption, use the unrestricted alternative. The validation set was reused for parameter selection, so these estimates are development results; Kaggle scores are separate.

## Reproduce

Use a clean clone, Linux x86-64, Python 3.12 and the original course release ZIP described in README.md. The measured run used CPU with AVX-512 VNNI; the ONNX quantized checkpoint is revision-pinned and verified by SHA-256. Allow at least 12 GB RAM and 20 GB free disk.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-enhanced.txt
bash run_enhanced.sh ../project_release.zip
```

Use a fresh clone or remove backed-up intermediate caches before a fresh reproduction. The script will download only the published quantized model and tokenizer (no review text leaves the machine). The upstream model card describes training on MS MARCO passage pairs:
https://huggingface.co/sentence-transformers/msmarco-MiniLM-L6-cos-v5
Revision 14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3. No Amazon-specific fine-tuning or additional dataset is used. No LLM calls are made.

## Experimental comparison on identical validation indices

| Method | Recall@10 |
|---|---:|
| Original BM25 | .2190 |
| Original dense LSA | .3143 |
| Listwise fine-tuned LSA | .3873 |
| Original hybrid ranker | .6070 |
| Review-aware ranker, 150 candidates | .6190 |
| Cross-fitted neural metric | .1780 |
| Pretrained MiniLM cosine | .1873 |
| Adapted MiniLM | .2180 |
| Reverse phrase retrieval | .5420 |
| Semantic 160-candidate LambdaRank | .6293 |
| Pair classification | .6217 |
| Assignment ablation | .6940 |
| Rank-capacity adjustment | .7100 |
| Probability-capacity adjustment | .7123 |
| Selected calibrated ensemble | **.7137** |

## Files

- metric.py: dual residual towers, hard negatives, auxiliary category loss, cross-fitting
- review_channels.py / phrase_features.py: per-review lexical evidence and character retrieval
- categories.py: cross-fitted, separate review/catalog category prototypes
- pretrained.py / semantic_tune.py: local quantized semantic encoder and cross-fitted query adaptation
- backward.py / inverse.py: document-to-query search and inverse rank calibration
- rerank_plus.py / semantic_rank.py: expanded candidate sets and supervised reranking
- probability.py / transductive.py / combine_final.py: pair classification and soft competition across supplied queries
- assignment_variant.py: global assignment comparison
- audit_enhanced.py: validates each CSV and records metrics and hashes

The final 19,858-row CSV contains exactly ten unique catalog item IDs per query, in release order. All data and caches remain local. The 26 prediction files passed the output audit. Results are reproducible from the pinned code and release, subject to CPU floating-point and ONNX runtime differences.
''',
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-only", action="store_true", help="write the bundled source files")
    parser.parse_args()
    folder = Path(__file__).resolve().parent
    for name, source in FILES.items():
        target = folder / name
        if target.exists() and target.read_text(encoding="utf-8") != source:
            raise SystemExit(f"Existing {name} differs; preserve it and use a clean clone.")
        target.write_text(source, encoding="utf-8")
    print("Extracted", len(FILES), "source files. Follow ENHANCED.md.")

if __name__ == "__main__":
    main()
