from layout import *
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
import scipy.sparse as sp
cat,tr,te,y=load()
I,_,A,B,active=layout()
queries,anchors,complete=build_lex_data(tr,te)
L=Path('lex');L.mkdir(exist_ok=True)
def words(s):
    tokens=re.findall(r'[a-z0-9]+',clean(s).lower())
    return [t[:-1] if len(t)>4 and t.endswith('s') and not t.endswith(('ss','us','is')) else t for t in tokens if len(t)>1 and t not in ENGLISH_STOP_WORDS]
def expand(a):return a+[p+' '+q for p,q in zip(a,a[1:])]
def docs(fields):
    for d in cat:
        yield sum((expand(words(d[k]))*w for k,w in fields),[])
def qlines(groups):
    for g in groups:
        yield sum((expand(words(r['text'])) for r in g),[])
def norm(X,idf,sub=True):
    X=X.tocsr(copy=True)
    if sub:X.data=1+np.log(X.data)
    X.data*=idf[X.indices]
    return normalize(X,copy=False)
def top(v,k):
    idx=np.argpartition(-v,k-1,axis=1)[:,:k]
    s=np.take_along_axis(v,idx,axis=1)
    perm=np.lexsort((idx,-s),axis=1)
    return np.take_along_axis(idx,perm,axis=1).astype('i'),np.take_along_axis(s,perm,axis=1)
def batch_top(q,d,k,name,mask=None):
    ix=[];va=[];dt=d.T.tocsr()
    for sl in chunk(range(q.shape[0]),96):
        s=(q[sl]@dt).toarray()
        if mask is not None:s[:,~mask]=0
        i,v=top(s,k);ix.append(i);va.append(v)
    ids=np.vstack(ix);scores=np.vstack(va)
    writearr(L/(name+'.npy'),ids);writearr(L/(name+'_s.npy'),scores)
    log('top',name,ids.shape)
    return ids
def save(key,x):
    sp.save_npz(L/(key+'.npz'),x,compressed=False)
field=[('title',3),('store',2),('features',1),('description',1)]
cv=CountVectorizer(analyzer=lambda v:v,min_df=1,max_df=.20,dtype=np.float32)
D=cv.fit_transform(docs(field))
N=len(cat)
df=np.bincount(D.indices,minlength=D.shape[1])
idf=(np.log((N+1)/(df+1))+1).astype('f')
log('vocabulary',D.shape,D.nnz)
X=norm(D,idf)
save('doc',X)
Q=cv.transform(qlines(queries))
T=norm(Q,idf)
save('q',T)
a=batch_top(T,X,192,'word')
log('development',recall(a[:4200],y[I[:4200]]))
title=norm(cv.transform(docs(field[:2])),idf)
store=norm(cv.transform(docs([('store',1)])),idf)
save('title',title);save('store',store)
del title,store,X
log('field features ready')
R=cv.transform(qlines(anchors));R=norm(R,idf)
F=cv.transform(qlines(complete));F=norm(F,idf)
save('anchor',R);save('full',F)
batch_top(T[:6000],R,100,'rev_dev',active)
batch_top(T[6000:],F,100,'rev_test')
log('review search complete')
del F,R,Q,T,D,cv,df,idf
import gc; gc.collect()
def unigram(s):return words(s)
def catalogbase():
    for d in cat:yield ' '.join(d[k] or '' for k in ('title','features','description','store'))
bm=CountVectorizer(analyzer=unigram,min_df=1,max_df=.4,dtype=np.float32)
D=bm.fit_transform(catalogbase())
df=np.bincount(D.indices,minlength=D.shape[1])
idf=np.log((N+1)/(df+.5)).astype('f')
length=D.sum(1).A1
D.data=2.2*D.data/(D.data+np.repeat(1.2*(.25+.75*length/length.mean()),np.diff(D.indptr)))
D.data*=idf[D.indices]
Q=bm.transform([' '.join(r['text'] for r in g) for g in queries])
Q.data[:]=1
save('bmd',D);save('bmq',Q)
b=batch_top(Q,D,100,'bm')
log('BM25 development',recall(b[:4200],y[I[:4200]]))
log('LEX_DONE')
