"""Lexical evidence that distinguishes near alternatives within a 160-item candidate set."""
from layout import *
import ctypes,subprocess
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
cat,tr,te,y=load()
seq=tr+te
d=Path('v2');d.mkdir(exist_ok=True)
subprocess.run(['g++','-O3','-fopenmp','-std=c++17','-shared','-fPIC','v2_salience.cpp','-o','v2/salient.so'],check=True)
match=ctypes.CDLL(str((d/'salient.so').resolve())).salient
match.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*9
match.restype=None
def words(s):
    w=[v for v in re.findall('[a-z0-9]+',clean(s).lower()) if (len(v)>1 or v.isdigit()) and v not in ENGLISH_STOP_WORDS]
    w=[v[:-1] if len(v)>4 and v[-1]=='s' and not v.endswith(('ss','us','is')) else v for v in w]
    return w+['~'.join(z) for z in zip(w,w[1:])]
def doc(f):return [' '.join(ci[k] or '' for k in f) for ci in cat]
cv=CountVectorizer(analyzer=words,binary=True,dtype=np.float32)
full=cv.fit_transform(doc(('title','store','description','features')))
title=cv.transform(doc(('title','store')))
df=np.bincount(full.indices,minlength=full.shape[1])
idf=(np.log((50001)/(df+1))+1).astype('f')
S=cv.transform(r['text'] for q in seq for r in q['reviews'])
log('word index',full.shape,S.shape)
def salient(Q,D,ids,nr):
    ids=np.ascontiguousarray(ids,dtype='i')
    assert ids.min()>=-1 and ids.max()<D.shape[0] and Q.shape[0]==len(ids)*nr
    assert Q.shape[1]==D.shape[1]==len(idf)
    for x in (Q,D):
        assert x.indptr.dtype==x.indices.dtype==np.int32
    out=np.zeros((*ids.shape,14),'f')
    match(*ids.shape,len(idf),nr,*[a.ctypes.data for a in (Q.indptr,Q.indices,Q.data,D.indptr,D.indices,D.data,ids,idf,out)])
    return out
def save(part):
    I,J,A,B,active=layout(part)
    c=np.load(Path(part)/'candidates.npy')
    I=I[:len(c)];A=A[:len(c)]
    slots=A[:,A[0]>=0];ds=B[:,B[0]>=0]
    Q=S[(I[:,None]*5+slots).ravel()]
    D=sum(S[J*5+r] for r in ds.T).tocsr()
    inv=np.full(len(cat),-1,dtype='i');inv[y[active]]=np.flatnonzero(active)
    result=np.concatenate([salient(Q,G,v,slots.shape[1]) for G,v in [(title,c),(full,c),(D,inv[c])]],2)
    assert np.isfinite(result).all()
    writearr(d/(part+'_words.npy'),result)
    log('salience features',part,result.shape)
for name in sys.argv[1:]:save(name)
