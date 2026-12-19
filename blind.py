"""Out-of-product evaluation: five query reviews. Exclude only the held-out reviews from the auxiliary index."""
from layout import *
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
P=Path('blind');P.mkdir(exist_ok=True)
cat,tr,te,y=load()
ft,rt,vt=split()
def words(s):
    tokens=re.findall(r'[a-z0-9]+',clean(s).lower())
    return [t[:-1] if len(t)>4 and t.endswith('s') and not t.endswith(('ss','us','is')) else t for t in tokens if len(t)>1 and t not in ENGLISH_STOP_WORDS]
def sentences():
    for d in cat:yield ' '.join(d[k] or '' for k in ('title','features','description','store'))
def topq(key,q,d,k,exclude=None):
    ids=[];scores=[]
    DT=d.T.tocsr()
    for sl in chunk(range(len(vt)),80):
        e=(q[sl]@DT).toarray()
        if exclude is not None:e[:,exclude]=-1
        a=np.argpartition(-e,k-1,axis=1)[:,:k]
        b=np.take_along_axis(e,a,axis=1)
        p=np.lexsort((a,-b),axis=1)
        ids.append(np.take_along_axis(a,p,axis=1))
        scores.append(np.take_along_axis(b,p,axis=1))
    writearr(P/(key+'.npy'),np.vstack(ids).astype('i'))
    writearr(P/(key+'_s.npy'),np.vstack(scores))
    log('created',key)
for f in ['single.npy','group.npy','doc.npy','joint.pt']:
    if not (P/f).is_symlink(): (P/f).symlink_to(Path('../split')/f)
R=sp.load_npz('lex/full.npz')
q=R[vt]
sp.save_npz(P/'q.npz',q,compressed=False)
topq('word',q,sp.load_npz('lex/doc.npz'),192)
topq('rev',q,R,100,vt)
cv=CountVectorizer(analyzer=words,min_df=1,max_df=.4,dtype=np.float32)
cv.fit(sentences())
bm=cv.transform([' '.join(r['text'] for r in tr[i]['reviews']) for i in vt])
bm.data[:]=1
sp.save_npz(P/'bmq.npz',bm,compressed=False)
topq('bm',bm,sp.load_npz('lex/bmd.npz'),100)
log('BLIND_INDEX_READY')
