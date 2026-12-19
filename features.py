from layout import *
import subprocess,ctypes
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
part=sys.argv[1];P=Path(part);full=part in ('blind','full')
cat,tr,te,y=load()
I,J,A,B,active=layout(part)
C=np.load(P/'candidates.npy')
n,k=C.shape;I=I[:n];A=A[:n]
a0=6000 if part=="full" else 0
qs=slice(a0,a0+n)
subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-fopenmp','overlap.cpp','-o',str(P/'overlap.so')],check=True)
over=ctypes.CDLL(str((P/'overlap.so').resolve())).overlap
over.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*8
over.restype=None
def csr(x):
    x=sp.csr_matrix(x,dtype=np.float32);x.sort_indices()
    assert x.indices.dtype==np.int32 and x.indptr.dtype==np.int32
    return x
def pairs(a,b,idx=C):
    a,b=csr(a),csr(b)
    assert len(idx)==a.shape[0] and idx.min()>=-1 and idx.max()<b.shape[0] and a.shape[1]==b.shape[1]
    idx=np.ascontiguousarray(idx,dtype='i')
    m=np.zeros((*idx.shape,6),'f')
    over(*idx.shape,*[x.ctypes.data for x in [a.indptr,a.indices,a.data,b.indptr,b.indices,b.data,idx,m]])
    return m
def sparse(key):
    if part in ("blind","folda","foldb") and key in ["q","bmq"]:return sp.load_npz(part+"/"+key+".npz")
    return sp.load_npz('lex/'+key+'.npz')
def rst(x):
    return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),.00001)
columns=[]
def add(*arrays):
    for m in arrays:
        if m.ndim==3:
            columns.extend([m[:,:,d] for d in range(m.shape[2])])
        else:
            assert m.shape==C.shape,m.shape
            columns.append(m.astype('f',copy=False))
def aux(x):
    add(x,rst(x),x-np.partition(x,-10,axis=1)[:,[-10]],x-x.max(1,keepdims=True))
base=np.load(P/'basic.npy');add(base)
for j in [7,11,15,16,17,18,19]:add(rst(base[:,:,j]))
Q=sparse('q')[qs]
for name in ['doc','title','store']:
    a=pairs(Q,sparse(name))
    add(a[:,:,1:]);aux(a[:,:,0]);log('lex',name)
bm=pairs(sparse('bmq')[qs],sparse('bmd'))
aux(bm[:,:,0]);add(bm[:,:,1:4])
inv=np.full(len(cat),-1,np.int32)
inv[y[active]]=np.where(active)[0]
ix=inv[C]
valid=ix>=0
xl=pairs(Q,sparse('full' if full else 'anchor'),ix)
add(xl,valid)
rtt=np.load(P/'rev_s.npy') if part in ('blind','folda','foldb') else np.load('lex/rev_'+('test' if full else 'dev')+'_s.npy')
rval=xl[:,:,0]
add((rval-rtt[:,0:1])*valid,(rval-rtt[:,5:6])*valid,(rval-rtt[:,19:20])*valid,valid*rval/np.maximum(.0001,rtt[:,0:1]))
del Q
log('review similarities')
rows=tr+te
def stats(ids,slots):
    ts=[];vs=[];ln=[];star=[];hv=[]
    for i,sel in zip(ids,slots):
        g=[rows[i]['reviews'][j] for j in sel if j>=0]
        ts.append([float(r['timestamp'])/86400000 for r in g])
        vs.append([float(r.get('verified_purchase') or 0) for r in g])
        ln.append([len(r.get('text') or '') for r in g])
        star.append([float(r.get('rating') or 0) for r in g])
        hv.append([float(r.get('helpful_vote') or 0) for r in g])
    return [np.array(x,'f') for x in [ts,vs,ln,star,hv]]
st1,st2=stats(I,A),stats(J,B)
for j,(a,b) in enumerate(zip(st1,st2)):
    add(np.abs(a.mean(1)[:,None]-b.mean(1)[ix])*valid)
    if not j:
        s,t=a.std(1)[:,None],b.std(1)[ix]
        add(valid*np.abs(a.mean(1)[:,None]-b.mean(1)[ix])/(s+t+90))
        add(valid*np.maximum(0,np.maximum(a.min(1)[:,None]-b.max(1)[ix],b.min(1)[ix]-a.max(1)[:,None]))/(s+t+90))
for field in ['title','store','description','features']:
    size=np.array([len(str(d[field] or '')) for d in cat],'f')
    add(np.log1p(size[C]))
# Match variant numbers, standardized measurements and alphanumeric model codes.
attribute=re.compile(r'\b(?:[a-z]*\d[a-z0-9_-]*(?:[.]\d+)?(?:\s?(?:gb|tb|mb|mah|inch(?:es)?|mm|cm|ft|lb|oz|ml|hz|khz|watts?|v|volts?|lbs|kg|pack|ct|pcs|xl))?|xs|xl|xxl|small|medium|large|red|green|black|white|gold|pink|blue|purple|brown|yellow|grey|gray|silver|orange|beige)\b',re.I)
def attrs(s):
    s=clean(s).lower()
    return [re.sub(r'\s+','',v).replace('grey','gray').replace('inches','inch') for v in attribute.findall(s)]
vc=CountVectorizer(analyzer=attrs,binary=True,dtype=np.float32)
dattr=vc.fit_transform([' '.join([c['title'] or '',c['features'] or '']) for c in cat])
qattr=vc.transform([' '.join(rows[i]['reviews'][j]['text'] for j in g if j>=0) for i,g in zip(I,A)])
idf=(np.log((50001)/(np.bincount(dattr.indices,minlength=dattr.shape[1])+1))+1).astype('f')
for a in [qattr,dattr]:
    a.data*=idf[a.indices]
    normalize(a,copy=False)
att=pairs(qattr,dattr)
add(att,rst(att[:,:,0]))
X=np.stack(columns,axis=2).astype('f')
assert np.isfinite(X).all()
writearr(P/'features.npy',X)
log('FEATURES_READY',X.shape)
