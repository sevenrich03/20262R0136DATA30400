from common import *
def layout(part='split'):
    ft,rt,vt=split()
    val=np.r_[rt,vt] if part=='split' else np.empty(0,dtype=int)
    I=np.r_[val,np.arange(20000,39858)]
    J=np.arange(20000)
    A=np.tile(np.arange(5),(len(I),1))
    B=np.tile(np.arange(5),(len(J),1))
    active=np.ones(len(J),bool)
    if part in ['folda','foldb']:
        val=np.array_split(ft,2)[int(part=='foldb')]
        I=val.copy();A=np.tile(np.arange(5),(len(I),1))
    if part=='blind':
        I=vt.copy();A=np.tile(np.arange(5),(len(I),1))
        active[vt]=False
    if len(val):
        p=rvperm()
        A[:len(val),:3]=p[val,:3];A[:len(val),3:]=-1
        B[:,:2]=p[:20000,3:];B[:,2:]=-1
        active[val[::2]]=False
    return I,J,A,B,active
def build_lex_data(tr,te):
    I,J,A,B,active=layout()
    Q=tr+te
    def combine(i,slots):
        return [Q[i]['reviews'][int(j)] for j in slots if j>=0]
    return [combine(i,a) for i,a in zip(I,A)], [combine(i,b) for i,b in zip(J,B)], [r['reviews'] for r in tr]
def chunk(rows,n=128):
    for i in range(0,len(rows),n):yield slice(i,min(len(rows),i+n))
def getlex(part,key):
    if part in ('blind','folda','foldb'):return np.load(part+'/'+key+".npy")
    v=np.load('lex/'+key+'.npy',mmap_mode='r')
    return v if part=='split' else v[6000:]
