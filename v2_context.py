"""Category and date compatibility inferred strictly from each training partition."""
from layout import *
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
cat,tr,te,y=load()
seed_cuda()
ft,dev,val=split()
device='cuda'
def ts(x):return torch.as_tensor(x,device=device)
def fp(x):return ts(np.array(x,np.float32))
def unit(x):return F.normalize(x.float(),dim=-1)
all_rows=tr+te
dates=np.array([[r['timestamp']/86400000 for r in q['reviews']] for q in all_rows],np.float32)
rates=np.array([[r['rating'] for r in q['reviews']] for q in all_rows],np.float32)
lengths=np.array([[np.log1p(len(r['text'])) for r in q['reviews']] for q in all_rows],np.float32)
votes=np.array([[np.log1p(r['helpful_vote'] or 0) for r in q['reviews']] for q in all_rows],np.float32)
verified=np.array([[float(r.get('verified_purchase') or 0) for r in q['reviews']] for q in all_rows],np.float32)
catids=LabelEncoder().fit_transform([str(t['category_path']) for t in tr])
assert len(np.unique(catids))==500
def make(part):
    I,J,A,B,active=layout(part)
    P=Path(part);dest=Path('v2')/(part+'_context.npy')
    C=np.load(P/'candidates.npy')
    n=len(C);I=I[:n];A=A[:n]
    if part=='full':fit=J
    elif part in ('split','blind'):fit=ft
    else:fit=np.setdiff1d(J,I)
    assert not np.intersect1d(I,fit).size
    qcol=A[:,A[0]>=0]
    dcol=B[:,B[0]>=0]
    ida=(I[:,None],qcol);idb=(J[:,None],dcol)
    ref_map=np.zeros(50000,int)-1
    ref_map[y[active]]=np.flatnonzero(active)
    ref=ref_map[C];known=ref>=0
    refidx=np.maximum(0,ref)
    # Category distributions from training labels. Neighbors do not vote for themselves.
    docs=unit(fp(np.load(P/'doc.npy')))
    single=np.load(P/'single.npy',mmap_mode='r').reshape(-1,5,768)
    reviews=unit(fp(single[fit].mean(1,dtype='f')))
    q0=fp(np.load(P/'group.npy',mmap_mode='r')[I] if part in ('full','blind') else np.load(P/'q3.npy'))
    qs=unit(fp(single[ida].mean(1,dtype='f')))
    q=unit(.68*q0+.32*qs)
    true_y=ts(y[fit].astype('int64'))
    keys=docs[true_y]
    l=ts(catids[fit].astype('int64'))
    labels=F.one_hot(l,num_classes=500).float()
    support=ts(np.column_stack([dates[fit].mean(1),dates[fit].std(1),rates[fit].mean(1),votes[fit].mean(1),lengths[fit].mean(1)]).astype('f'))
    def dist(u,isdoc=False):
        out=[];mom=[]
        for sl in chunk(range(len(u)),384):
            v=u[sl]
            if isdoc:
                s=(v@keys.T)*.65+(v@reviews.T)*.35
                coords=torch.arange(sl.start,sl.stop,device=device)
                s.masked_fill_(coords[:,None]==true_y[None,:],-5.)
            else:s=(v@keys.T)*.48+(v@reviews.T)*.52
            values,idx=s.topk(96)
            p=F.softmax(values*39,dim=-1)
            z=torch.zeros((len(v),500),device=device)
            z.scatter_add_(1,l[idx],p)
            out.append(z)
            wt=F.softmax(values*32,dim=-1)
            mom.append((support[idx]*wt[:,:,None]).sum(1))
        return torch.cat(out),torch.cat(mom)
    cd,dt=dist(docs,True)
    cq,qt=dist(q)
    log('category scores',part,len(fit))
    columns=[]
    def add(*v):
        for a in v:
            if torch.is_tensor(a):a=a.cpu().numpy()
            assert a.shape==C.shape
            columns.append(a.astype('f',copy=False))
    mix=[]
    for sl in chunk(range(n),96):
        a=cq[sl];b=cd[ts(C[sl]).long()]
        qa=a[:,None,:]
        prob=(qa*b).sum(-1)
        coeff=(qa.sqrt()*b.sqrt()).sum(-1)
        cos=(unit(qa)*unit(b)).sum(-1)
        best=a.gather(1,b.argmax(2))
        rev=b.gather(2,a.argmax(1)[:,None,None].expand(-1,C.shape[1],1)).squeeze(-1)
        mx=b.amax(2)
        mix.append(torch.stack((prob,cos,coeff,best,rev,mx),-1).cpu().numpy())
    add(*np.stack(mix,0).reshape(n,C.shape[1],6).transpose(2,0,1) if n%96==0 else np.vstack(mix).transpose(2,0,1))
    aq=cq.cpu().numpy()
    kud=aq[np.arange(n)[:,None],catids[refidx]]
    add(known*kud,known*kud/np.maximum(aq.max(axis=1,keepdims=True),.001))
    d=dt.cpu().numpy()[C];qq=qt.cpu().numpy()
    qd=dates[ida];rd=dates[idb]
    for j,m in enumerate([qd.mean(1),qd.std(1),rates[ida].mean(1),votes[ida].mean(1),lengths[ida].mean(1)]):
        add(np.abs(d[:,:,j]-m[:,None]),np.abs(d[:,:,j]-qq[:,None,j]))
    add(d[:,:,0]-qd.mean(1)[:,None],d[:,:,1],np.abs(d[:,:,0]-qd.mean(1)[:,None])/(qd.std(1)[:,None]+d[:,:,1]+35))
    # Support is measured separately for the example and the disjoint reference reviews.
    for m in [dates,rates,votes,lengths,verified]:
        u=m[ida];v=m[idb]
        a=u.mean(1)[:,None];b=v.mean(1)[refidx]
        s=u.std(1)[:,None];t=v.std(1)[refidx]
        delta=a-b
        add(known*np.abs(delta)/(s+t+(15 if m is dates else .3)),known*(s-t),known*(a+b))
        if m is dates:
            add(known*np.log((s+30)/(t+30)),known*delta,
                known*np.minimum(np.abs(delta)/(s+20),np.abs(delta)/(t+20)),
                known*np.log1p(np.abs(delta)),known*np.abs(np.log((s+60)/(t+60))))
            for k in [0,1]:
                f=np.min if k==0 else np.max
                add(known*np.abs(f(u,1)[:,None]-f(v,1)[refidx])/(s+t+45))
            sims=[]
            for sl in chunk(range(n),180):
                g=np.abs(u[sl,None,:,None]-v[refidx[sl]][:,:,None,:])
                f=np.log1p(g)
                h=(s[sl]+t[sl]+45)
                sims.append(np.stack((f.mean((2,3)), f.min((2,3)),g.min((2,3))/h,g.min(3).mean(2)/h,
                g.min(2).mean(2)/h,np.exp(-g/60).mean((2,3)),np.exp(-g/300).mean((2,3))),-1))
            for z in np.vstack(sims).transpose(2,0,1):add(known*z)
    xx=np.stack(columns,axis=2)
    assert np.isfinite(xx).all()
    writearr(dest,xx)
    log('context generated',part,xx.shape)
for part in sys.argv[1:]:make(part)
