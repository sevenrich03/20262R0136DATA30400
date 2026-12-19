"""Groupwise cross-encoder with one evidence window from each available review."""
from layout import *
import torch,pickle
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification,AutoTokenizer
seed_cuda()
cat,tr,te,y=load()
ft,rt,vt=split()
part,task=sys.argv[1:3]
P=Path(part);full=part!='split'
I,J,A,B,active=layout(part)
ce='cross-encoder/ms-marco-MiniLM-L6-v2'
revision='233902d25c440f23af6f7d6e94d2946bac0bee0a'
try:
    tok=AutoTokenizer.from_pretrained(ce,revision=revision,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(ce,revision=revision,use_safetensors=True,trust_remote_code=False)
except OSError:
    raise RuntimeError('MS MARCO weights unavailable')
model.cuda()
assert model.config.num_labels==1
log('CE weights loaded',task,part)
with open('tok_e5.pkl','rb') as f: docs,revs=pickle.load(f)
test=["A fast, 2.2m cable for charging a large screen! 2022."] 
e5=AutoTokenizer.from_pretrained('intfloat/e5-base-unsupervised',revision='6003a5b7ce770b0549203e41115b9fc683f16dad')
assert e5.get_vocab()==tok.get_vocab()
del e5
def tarray(a):return torch.as_tensor(a,dtype=torch.long,device='cuda')
def precache(rows,n):
    a=np.zeros((len(rows),n),np.int32)
    for i,r in enumerate(rows):a[i,:min(n,len(r))]=r[:n]
    return torch.from_numpy(a).cuda().long()
D=precache(docs,126)
R=precache(revs,256).reshape(-1,5,256)
freq=torch.bincount(D.flatten(),minlength=len(tok)).float()
idf=((50001/(1+freq)).log().clamp(0,10)/6).clamp(0,1.5)
idf[:104]=0
for i in tok.convert_tokens_to_ids(['.',',','!','?','-',':',';',"'","(",")"]):idf[i]=0
Rsel=np.tile(np.arange(5),(len(tr)+len(te),1))
if not full:Rsel[I[:6000]]=A[:6000]
SEL=tarray(Rsel)
def pack(qids,dids,w=44,aug=False):
    n=len(qids)
    qi=tarray(qids);di=tarray(dids)
    doc=D[di]; mask=SEL[qi]
    r=R[qi[:,None],mask.clamp_min(0)]*(mask[:,:,None]>=0)
    if aug:
        order=tarray(np.argsort(np.random.random((n,5)),axis=1))
        r=r.gather(1,order[:,:,None].expand(-1,-1,r.size(-1)))
    idx=torch.arange(n,device='cuda')
    membership=torch.zeros((n,len(tok)),device='cuda',dtype=torch.bool)
    membership.scatter_(1,doc,True)
    z=idf[r]
    weights=z*(membership[idx[:,None,None],r]*1.8+.10)
    weights=weights+.022*(r!=0)
    cs=F.pad(weights.cumsum(-1),(1,0))
    scores=cs[:,:,w:]-cs[:,:,:-w]
    scores[:,:,0]+=.32
    start=scores.argmax(-1)
    if aug:
        start=torch.where(torch.rand((n,5),device='cuda')<.25,0,start)
    cut=r.gather(2,start[:,:,None]+torch.arange(w,device='cuda'))
    sep=torch.full((n,1),tok.sep_token_id,device='cuda',dtype=torch.long)
    # Keep one separator per nonempty review. The last one terminates sequence A.
    x=torch.cat((cut,((r!=0).any(-1,keepdim=True)*tok.sep_token_id)),dim=2).flatten(1)
    query=torch.cat((sep*0+tok.cls_token_id,x),1)
    codes=torch.cat([query,doc,sep],dim=1)
    good=codes.ne(0)
    dst=(good.long().cumsum(1)-1).masked_fill(~good,codes.size(1))
    ids=torch.zeros((n,codes.size(1)+1),device='cuda',dtype=torch.long)
    ids.scatter_(1,dst,codes)
    ids=ids[:,:-1]
    types=(torch.arange(ids.size(1),device='cuda')[None,:]>=query.ne(0).sum(1)[:,None]).long()
    return dict(input_ids=ids,attention_mask=ids.ne(0).long(),token_type_ids=types)
def score(q,d,w=44,aug=False):
    x=pack(q,d,w,aug)
    with torch.autocast('cuda',dtype=torch.bfloat16):return model(**x).logits[:,0].float()
def train():
    K=4
    pool=np.arange(20000) if full else ft
    top=np.load(P/'top.npy')
    neg=np.array([r[r!=y[i]][:100] for i,r in enumerate(top[:20000])])
    b=24; epochs=3; total=math.ceil(len(pool)/b)*epochs
    opt=torch.optim.AdamW(model.parameters(),lr=1.6e-5,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((s+1)/(total*.07),max(.06,(total-s)/(total*.93))))
    for ep in range(epochs):
        batch=np.random.permutation(pool)
        losses=[];model.train()
        pick=np.stack([np.random.randint(a,b_,len(pool)) for a,b_ in [(0,3),(3,10),(10,26),(26,80)]],1)
        for j,sl in enumerate(chunk(batch,b)):
            ii=batch[sl];tgt=np.column_stack((y[ii],neg[ii[:,None],pick[sl]]))
            out=score(np.repeat(ii,K+1),tgt.ravel(),w=40,aug=True).reshape(len(ii),K+1)
            loss=F.cross_entropy(out,torch.zeros(len(ii),device='cuda',dtype=torch.long))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sched.step()
            losses.append(float(loss.detach()))
            if j%120==0:log('CE epoch',ep+1,'step',j+1,'loss',round(np.mean(losses),5),'GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        log('CE epoch end',ep+1,round(np.mean(losses),5))
        torch.save(model.state_dict(),P/'joint.tmp')
        (P/'joint.tmp').replace(P/'joint.pt')
    (P/'joint.ok').write_text('3')
if task=='train':
    if not (P/'joint.ok').exists():train()
    log('JOINT_TRAINED')
else:
    model.load_state_dict(torch.load(P/'joint.pt',map_location='cuda',weights_only=True))
    model.eval()
    nc=int(sys.argv[3]) if len(sys.argv)>3 else 40
    ids=np.load(P/'short.npy')[:,:nc].copy()
    if not full: ids=ids[:6000]
    flat=ids.ravel()
    qr=np.repeat(I[:len(ids)],ids.shape[1])
    path=P/('joint'+str(nc)+'.npy')
    z=np.full(len(flat),np.nan,np.float32)
    ck=P/('progress'+str(nc)+'.npy')
    if ck.exists():z=np.load(ck)
    with torch.no_grad():
        for j,s in enumerate(chunk(flat,192)):
            if np.isfinite(z[s]).all():continue
            z[s]=score(qr[s],flat[s],w=44).cpu().numpy()
            if j%300==0:
                log('joint scores',s.stop,len(z))
                writearr(ck,z)
    assert np.isfinite(z).all()
    writearr(path,z.reshape(ids.shape))
    log('SCORED',ids.shape)
