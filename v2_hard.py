"""Train a shared Transformer on review sets and product fields, using only supplied pairs."""
from layout import *
import torch
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
seed_cuda()
assert torch.cuda.is_available()
cat,tr,te,y=load()
fit,lr,hold=split()
Q=tr+te
part=sys.argv[1] if len(sys.argv)>1 else 'split'
full=part=='full'
assert part in ['split','full']
run=Path('v2')/('hard_'+part);run.mkdir(exist_ok=True,parents=True)
model_id='intfloat/e5-base-unsupervised'
rev='6003a5b7ce770b0549203e41115b9fc683f16dad'
tok=AutoTokenizer.from_pretrained(model_id,revision=rev,trust_remote_code=False)
enc=AutoModel.from_pretrained(model_id,revision=rev,trust_remote_code=False,use_safetensors=True).cuda()
log('Encoder ready',part, torch.cuda.get_device_name(),len(fit))
def tokenize(lines):
    out=[]
    for a in range(0,len(lines),1000):
        out.extend(tok(lines[a:a+1000],add_special_tokens=False,truncation=True,max_length=480)['input_ids'])
    return out
def save_tokens():
    import pickle
    cache=Path('tok_e5.pkl')
    if cache.exists():
        with cache.open('rb') as f: return pickle.load(f)
    doc=tokenize([clean(x['title'])+' [SEP] '+clean(x['store'])+' [SEP] '+clean(x['features'])+' [SEP] '+clean(x['description']) for x in cat])
    log('catalog tokenized')
    rr=tokenize([clean(r['text']) for q in Q for r in q['reviews']])
    with cache.with_suffix('.tmp').open('wb') as f: pickle.dump((doc,rr),f,protocol=5)
    cache.with_suffix('.tmp').replace(cache)
    return doc,rr
docs,revs=save_tokens()
log('reviews tokenized',len(revs))
cls,sep=tok.cls_token_id,tok.sep_token_id
qp=[cls]+tok.encode('query: ',add_special_tokens=False)
dp=[cls]+tok.encode('passage: ',add_special_tokens=False)
rp=rvperm()
def packed(i,limit=288,aug=False,view='all'):
    ids=list(range(5))
    if aug:
        random.shuffle(ids)
        if random.random()<.25: ids=ids[:random.choice([3,4])]
    if view=='three': ids=rp[i,:3]
    if view=='two': ids=rp[i,3:]
    if isinstance(view,int):ids=[view]
    rows=[revs[5*i+j] for j in ids]
    rem=limit-len(qp)-len(rows)
    sizes=[0]*len(ids)
    for count,j in enumerate(sorted(range(len(rows)),key=lambda j:len(rows[j]))):
        k=min(len(rows[j]),rem//(len(rows)-count))
        sizes[j]=k; rem-=k
    seq=qp.copy()
    for row,b in zip(rows,sizes):
        s=random.randint(0,len(row)-b) if aug and random.random()<.40 else 0
        seq.extend(row[s:s+b]);seq.append(sep)
    return seq
def docids(i,limit=160):
    return dp+docs[i][:limit-len(dp)-1]+[sep]
def pad(rows):
    a=np.zeros((len(rows),8*((max(map(len,rows))+7)//8)),np.int64)
    for j,r in enumerate(rows):a[j,:len(r)]=r
    x=torch.from_numpy(a).cuda(non_blocking=True)
    return x,(x!=0).long()
def vec(rows):
    x,m=pad(rows)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=enc(input_ids=x,attention_mask=m).last_hidden_state
        z=(z*m.unsqueeze(-1).to(z.dtype)).sum(1,dtype=torch.float32)/m.sum(1,keepdim=True).clamp_min(1)
    return F.normalize(z,dim=1)
@torch.no_grad()
def embed(ids,fn,b=192):
    enc.eval();out=[]
    for i in range(0,len(ids),b):
        out.append(vec([fn(int(j)) for j in ids[i:i+b]]).half().cpu())
        if i and i%(b*100)==0:log('encoded',i,'/',len(ids))
    return torch.cat(out).numpy()
def candidates(q,d,k=200):
    D=torch.from_numpy(d).cuda()
    out=[]
    for i in range(0,len(q),400):
        z=torch.from_numpy(q[i:i+400]).cuda().float()@D.float().T
        out.append(z.topk(k,dim=1).indices.int().cpu().numpy())
    return np.vstack(out)

def train():
    pool=np.arange(20000) if full else fit
    assert full or not np.intersect1d(pool,np.r_[lr,hold]).size
    top=np.load(Path(part)/'top.npy')[:20000]
    hard=np.array([r[r!=y[i]][:80] for i,r in enumerate(top)])
    batch=72
    epochs=4
    total=math.ceil(len(pool)/batch)*epochs
    opt=torch.optim.AdamW(enc.parameters(),lr=1.95e-5,weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((1+s)/(total*.08),max(.055,(total-s)/(total*.92))))
    for ep in range(epochs):
        enc.train()
        order=np.random.permutation(pool)
        vals=[]
        for step,sl in enumerate(chunk(order,batch)):
            u=order[sl]
            # Mine difficult mistakes from the frozen first retriever on its own training split.
            k=[58,25,11,6][ep]
            neg=hard[u,np.random.randint(0,k,len(u))]
            neg=np.setdiff1d(neg,y[u])
            q=vec([packed(int(i),240,True) for i in u])
            d=vec([docids(i,136 if ep!=1 else 104) for i in np.r_[y[u],neg]])
            scores=(q@d.T)*39
            labels=torch.arange(len(u),device='cuda')
            loss=F.cross_entropy(scores,labels)+.33*F.cross_entropy(scores[:,:len(u)].T,labels)
            opt.zero_grad(set_to_none=True)
            loss.backward();torch.nn.utils.clip_grad_norm_(enc.parameters(),1.)
            opt.step();sched.step()
            vals.append(float(loss.detach()))
            if step%90==0:log('hard E5',part,ep+1,step,len(order),round(np.mean(vals),4))
        log('hard E5 epoch',ep+1,round(np.mean(vals),5))
    torch.save(enc.state_dict(),run/'model.tmp')
    (run/'model.tmp').replace(run/'model.pt')
if not (run/'model.pt').exists():train()
else:enc.load_state_dict(torch.load(run/'model.pt',weights_only=True,map_location='cuda'))
def index_file(k,ids,fn,b):
    file=run/(k+'.npy')
    if not file.exists():
        arr=embed(ids,fn,b)
        assert np.isfinite(arr).all()
        writearr(file,arr)
    return np.load(file,mmap_mode='r')
D=index_file('products',range(len(cat)),lambda j:docids(j,184),208)
assert len(D)==50000
for name in (['full'] if full else ['split','blind']):
    ids=layout(name)[0]
    three=name=='split'
    if three:ids=ids[:6000]
    a=index_file(name,ids,lambda i:packed(i,288 if three else 352,False,'three' if three else 'all'),144)
    c=np.load(Path(name)/'short.npy')[:,:64]
    out=[];idx=[]
    M=torch.tensor(np.array(D),dtype=torch.float32,device='cuda')
    for sl in chunk(ids,192):
        Q=torch.tensor(np.array(a[sl]),dtype=torch.float32,device='cuda')
        s=Q@M.T
        t=s.topk(160,1)
        g=torch.tensor(c[sl],dtype=torch.long,device='cuda')
        h=s.gather(1,g)
        out.append(torch.stack([h,h-t.values[:,0:1],h-t.values[:,9:10]],-1).cpu().numpy())
        idx.append(t.indices.int().cpu().numpy())
    writearr(Path('v2')/(name+'_hard.npy'),np.vstack(out))
    writearr(Path('v2')/(name+'_hard_top.npy'),np.vstack(idx))
    if three:log('hard development',recall(np.vstack(idx)[:4200],y[lr]))
    log('hard scoring complete',name,len(c))
