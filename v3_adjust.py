"""Choose an additional within-query score on the development split. Does not use test data."""
from v3_energy import *
def matrix(key):
    p='split' if key in ('dev','hold') else key
    sl={'dev':slice(0,4200),'hold':slice(4200,6000)}.get(key,slice(None))
    q=np.load(U/(p+'_sets.npy'))[sl].astype('f')
    assert np.isfinite(q).all()
    z=(q-q.mean(1,keepdims=True))*np.array([32,32,32,28,25,32,32,4],dtype='f')
    return np.concatenate((z,norm(q)[:,:,[0,2,3,4,6,7]]),-1)
def merge(c,z,p):
    a,b,t=p
    out=compete(c,z,'ds',a,t)
    return compete(c,out,'bp',b,t,7)
def compute(key,config):
    c,s,ref,h=fields(key)
    x=matrix(key)
    a=predict(np.array(config['weights']),s,x)
    b=predict(np.array(config['reverse']),s,h)
    raw=s+config['scale']*(a-s)+config['hub']*(b-s)
    return c,ref,raw,merge(c,raw,config['post'])
def tune_sets():
    c,s,ref,h=fields('dev')
    t=y[dev]
    X=matrix('dev')
    new,w=learn(c,s,X,t,lam=.012,bounds=(-.34,.60))
    b=np.load(U/'energy_oof.npy')
    log('attention weights',np.round(w,3).tolist())
    log('anchor',assess(c,ref,t))
    v=[]
    for i,j in [(0.,0.),(.75,0.),(1.,0.),(1.,.5),(1.,1.)]:
        a=s+i*(new-s)+j*(b-s)
        line=[]
        for adj in [(.42,.55,1.),(.32,.85,1.),(.42,.9,1.),(.5,.84,1.),(.38,1.,.83),(.21,1.,1.),(0.,1.,1.)]:
            z=merge(c,a,adj)
            m=assess(c,z,t)
            # Smooth cutoff dependence, then use development log-likelihood for near ties.
            utility=m[2]+.16*(m[1]+m[3])-100*m[4]-.5*j
            v.append((utility,i,j,adj,m))
            line.append((m[2],round(m[4],4)))
        log('dev',i,j,line)
    best=max(r[0] for r in v)
    value,i,j,adj,m=max((r for r in v if r[0]>=best-2),key=lambda r:(r[-1][2],r[0]))
    cfg=dict(weights=w.tolist(),scale=i,hub=j,reverse=json.loads((U/'energy.json').read_text())['weights'],
             post=adj,dev=m,base=assess(c,ref,t),grid=v)
    (U/'sets.json').write_text(json.dumps(cfg,indent=2))
    log('fixed',i,j,adj,m)
def compare(c,ref,z,actual):
    old=(sort(c,ref)[:,:10]==actual[:,None]).any(1)
    new=(sort(c,z)[:,:10]==actual[:,None]).any(1)
    return dict(base=assess(c,ref,actual),model=assess(c,z,actual),
                gain=int((~old&new).sum()),loss=int((old&~new).sum()))
def check_sets():
    cfg=json.loads((U/'sets.json').read_text())
    out={}
    for k in ['hold','blind']:
        c,ref,s,z=compute(k,cfg)
        result=compare(c,ref,z,y[val])
        log('verify',k,result)
        out[k]=result
    (U/'check_sets.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    tune_sets()
    check_sets()
