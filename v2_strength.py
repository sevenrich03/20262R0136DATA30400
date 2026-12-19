"""Measure evidence shifts across 3+2, 5-only, and 5+5. Do not use test labels."""
from v2_meta import *
from scipy.special import expit
config=json.loads((V/'settings2.json').read_text())
def inspect(part,sl):
    c,x=extra(part,sl)
    hit=x[:,:,23]!=0
    rank=np.load(V/(part+'_content.npy'))[sl]
    rows=np.arange(len(c))
    old=x[:,:,:14]@np.array(cfg0['weights'])
    new=x[:,:,:config['channels']]@np.array(config['weights'])
    md=.56*rank+.27*x[:,:,3]+.24*x[:,:,18]
    available=np.where(hit)
    def q(x):return np.round(np.quantile(x,[.1,.5,.9]),2).tolist()
    if part!='full':
        ystar=y[dev] if len(c)==4200 else y[val]
        true=c==ystar[:,None]
        log(part,'true in 64',int(true.sum()),int((true&hit).sum()))
    for name,f in [('metadata',md),('prev',old),('v2',new)]:
        prob=softmax(f,axis=1)
        top=f.argmax(1)
        a=hit[rows,top]
        sel=prob.max(1)>.75
        ordered=np.take_along_axis(hit,np.argsort(-f,axis=1),axis=1)
        log(part,name,'hits/ref@1,10,mass,confident',np.round([a.mean(),ordered[:,:10].mean(),(prob*hit).sum(1).mean(),a[sel].mean()],4).tolist(),
            'n',int(sel.sum()),'score sd',q(f.std(1)))
    score=new-md
    score-=np.where(hit,0,score).sum(1,keepdims=True)/np.maximum(1,(~hit).sum(1,keepdims=True))
    # Non-top rivals approximate a mostly non-matching score distribution.
    b=(md-md.max(1,keepdims=True)).clip(-40,0)
    zz=[]
    for v,w in [(-30,-6),(-6,-3),(-3,-1),(-1,.05)]:
        select=hit&(b>=v)&(b<w)
        zz.append((int(select.sum()),q(score[select])))
    log(part,'excess score for reference ranked by metadata',zz)
    if part!='full':
        scores=[]
        for fn in [('posterior',1.,1.),('combined',.45,1.),('ds',.55,1.)]:
            z=reweight(c,new,*fn)
            scores.append((fn[0],evaluate(c,z,ystar)[2]))
        log(part,'locked score by adjustment',scores)
if __name__=='__main__':
    for k in sys.argv[1:]:inspect(k,slice(0,4200) if k=='split' else slice(None))
