"""Verify the original dataset, coverage, and independence before fitting."""
from layout import *
from collections import Counter
from itertools import chain
import csv
def verify_splits():
    ft,rt,vt=split()
    assert len(ft)==14000 and len(rt)==4200 and len(vt)==1800
    assert np.array_equal(np.sort(np.r_[ft,rt,vt]),np.arange(20000))
    groups=[]
    for name in ('split','folda','foldb'):
        i,j,a,b,active=layout(name)
        if name=='split':
            i=i[:6000];a=a[:6000]
            assert np.array_equal(i[:4200],rt) and np.array_equal(i[4200:],vt)
        assert np.array_equal(np.sort(np.c_[a[:,:3],b[i,:2]],axis=1),np.tile(np.arange(5),(len(i),1)))
        assert not active[i[::2]].any() and active[i[1::2]].all()
        groups.append(i)
    assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(20000))
    i,_,a,b,active=layout('blind')
    assert np.array_equal(i,vt) and not active[i].any() and active.sum()==18200
    assert (a>=0).all()
    i,_,a,b,active=layout('full')
    assert np.array_equal(i,np.arange(20000,39858)) and active.all()
    assert (a>=0).all() and (b>=0).all()
def verify_csv(path,cat,te):
    expected=['query_id']+['item_id_'+str(i) for i in range(1,11)]
    ids={d['item_id'] for d in cat}
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f)
        assert next(reader)==expected
        seen=set()
        for i,row in enumerate(reader):
            assert len(row)==11 and row[0]==te[i]['query_id'] and row[0] not in seen
            assert len(set(row[1:]))==10 and set(row[1:]).issubset(ids)
            seen.add(row[0])
        assert len(seen)==len(te)==19858
    h=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log('Validated all 19858 x 10 predictions. SHA-256',h)
    return h
def main():
    cat,tr,te,y=load()
    assert len({x['query_id'] for x in te})==19858
    verify_splits()
    log('Original archive and splits OK.',len(cat),len(tr),len(te))
    if len(sys.argv)>1:verify_csv(sys.argv[1],cat,te)
if __name__=='__main__':main()
