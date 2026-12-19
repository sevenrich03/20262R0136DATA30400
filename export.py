"""Deterministic CSV export. Every normalization stays within the 19,858 submission rows."""
from calibrate import *
import csv
def write(target,items):
    assert items.shape==(len(te),10)
    assert len(set(q['query_id'] for q in te))==len(te)
    assert 0<=items.min()<=items.max()<50000
    assert all(len(set(row))==10 for row in items)
    dst=Path('outputs')/target/'2022320074_final.csv'
    dst.parent.mkdir(exist_ok=True,parents=True)
    with dst.open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['query_id']+['item_id_'+str(j) for j in range(1,11)])
        out.writerows([[q['query_id']]+[cat[j]['item_id'] for j in row] for q,row in zip(te,items)])
    with dst.open() as f:
        rr=list(csv.reader(f))
        assert len(rr)==len(te)+1 and all(z[0]==q['query_id'] and len(z)==11 and len(set(z[1:]))==10 for z,q in zip(rr[1:],te))
    h=hashlib.sha256(dst.read_bytes()).hexdigest()
    log('CSV',target,len(te),h,round(np.isin(items[:,0],y).mean(),4),len(np.unique(items[:,0])))
    return h
def main():
    conf=json.loads(Path('settings.json').read_text())
    c,x=data('full',slice(None))
    assert len(c)==len(te)==19858 and all(len(np.unique(row))==len(row) for row in c)
    score=x@np.array(conf['weights'])
    assert np.isfinite(score).all()
    out={}
    out['bm25']=write('bm25',getlex('full','bm')[:,:10])
    out['dense_ft']=write('dense_ft',np.load('full/top.npy')[20000:,:10])
    out['ltr']=write('ltr',c[:,:10])
    out['joint']=write('joint',sort(c,score)[:,:10])
    for tag,method,a in [('primary',conf['method'],conf['power']),('soft', 'bp',.85),('cap','cap',1.0),('dual','ds',.35)]:
        post=compete(c,score,method,a)
        out[tag]=write(tag,sort(c,post)[:,:10])
    Path('outputs/hashes.json').write_text(json.dumps(out,indent=2))
    log('EXPORT_DONE')
if __name__=='__main__':main()
