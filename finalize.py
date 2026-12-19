"""Use only the frozen development coefficients. Refit the two rankers on the whole cross-fitted training set."""
from blend import *
from export import write
import shutil
ext=json.loads(Path('extension.json').read_text())
if ext['use']:
    c,x=expanded('full',slice(None))
    cfg=ext
else:
    c,x=data('full',slice(None))
    cfg=json.loads(Path('settings.json').read_text())
new=np.load('full/all_rank64.npy')
assert new.shape[:2]==c.shape==(19858,64)
w=np.array(cfg['weights'])
prev=post(c,x@w,cfg)
for j in range(2):
    v=new[:,:,j]
    x[:,:,j]=v
    x[:,:,j+4]=(v-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(.001)
score=x@w
assert np.isfinite(score).all()
pred=post(c,score,cfg)
chosen=sort(c,pred)[:,:10]
prior=sort(c,prev)[:,:10]
log('selection changes',float((chosen[:,0]!=prior[:,0]).mean()),
    'average intersection',float((chosen[:,:,None]==prior[:,None,:]).any(2).sum(1).mean()))
filehash=write('selected',chosen)
shutil.copyfile('outputs/selected/2022320074_final.csv','2022320074_final.csv')
assert hashlib.sha256(Path('2022320074_final.csv').read_bytes()).hexdigest()==filehash
record={'training':20000,'test':19858,'k':10,'sha256':filehash,'token_extension':ext['use'],
        'config':cfg,'seen_first':float(np.isin(chosen[:,0],y).mean()),
        'seen_top10':float(np.isin(chosen,y).mean()),'unique_first':int(len(np.unique(chosen[:,0])))}
Path('check.json').write_text(json.dumps(record,indent=2))
log('FINAL_READY',filehash)
