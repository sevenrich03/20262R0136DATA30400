"""Archive only item IDs, query IDs, and scores. Review text stays outside the archive."""
from blend import *
from replay import replay
from check_data import verify_csv
cfg=json.loads(Path('check.json').read_text())
opt=cfg['config']
c,x=expanded('full',slice(None)) if cfg['token_extension'] else data('full',slice(None))
new=np.load('full/all_rank64.npy')
for j in range(2):
    v=new[:,:,j]
    x[:,:,j]=v
    x[:,:,j+4]=(v-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(.001)
scores=x@np.array(opt['weights'])
assert np.isfinite(scores).all()
info={'method':opt['method'],'power':opt['power'],'sha256':cfg['sha256']}
np.savez_compressed('scores.npz',candidate=c.astype(np.uint16),logit=scores,query=np.asarray([q['query_id'] for q in te]),catalog=np.asarray([p['item_id'] for p in cat]),info=json.dumps(info))
h=replay(Path('scores.npz'),Path('replayed.csv'))
assert h==verify_csv('2022320074_final.csv',cat,te)
assert Path('replayed.csv').read_bytes()==Path('2022320074_final.csv').read_bytes()
with zipfile.ZipFile('DATA304_Score_Replay.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in ['replay.py','scores.npz','check.json','settings.json','extension.json','extension_validation.json','split/heldout.json','blind/heldout.json']:
        z.write(f)
    z.writestr('README.txt','Requires Python 3 and NumPy. Extract and run python replay.py to rerank the 64 candidates and verify the output hash. Source texts and model weights are not included. This is a score replay for verification. For training from the original data, use the independent training package.\n')
log('REPLAY_VERIFIED',h)
