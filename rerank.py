"""Reciprocal rank fusion, field evidence and groupwise learning to rank."""
import numpy as np
from scipy import sparse
import lightgbm as lgb
from dataset import CACHE, export, load, seed, split

CHANNELS = ("bm25", "title", "word", "phrases", "dense", "finetuned")
WEIGHTS = (0.35, 1.0, 1.2, 1.5, 0.5, 0.9)
DEPTH = 80


def combine():
    inputs = [np.load(CACHE/(key+".npz")) for key in CHANNELS]
    idx = np.stack([a["idx"] for a in inputs], axis=1)
    scores = np.stack([a["scores"] for a in inputs], axis=1)
    ranks = 1 / (12 + np.arange(idx.shape[2], dtype="f"))
    votes = np.asarray(WEIGHTS, dtype="f")[:, None] * ranks
    candidates = np.empty((len(idx), DEPTH), dtype=np.int32)
    raw = np.zeros((len(idx), DEPTH, 1 + 3*len(inputs)), dtype=np.float32)
    channels = np.arange(len(inputs))[:, None]
    for i, row in enumerate(idx):
        items, inverse = np.unique(row.ravel(), return_inverse=True)
        totals = np.bincount(inverse, weights=votes.ravel())
        selected = np.argsort(-totals, kind="stable")[:DEPTH]
        candidates[i] = items[selected]
        raw[i, :, 0] = totals[selected]
        buf = np.zeros((len(items), len(inputs), 3), dtype="f")
        at = inverse.reshape(row.shape)
        buf[at, channels, 0] = scores[i]
        buf[at, channels, 1] = scores[i] / np.maximum(1e-8, scores[i,:,:1])
        buf[at, channels, 2] = ranks
        raw[i, :, 1:] = buf[selected].reshape(DEPTH, -1)
    return candidates, raw


def vecsum(matrix):
    return matrix.sum(axis=1).A1


def overlap(q, d, idf):
    shared = q.sign().multiply(d.sign()).tocsr()
    weighted = shared.copy()
    weighted.data = idf[shared.indices]
    matched = vecsum(weighted)
    norm = lambda vec: np.maximum(vec, 1e-6)
    return [
        np.diff(shared.indptr), matched, vecsum(weighted.power(2)),
        weighted.max(axis=1).toarray().ravel(),
        matched / norm(vecsum(d.sign().multiply(idf))),
        matched / norm(vecsum(q.sign().multiply(idf))),
        vecsum(q.multiply(weighted)), vecsum(d.multiply(weighted)),
        vecsum(q.multiply(weighted.power(2))), np.diff(d.indptr),
    ]


def make_features(candidates, raw):
    q = sparse.load_npz(CACHE/"q.npz")
    fields = [sparse.load_npz(CACHE/(k+".npz")) for k in ("doc","title_doc","store")]
    idf = np.log((fields[0].shape[0]+1)/(1+np.load(CACHE/"df.npy"))).astype("f")
    z = np.load(CACHE/"vectors.npz")
    doc = z["d"]
    encodings = [z["q"], z["tuned"]]
    output = np.empty((*candidates.shape, raw.shape[-1]+32),dtype="f")
    for start in range(0,q.shape[0],128):
        sl = slice(start,start+128)
        which = candidates[sl]
        text = q[np.repeat(np.arange(start,start+len(which)), DEPTH)]
        feats = []
        for field in fields:
            feats.extend(overlap(text,field[which.ravel()],idf))
        for encoding in encodings:
            feats.append(np.einsum("ijk,ik->ij",doc[which],encoding[sl]).ravel())
        output[sl] = np.concatenate([raw[sl],np.stack(feats,axis=1).reshape(*which.shape,-1)],axis=2)
    return output


def rank(features, candidates, labels):
    training, val = split(labels)
    correct = candidates[training] == labels[training,None]
    seen = correct.any(axis=1)
    groups = training[seen]
    print("eligible training groups",len(groups),flush=True)
    model = lgb.LGBMRanker(objective="lambdarank", n_estimators=160, num_leaves=15,
                           max_depth=6, min_child_samples=80, learning_rate=.055,
                           lambdarank_truncation_level=13, reg_lambda=1.0, verbosity=-1,
                           n_jobs=4, random_state=42, deterministic=True,force_col_wise=True)
    model.fit(features[groups].reshape(-1,features.shape[2]),correct[seen].ravel().astype(int),
              group=[DEPTH]*len(groups))
    logits = model.booster_.predict(features.reshape(-1,features.shape[2]),num_threads=4)
    order = np.argsort(-logits.reshape(candidates.shape),axis=1,kind="stable")
    ceiling = (candidates[val]==labels[val,None]).any(axis=1).mean()
    return np.take_along_axis(candidates,order,axis=1),float(ceiling)


def main():
    seed()
    catalog, rows, labels = load()
    for k in ["word","title","phrases"]:
        export(k, np.load(CACHE/(k+".npz"))["idx"],catalog,rows,labels)
    candidates, raw = combine()
    export("rrf",candidates,catalog,rows,labels)
    x = make_features(candidates, raw)
    np.save(CACHE/"candidates.npy",candidates)
    for k, features in [("scores_only",raw),("hybrid",x)]:
        order, ceiling = rank(features,candidates,labels)
        export(k,order,catalog,rows,labels,{"recall_at_80":ceiling})
        np.save(CACHE/(k+"_order.npy"),order)


if __name__ == "__main__":
    main()
