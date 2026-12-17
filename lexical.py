"""Full-catalog BM25 and field-specific retrieval channels."""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sparse_dot_topn import sp_matmul_topn

from dataset import CACHE, clean, export, load, seed


def retrieve(q, d, name, k=100):
    result = sp_matmul_topn(q, d.T.tocsr(), top_n=k, sort=True, n_threads=4)
    idx = np.empty((q.shape[0], k), np.int32)
    scores = np.zeros((len(idx), k), np.float32)
    for row, (start, end) in enumerate(zip(result.indptr, result.indptr[1:])):
        keys = result.indices[start:end]
        values = result.data[start:end]
        order = np.lexsort((keys, -values))
        idx[row, :len(keys)] = keys[order]
        scores[row, :len(keys)] = values[order]
        if len(keys) < k:
            idx[row, len(keys):] = np.setdiff1d(np.arange(2*k), keys)[:k-len(keys)]
    np.savez(CACHE / name, idx=idx, scores=scores)
    print(name, "retrieved", flush=True)
    return idx


def bm25(q, d, b=0.75, k1=1.2):
    df = np.bincount(d.indices, minlength=d.shape[1])
    idf = np.log1p((d.shape[0] - df + 0.5) / (df + 0.5)).astype("f")
    lengths = d.sum(axis=1).A1
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    doc = d.copy()
    doc.data *= (1 + k1) / (doc.data + np.repeat(norm, np.diff(d.indptr)))
    doc.data *= idf[doc.indices]
    query = q.copy()
    query.data.fill(1)
    return query, doc


def weighted(x, idf, power):
    y = x.copy()
    y.data = (1 + np.log(y.data)) * idf[y.indices]**power
    return normalize(y, copy=False)


def main():
    seed()
    catalog, rows, labels = load()
    queries = [clean(" ".join(r["text"] for r in x["reviews"])) for x in rows]
    title = [clean(x["title"] + " " + x["store"]) for x in catalog]
    body = [clean(x["features"] + " " + x["description"]) for x in catalog]
    docs = [a + " " + b for a, b in zip(title, body)]
    print("normalized", flush=True)
    vectorizer = CountVectorizer(dtype=np.float32, lowercase=False, token_pattern=r"\b\w+\b")
    d = vectorizer.fit_transform(docs)
    q = vectorizer.transform(queries)
    query, doc = bm25(q, d)
    pred = retrieve(query, doc, "bm25")
    export("bm25", pred, catalog, rows, labels)
    del query, doc
    df = np.bincount(d.indices, minlength=d.shape[1])
    idf = np.log((d.shape[0]+1)/(1+df)).astype("f")
    query = weighted(q, idf, 1.25)
    for name, matrix in [("title", vectorizer.transform(title)), ("word", d)]:
        retrieve(query, weighted(matrix, idf, 0.8), name)
    np.save(CACHE/"df.npy", df)
    import scipy.sparse as sp
    for name, matrix in [("doc",d),("q",q),("title_doc",vectorizer.transform(title)),
                         ("store",vectorizer.transform([clean(x["store"]) for x in catalog]))]:
        sp.save_npz(CACHE/(name+".npz"),matrix)
    print("feature matrices ready",flush=True)


if __name__ == "__main__":
    main()
