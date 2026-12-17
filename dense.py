"""Dense LSA retrieval, followed by supervised contrastive fine-tuning."""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from dataset import CACHE, clean, export, load, seed, split


def embed(catalog, rows):
    text = [clean(" ".join((x["title"], x["title"], x["store"], x["features"],
                            x["description"]))) for x in catalog]
    text.extend(clean(" ".join(r["text"] for r in row["reviews"])) for row in rows)
    vec = TfidfVectorizer(sublinear_tf=True, min_df=8, max_df=0.2, max_features=48000,
                          dtype=np.float32)
    matrix = vec.fit_transform(text)
    print("SVD input", matrix.shape, flush=True)
    svd = TruncatedSVD(n_components=256, n_iter=4, random_state=42)
    with threadpool_limits(limits=4, user_api="blas"):
        z = svd.fit_transform(matrix)
    z = normalize(z / np.sqrt(svd.singular_values_), copy=False)
    return torch.from_numpy(z[len(catalog):]), torch.from_numpy(z[:len(catalog)])


def search(q, d, name):
    ids, scores = [], []
    for batch in q.split(256):
        vals, inds = (batch @ d.T).topk(100, dim=1)
        ids.append(inds.int().numpy())
        scores.append(vals.numpy())
    pred = np.concatenate(ids)
    np.savez(CACHE / name, idx=pred, scores=np.concatenate(scores))
    return pred


def fit(q, d, train, labels):
    # Residual query adaptation starts at the unsupervised cosine scorer.
    adapter = nn.Linear(q.size(1), q.size(1), bias=False)
    nn.init.zeros_(adapter.weight)
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.0015)
    for _ in range(6):
        for batch in torch.tensor(train)[torch.randperm(len(train))].split(256):
            query = F.normalize(q[batch] + adapter(q[batch]))
            doc = d[labels[batch.numpy()]]
            logits = 25 * query @ doc.T
            loss = F.cross_entropy(logits, torch.arange(len(batch)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return F.normalize(q + adapter(q))


def main():
    seed()
    catalog, rows, labels = load()
    train, _ = split(labels)
    q, d = embed(catalog, rows)
    export("dense", search(q, d, "dense"), catalog, rows, labels)
    adapted = fit(q, d, train, labels)
    export("finetuned", search(adapted, d, "finetuned"), catalog, rows, labels)
    np.savez(CACHE/"vectors", q=q.numpy(), d=d.numpy(), tuned=adapted.numpy())


if __name__ == "__main__":
    main()
