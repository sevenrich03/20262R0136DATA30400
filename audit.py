"""Validate every prediction and compare hits on the same held-out queries."""
import csv
from hashlib import sha256
import json
import numpy as np
from dataset import RESULTS, STUDENT, load, seed, split


def main():
    seed()
    catalog, rows, labels = load()
    _, val = split(labels)
    possible = {p["item_id"] for p in catalog}
    expected = [row["query_id"] for row in rows[len(labels):]]
    assert len(set(expected)) == len(expected) == 19858
    comparison = {}
    hits = {}
    for method in ("bm25","title","word","phrases","dense","finetuned","rrf","scores_only","hybrid"):
        folder = RESULTS / method
        path = folder / (STUDENT + "_final.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            assert next(reader) == ["query_id", *[f"item_id_{i}" for i in range(1,11)]]
            for query_id, row in zip(expected,reader,strict=True):
                assert row[0] == query_id and len(row) == 11
                assert len(set(row[1:])) == 10 and set(row[1:]) <= possible
        top = np.load(folder/"validation.npy")
        hits[method] = np.any(top == labels[val,None],axis=1)
        score = json.loads((folder/"metrics.json").read_text())["recall"]
        assert hits[method].mean() == score["10"]
        comparison[method] = {"recall":score,"hits":int(hits[method].sum()),
                              "sha256":sha256(path.read_bytes()).hexdigest()}
    output = {"methods":comparison,"val_size":len(val),"test_size":len(expected)}
    for key in ("rrf","phrases","scores_only","finetuned"):
        wins = int((~hits[key] & hits["hybrid"]).sum())
        losses = int((hits[key] & ~hits["hybrid"]).sum())
        output["hybrid_vs_"+key] = {"gained":wins,"lost":losses}
    (RESULTS/"audit.json").write_text(json.dumps(output,indent=2))
    print("Validated all nine submissions and saved results/audit.json")


if __name__ == "__main__":
    main()
