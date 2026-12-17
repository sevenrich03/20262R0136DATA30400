"""Load the released catalog without printing user text."""
import csv
import html
import json
import random
import re
from pathlib import Path

import numpy as np
import torch

DATA = Path("data")
CACHE = Path("cache")
RESULTS = Path("results")
SEED = 42
NVAL = 3000
STUDENT = "2022320074"


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    for path in [CACHE, RESULTS]:
        path.mkdir(exist_ok=True)


def read(name):
    with (DATA / (name + ".json")).open(encoding="utf-8") as stream:
        return json.load(stream)


def clean(text):
    text = re.sub(r"<[^>]{1,140}>", " ", html.unescape(text or ""))
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def load():
    catalog = read("catalog")
    train = read("train_gold")
    test = read("test_queries")
    ids = [row["item_id"] for row in catalog]
    index = {item: i for i, item in enumerate(ids)}
    labels = np.array([index[row["item_id"]] for row in train])
    assert len(index) == len(ids) == 50000
    assert len(np.unique(labels)) == len(train) == 20000
    assert len(test) == 19858
    assert all(len(row["reviews"]) == 5 for row in train + test)
    return catalog, train + test, labels


def split(labels):
    order = np.random.default_rng(SEED).permutation(len(labels))
    return order[NVAL:], order[:NVAL]


def evaluate(pred, labels, subset):
    return {str(k): float((pred[subset, :k] == labels[subset, None]).any(1).mean())
            for k in (1, 5, 10)}


def export(method, pred, catalog, queries, labels, extra=None):
    ids = np.asarray([r["item_id"] for r in catalog])
    _, val = split(labels)
    metrics = evaluate(pred, labels, val)
    print(method, metrics, flush=True)
    folder = RESULTS / method
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(dict(recall=metrics, extra=extra), indent=2))
    np.save(folder / "validation.npy", pred[val, :10])
    path = folder / (STUDENT + "_final.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, 11)])
        for i in range(len(labels), len(queries)):
            top = pred[i, :10]
            assert len(set(top)) == 10 and min(top) >= 0 and max(top) < len(ids)
            writer.writerow([queries[i]["query_id"], *ids[top]])
