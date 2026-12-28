#!/usr/bin/env python3
"""Profile values stored with each tweet, in the record order of {pop}all_rec.npz (configuration `prospective` of robust.py).
usage: profiles.py OPERATION_FILE GENUINE_FILE ALL_REC.npz OUT.npz
Writes fol, fng (counts) and created (creation date, days since epoch), one value per record, and prints for each class the
share of accounts whose value differs between records."""
import os
import sys
from collections import Counter

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "paper2", "experiments")))
import build_io as B  # noqa: E402

bad, good, ref, out = sys.argv[1:]
S, uids, _, _ = B.ingest([(bad, B.CLS_BAD), (good, B.CLS_GOOD)], Counter(), "user_tweet")
acc, cls = B.nd(S.acc, np.int64), B.nd(S.cls, np.int8)
val = {k: B.nd(getattr(S, a), np.float64) for k, a in (("fol", "fol"), ("fng", "fng"), ("created", "created"))}
time = B.nd(S.time, np.float64)
z = np.load(ref)
N, y = len(uids), z["y"]
has = np.zeros((N, 2), bool)
has[acc, cls] = True
keep = np.nonzero((np.bincount(acc, minlength=N) >= 5) & ~has.all(1) & has.any(1))[0]
assert keep.size == y.size, "accounts differ from the record table"
new = np.full(N, -1)
new[keep] = np.arange(keep.size)
m = new[acc] >= 0
a = new[acc[m]]
assert np.array_equal(a, z["acc"]) and np.array_equal(time[m], z["time"], equal_nan=True), "records differ"
val = {k: v[m] for k, v in val.items()}
np.savez(out, **val)
for c, name in ((1, "operation"), (0, "genuine")):
    for k, v in val.items():
        lo, hi = np.full(y.size, np.inf), np.full(y.size, -np.inf)
        np.minimum.at(lo, a, v)
        np.maximum.at(hi, a, v)
        print(name, k, "share of accounts with changing values: %.3f" % np.mean((hi > lo)[y == c]))
