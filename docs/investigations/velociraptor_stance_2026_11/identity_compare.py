"""Compare two stance runs of the arm C plan's identity check (ARM_C_PLAN.md part 8, step 3), skipping nothing silently.

    OMP_NUM_THREADS=1 python -I identity_compare.py runs/ref8k runs/new8k

REF_DIR is the run on the old code, NEW_DIR the same run on the new code, each written by ``identity_train.py`` (which
also writes the ``<dir>.json`` digests read here). The claim checked: every field the old code writes comes out
identical, and the new code only adds fields. Every file of REF_DIR is compared with NEW_DIR's:

* ``.npz``: every array, dtype, shape and values (NaN equal to NaN). In ``policy_probe.npz`` the ``bank_*`` arrays may
  grow along their bank axis: the reference's rows must then come first and match, and the extra rows are listed.
* ``.csv``: every reference column, row by row, as text, with the reference columns in their order.
* ``.json``: every key and value.
* SB3 ``.zip``: every member; tensors exactly (``torch.load(weights_only=True)``), ``data`` key by key, each pickled
  blob by its bytes. ``ep_info_buffer`` is unpickled with only ``collections.deque`` allowed, and compared entry by
  entry.
* anything else (the VecNormalize ``.pkl`` sidecars): by bytes.

Strings are compared after one normalisation: the two run directories and the two checkout roots are replaced by
placeholders. A resume's ``diagnostics.prior_<UTC>.npz`` copies are paired by their order. Every difference is
printed: it either matches an entry of ``VOLATILE`` (a named wall-clock, memory-address or provenance field, with the
reason) or is reported as REAL. Exit status 0 when there is no REAL difference.
"""

import base64
import csv
import io
import json
import pickle
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

# (path regex, reason): differences a rerun of the same code also shows.
VOLATILE = [
    (r"^models/[^:]+\.zip:data\.start_time$", "SB3's time.time_ns() at learn() start"),
    (r"^models/[^:]+\.zip:data\.ep_info_buffer\[\d+\]\.t$", "seconds since learn() start when the episode ended"),
    (
        r"^models/[^:]+\.zip:data\.(policy_class|rollout_buffer_class)\.\w+@addr$",
        "repr of a function or object: its memory address",
    ),
    (r"^models/[^:]+\.zip:<member timestamps>$", "zip member write times"),
    (
        r"^models/handoff_choice\.json:(candidates\[\d+\]\.)?checkpoint_sha256$",
        "file sha256 of a zip whose bytes carry the volatile fields above",
    ),
    (
        r"^progress\.json:(wall_clock_s|steps_per_s|projected_finish|session_started_at|written_at|updated_at)$",
        "wall clock",
    ),
    (
        r"^stage_config\.json:.*(git_commit|git_dirty|created_at|saved_at|written_at|started_at|timestamp|_utc"
        r"|duration_seconds)$",
        "provenance of the checkout and time",
    ),
    (r"^policy_probe\.npz:bank_build_seconds$", "wall clock"),
]
ADDR = re.compile(r"0x[0-9a-f]+")
REAL, EXCUSED, NEW = [], [], []


class _DequeOnly(pickle.Unpickler):
    """Unpickles SB3's ``ep_info_buffer`` (a deque of plain dicts) and refuses every other global."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "deque"):
            import collections

            return collections.deque
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def classify(path, a, b, addr_only=False):
    key = path + ("@addr" if addr_only else "")
    for pattern, reason in VOLATILE:
        if re.search(pattern, key):
            EXCUSED.append(f"{path}: {reason} ({str(a)[:50]} -> {str(b)[:50]})")
            return
    REAL.append(f"{path}: {str(a)[:100]} -> {str(b)[:100]}")


def norm(s):
    return s if not isinstance(s, str) else NORM_RE.sub(lambda m: NORM_MAP[m.group(0)], s)


def cmp_value(a, b, path):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            return REAL.append(f"{path}: type {type(a).__name__} -> {type(b).__name__}")
        for k in a:
            if k not in b:
                REAL.append(f"{path}.{k}: missing in new")
            else:
                cmp_value(a[k], b[k], f"{path}.{k}" if path[-1] != ":" else f"{path}{k}")
        NEW.extend(f"{path}.{k}" if path[-1] != ":" else f"{path}{k}" for k in b if k not in a)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return REAL.append(f"{path}: list {len(a)} -> {len(b) if isinstance(b, list) else type(b).__name__}")
        for i, (x, y) in enumerate(zip(a, b)):
            cmp_value(x, y, f"{path}[{i}]")
    else:
        x, y = norm(a), norm(b)
        same = x == y or (isinstance(x, float) and isinstance(y, float) and x != x and y != y)
        if not same:
            addr_only = isinstance(x, str) and isinstance(y, str) and ADDR.sub("0x?", x) == ADDR.sub("0x?", y)
            classify(path, a, b, addr_only)


def cmp_npz(pa, pb, rel):
    with np.load(pa, allow_pickle=False) as fa, np.load(pb, allow_pickle=False) as fb:
        for k in fa.files:
            if k not in fb.files:
                REAL.append(f"{rel}:{k}: missing in new")
                continue
            x, y = fa[k], fb[k]
            if rel == "policy_probe.npz" and k.startswith("bank_") and x.shape != y.shape and x.ndim == y.ndim:
                axes = [i for i in range(x.ndim) if x.shape[i] != y.shape[i]]
                if len(axes) == 1 and y.shape[axes[0]] > x.shape[axes[0]]:
                    extra = y.shape[axes[0]] - x.shape[axes[0]]
                    NEW.append(f"{rel}:{k}: {extra} rows after the reference's (axis {axes[0]})")
                    y = np.take(y, range(x.shape[axes[0]]), axis=axes[0])
            if x.dtype.kind == y.dtype.kind == "U":
                same = x.shape == y.shape and x.tolist() == y.tolist()
            else:
                same = (
                    x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind in "fc")
                )
            if not same:
                classify(f"{rel}:{k}", f"{x.dtype}{x.shape}", f"{y.dtype}{y.shape} (values differ)")
        NEW.extend(f"{rel}:{k}" for k in fb.files if k not in fa.files)


def cmp_csv(pa, pb, rel):
    with open(pa, newline="", encoding="utf-8") as h:
        ha, *ra = list(csv.reader(h))
    with open(pb, newline="", encoding="utf-8") as h:
        hb, *rb = list(csv.reader(h))
    if len(ra) != len(rb):
        return REAL.append(f"{rel}: rows {len(ra)} -> {len(rb)}")
    missing = [c for c in ha if c not in hb]
    if missing:
        REAL.append(f"{rel}: columns missing in new {missing}")
    if [c for c in hb if c in ha] != [c for c in ha if c in hb]:
        REAL.append(f"{rel}: the reference columns' order changed")
    for c in ha:
        if c in hb:
            i, j = ha.index(c), hb.index(c)
            bad = [r for r, (x, y) in enumerate(zip(ra, rb)) if x[i] != y[j]]
            if bad:
                classify(f"{rel}:{c}", f"{len(bad)} rows, first {ra[bad[0]][i]}", rb[bad[0]][j])
    NEW.extend(f"{rel}:{c}" for c in hb if c not in ha)


def _flatten(tree, path=""):
    """``(path, leaf)`` pairs of a loaded ``.pth`` object: tensors and plain values in nested dicts and lists."""
    import torch

    if torch.is_tensor(tree) or not isinstance(tree, (dict, list, tuple)):
        return [(path, tree)]
    items = tree.items() if isinstance(tree, dict) else enumerate(tree)
    return [pair for key, value in items for pair in _flatten(value, f"{path}.{key}")]


def cmp_zip(pa, pb, rel):
    import torch

    with zipfile.ZipFile(pa) as za, zipfile.ZipFile(pb) as zb:
        if set(za.namelist()) != set(zb.namelist()):
            REAL.append(f"{rel}: members {sorted(set(za.namelist()) ^ set(zb.namelist()))}")
        if any(za.getinfo(m).date_time != zb.getinfo(m).date_time for m in za.namelist() if m in zb.namelist()):
            classify(f"{rel}:<member timestamps>", "", "")
        for m in sorted(set(za.namelist()) & set(zb.namelist())):
            x, y = za.read(m), zb.read(m)
            if x == y:
                continue
            if m.endswith(".pth"):
                ta = torch.load(io.BytesIO(x), map_location="cpu", weights_only=True)
                tb = torch.load(io.BytesIO(y), map_location="cpu", weights_only=True)
                fa, fb = dict(_flatten(ta)), dict(_flatten(tb))
                if set(fa) != set(fb):
                    REAL.append(f"{rel}:{m}: entries {sorted(set(fa) ^ set(fb))}")
                for k in set(fa) & set(fb):
                    va, vb = fa[k], fb[k]
                    if torch.is_tensor(va):
                        eq = (
                            torch.is_tensor(vb)
                            and va.dtype == vb.dtype
                            and va.shape == vb.shape
                            and torch.equal(va, vb)
                        )
                    else:
                        eq = va == vb
                    if not eq:
                        REAL.append(f"{rel}:{m}{k}: differs")
            elif m == "data":
                da, db = json.loads(x), json.loads(y)
                for k in da:
                    if k not in db:
                        REAL.append(f"{rel}:data.{k}: missing in new")
                        continue
                    va, vb = da[k], db[k]
                    if isinstance(va, dict) and ":serialized:" in va:
                        ba, bb = base64.b64decode(va[":serialized:"]), base64.b64decode(vb.get(":serialized:", ""))
                        if ba != bb:
                            if k == "ep_info_buffer":
                                ea, eb = _DequeOnly(io.BytesIO(ba)).load(), _DequeOnly(io.BytesIO(bb)).load()
                                cmp_value([dict(e) for e in ea], [dict(e) for e in eb], f"{rel}:data.ep_info_buffer")
                            else:
                                REAL.append(f"{rel}:data.{k}: pickled bytes differ")
                        rest_a = {s: v for s, v in va.items() if s != ":serialized:"}
                        rest_b = {s: v for s, v in vb.items() if s != ":serialized:"}
                        cmp_value(rest_a, rest_b, f"{rel}:data.{k}")
                    else:
                        cmp_value(va, vb, f"{rel}:data.{k}")
                NEW.extend(f"{rel}:data.{k}" for k in db if k not in da)
            else:
                REAL.append(f"{rel}:{m}: bytes differ")


def main():
    global NORM_RE, NORM_MAP
    ref, new = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    da = json.loads((ref.parent / (ref.name + ".json")).read_text())
    db = json.loads((new.parent / (new.name + ".json")).read_text())
    NORM_MAP = {
        da["code"]: "<CODE>",
        db["code"]: "<CODE>",
        str(ref): "<RUN>",
        str(new): "<RUN>",
        ref.name: "<RUN>",
        new.name: "<RUN>",
    }
    NORM_RE = re.compile("|".join(re.escape(k) for k in sorted(NORM_MAP, key=len, reverse=True)))
    files = sorted(p for p in ref.rglob("*") if p.is_file())
    # A resume copies diagnostics.npz aside under its UTC time: pair those copies by their place in time order.
    stamped = re.compile(r"\.prior_[^.]+(?=\.npz$)")
    prior_new = sorted(p for p in new.rglob("*.npz") if stamped.search(p.name))
    prior_ref = sorted(p for p in files if stamped.search(p.name))
    if len(prior_new) != len(prior_ref):
        REAL.append(f"resume copies: {len(prior_ref)} -> {len(prior_new)}")
    twin = dict(zip(prior_ref, prior_new))
    for pa in files:
        rel = str(pa.relative_to(ref))
        pb = twin.get(pa, new / rel)
        if pa in twin:
            EXCUSED.append(f"{rel} paired with {pb.name}: the copy's name carries its UTC time")
        if not pb.exists():
            REAL.append(f"{rel}: missing in new")
        elif pa.suffix == ".npz":
            cmp_npz(pa, pb, rel)
        elif pa.suffix == ".csv":
            cmp_csv(pa, pb, rel)
        elif pa.suffix == ".json":
            cmp_value(json.loads(pa.read_text()), json.loads(pb.read_text()), f"{rel}:")
        elif pa.suffix == ".zip":
            cmp_zip(pa, pb, rel)
        elif pa.read_bytes() != pb.read_bytes():
            REAL.append(f"{rel}: bytes differ")
    NEW.extend(
        f"{p.relative_to(new)} (new file)"
        for p in sorted(new.rglob("*"))
        if p.is_file() and not (ref / p.relative_to(new)).exists() and p not in twin.values()
    )
    for k in ("algo_class", "timesteps", "policy_sha256", "optimizer_sha256", "vecnorm_sha256", "torch_threads"):
        if da.get(k) != db.get(k):
            REAL.append(f"run digest {k}: {da.get(k)} -> {db.get(k)}")
    print(
        f"REF {ref.name}  NEW {new.name}: {len(files)} reference files; {da['algo_class']}, {da['timesteps']} steps, "
        f"torch threads {da['torch_threads']}"
    )
    digests = " ".join(f"{k} {da[k + '_sha256'][:16]}" for k in ("policy", "optimizer", "vecnorm"))
    print(f"digests: {digests}")
    for title, mark, entries in (
        ("NEW-ONLY", "+", NEW),
        ("EXCUSED AS VOLATILE", "~", EXCUSED),
        ("REAL DIFFERENCES", "!", REAL),
    ):
        print(f"{title} ({len(entries)}):")
        for entry in entries:
            print(f"  {mark} {entry}")
    print("IDENTICAL EXCEPT VOLATILE FIELDS" if not REAL else "REAL DIFFERENCES FOUND")
    return 1 if REAL else 0


if __name__ == "__main__":
    sys.exit(main())
