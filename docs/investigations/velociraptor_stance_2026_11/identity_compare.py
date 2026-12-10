"""Compare two stance runs of the arm C plan's identity check (ARM_C_PLAN.md part 8, step 3), skipping nothing silently.

    OMP_NUM_THREADS=1 python -I identity_compare.py runs/ref8k runs/new8k
    OMP_NUM_THREADS=1 python -I identity_compare.py runs/refF2 runs/newF2 --parent runs/refF1 runs/newF1

Run it from the directory the runs were trained from (their recorded load paths are relative to it). REF_DIR is the
run on the old code, NEW_DIR the same run on the new code, each written by ``identity_train.py`` (which also writes the
``<dir>.json`` digests read here). The claim checked: every field the old code writes comes out identical, and the new
code only adds fields. Every file of REF_DIR is compared with NEW_DIR's:

* ``.npz``: every array by dtype, shape and raw bytes (so NaN payloads and -0.0 count). In ``policy_probe.npz`` the
  ``bank_*`` arrays may grow along their bank axis: the reference's rows must then come first, byte for byte, and the
  extra rows are listed.
* ``.csv``: the reference header must be the start of the new one (new columns after), and every reference cell is
  compared as text at the same row.
* ``.json``: every key and value, type-strict (``1``, ``1.0`` and ``True`` differ; floats by ``repr``).
* SB3 ``.zip``: the member list in order and each member's zip metadata; tensors exactly
  (``torch.load(weights_only=True)``), ``data`` key by key, each pickled blob by its bytes. ``ep_info_buffer`` is
  unpickled with only ``collections.deque`` allowed, and compared entry by entry.
* anything else (the VecNormalize ``.pkl`` sidecars): by bytes.

A checkpoint hash (``*checkpoint_sha256``) is checked on each side against the file the field beside it names
(``checkpoint`` or ``selected`` in ``handoff_choice.json``, ``load_path`` or ``resume_load_path`` in
``stage_config.json``): it must be that file's sha256. Two such hashes that differ are then excused, the zips they
name being compared member by member on their own (a fresh-directory resume's parent zips by the parents' comparison).

A resume into a fresh directory (``identity_train.py --resume-from``) names the run it resumed from: give the two with
``--parent``. Strings are compared after one normalisation, each side with its own names: its run directory, its
parent run and its checkout root are replaced by placeholders, so a new run that resumed from the reference's parent
still differs. A resume's ``diagnostics.prior_<UTC>.npz`` copies are paired by their order. Every difference is
printed: it either matches an entry of ``VOLATILE`` (a named wall-clock, memory-address or provenance field, with the
reason) or is reported as REAL. Exit status 0 when there is no REAL difference.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import pickle
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

# (path regex, reason): the fields that differ between the two sides although the training is identical. Each is
# anchored to the fields seen to differ; anything else that differs is REAL.
VOLATILE = [
    (r"^models/[^:]+\.zip:data\.start_time$", "SB3's time.time_ns() at learn() start"),
    (r"^models/[^:]+\.zip:data\.ep_info_buffer\[\d+\]\.t$", "seconds since learn() start when the episode ended"),
    (
        r"^models/[^:]+\.zip:data\.(policy_class|rollout_buffer_class)\.\w+@addr$",
        "repr of a function or object: its memory address",
    ),
    (r"^models/[^:]+\.zip:<member timestamps>$", "zip member write times"),
    (r"^progress\.json:(wall_clock_s|steps_per_s|projected_finish|session_started_at|written_at)$", "wall clock"),
    (r"^stage_config\.json:(run\.duration_seconds|run\.resume_sessions\[\d+\]\.resumed_at)$", "wall clock"),
    (
        r"^stage_config\.json:(git_commit|run\.resume_sessions\[\d+\]\.git_commit)$",
        "the commit of each side's checkout",
    ),
    (r"^policy_probe\.npz:bank_build_seconds$", "wall clock"),
]
ADDR = re.compile(r"0x[0-9a-f]+")
ZIPINFO = ("compress_type", "flag_bits", "external_attr", "create_system", "create_version", "extract_version", "extra")
REAL, EXCUSED, NEW = [], [], []
# Per side: the run directory, the directory a relative load path is read from, and the json file being compared.
SIDES = [{}, {}]
HASH_SIBLING = {
    "checkpoint_sha256": ("checkpoint", "selected"),
    "parent_checkpoint_sha256": ("load_path",),
    "resume_checkpoint_sha256": ("resume_load_path",),
}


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


def norm(s, side):
    return SIDES[side]["norm_re"].sub(lambda m: SIDES[side]["norm_map"][m.group(0)], s)


def _named_file(side, sibling, value):
    """The file a hash's sibling field names on *side*: a handoff name beside the json, or a recorded load path."""
    if sibling == "selected":
        value = f"{value}.zip"
    candidates = [SIDES[side]["json_dir"] / value] if sibling in ("checkpoint", "selected") else []
    path = Path(value)
    candidates += [path] if path.is_absolute() else [SIDES[side]["cwd"] / path, SIDES[side]["run"].parent / path]
    return next((p for p in candidates if p.is_file()), None)


def check_hash(path, key, da, db):
    """A ``*checkpoint_sha256`` field: each side must be the sha256 of the file its sibling field names."""
    sibling = next((s for s in HASH_SIBLING[key] if s in da and s in db), None)
    if sibling is None:
        return REAL.append(f"{path}: no field beside it names the file it hashes")
    named = [_named_file(side, sibling, d[sibling]) for side, d in enumerate((da, db))]
    for side, (d, file) in enumerate(zip((da, db), named)):
        if file is None:
            return REAL.append(f"{path}: {sibling} {d[sibling]!r} names no file on the {('ref', 'new')[side]} side")
        if d[key] != "sha256:" + hashlib.sha256(file.read_bytes()).hexdigest():
            return REAL.append(f"{path}: not the sha256 of {file} on the {('ref', 'new')[side]} side")
    if da[key] != db[key]:
        EXCUSED.append(
            f"{path}: the file sha256 of {sibling} {da[sibling]!r} on each side (zips compared on their own)"
        )


def same_leaf(x, y):
    if type(x) is not type(y):
        return False
    return x == y if isinstance(x, (str, type(None))) else repr(x) == repr(y)


def cmp_value(a, b, path):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            return REAL.append(f"{path}: type {type(a).__name__} -> {type(b).__name__}")
        for k in a:
            child = f"{path}.{k}" if path[-1] != ":" else f"{path}{k}"
            if k not in b:
                REAL.append(f"{child}: missing in new")
            elif k in HASH_SIBLING:
                check_hash(child, k, a, b)
            else:
                cmp_value(a[k], b[k], child)
        NEW.extend(f"{path}.{k}" if path[-1] != ":" else f"{path}{k}" for k in b if k not in a)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return REAL.append(f"{path}: list {len(a)} -> {len(b) if isinstance(b, list) else type(b).__name__}")
        for i, (x, y) in enumerate(zip(a, b)):
            cmp_value(x, y, f"{path}[{i}]")
    else:
        x, y = (norm(a, 0), norm(b, 1)) if isinstance(a, str) and isinstance(b, str) else (a, b)
        if not same_leaf(x, y):
            addr_only = isinstance(x, str) and isinstance(y, str) and ADDR.sub("0x?", x) == ADDR.sub("0x?", y)
            classify(path, a, b, addr_only)


def same_array(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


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
            if not same_array(x, y):
                classify(f"{rel}:{k}", f"{x.dtype}{x.shape}", f"{y.dtype}{y.shape} (bytes differ)")
        NEW.extend(f"{rel}:{k}" for k in fb.files if k not in fa.files)


def cmp_csv(pa, pb, rel):
    with open(pa, newline="", encoding="utf-8") as h:
        ha, *ra = list(csv.reader(h))
    with open(pb, newline="", encoding="utf-8") as h:
        hb, *rb = list(csv.reader(h))
    if len(ra) != len(rb):
        return REAL.append(f"{rel}: rows {len(ra)} -> {len(rb)}")
    if hb[: len(ha)] != ha:
        return REAL.append(f"{rel}: the new header does not start with the reference's ({ha} -> {hb[: len(ha)]})")
    for i, c in enumerate(ha):
        bad = [r for r, (x, y) in enumerate(zip(ra, rb)) if x[i] != y[i]]
        if bad:
            classify(f"{rel}:{c}", f"{len(bad)} rows, first {ra[bad[0]][i]}", rb[bad[0]][i])
    NEW.extend(f"{rel}:{c}" for c in hb[len(ha) :])


def _flatten(tree, path=""):
    """``(path, leaf)`` pairs of a loaded ``.pth`` object: tensors and plain values in nested dicts and lists."""
    import torch

    if torch.is_tensor(tree) or not isinstance(tree, (dict, list, tuple)):
        return [(path, tree)]
    items = tree.items() if isinstance(tree, dict) else enumerate(tree)
    return [pair for key, value in items for pair in _flatten(value, f"{path}.{key}")]


def cmp_pth(x, y, where):
    import torch

    ta = torch.load(io.BytesIO(x), map_location="cpu", weights_only=True)
    tb = torch.load(io.BytesIO(y), map_location="cpu", weights_only=True)
    fa, fb = dict(_flatten(ta)), dict(_flatten(tb))
    if set(fa) != set(fb):
        REAL.append(f"{where}: entries {sorted(set(fa) ^ set(fb))}")
    for k in sorted(set(fa) & set(fb)):
        va, vb = fa[k], fb[k]
        if torch.is_tensor(va):
            eq = torch.is_tensor(vb) and same_array(va.detach().cpu().numpy(), vb.detach().cpu().numpy())
        else:
            eq = same_leaf(va, vb)
        if not eq:
            REAL.append(f"{where}{k}: differs")


def cmp_data(x, y, rel):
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
                    if ea.maxlen != eb.maxlen:
                        REAL.append(f"{rel}:data.ep_info_buffer: maxlen {ea.maxlen} -> {eb.maxlen}")
                    cmp_value([dict(e) for e in ea], [dict(e) for e in eb], f"{rel}:data.ep_info_buffer")
                else:
                    REAL.append(f"{rel}:data.{k}: pickled bytes differ")
            rest_a = {s: v for s, v in va.items() if s != ":serialized:"}
            rest_b = {s: v for s, v in vb.items() if s != ":serialized:"}
            cmp_value(rest_a, rest_b, f"{rel}:data.{k}")
        else:
            cmp_value(va, vb, f"{rel}:data.{k}")
    NEW.extend(f"{rel}:data.{k}" for k in db if k not in da)


def cmp_zip(pa, pb, rel):
    with zipfile.ZipFile(pa) as za, zipfile.ZipFile(pb) as zb:
        if za.namelist() != zb.namelist():
            REAL.append(f"{rel}: members {za.namelist()} -> {zb.namelist()}")
        common = [m for m in za.namelist() if m in zb.namelist()]
        for m in common:
            ia, ib = za.getinfo(m), zb.getinfo(m)
            moved = [f for f in ZIPINFO if getattr(ia, f) != getattr(ib, f)]
            if moved:
                REAL.append(f"{rel}:{m}: zip metadata {moved}")
        if any(za.getinfo(m).date_time != zb.getinfo(m).date_time for m in common):
            classify(f"{rel}:<member timestamps>", "", "")
        for m in common:
            x, y = za.read(m), zb.read(m)
            if x == y:
                continue
            if m.endswith(".pth"):
                cmp_pth(x, y, f"{rel}:{m}")
            elif m == "data":
                cmp_data(x, y, rel)
            else:
                REAL.append(f"{rel}:{m}: bytes differ")


def _side(run, parent, code):
    names = {code: "<CODE>", str(run): "<RUN>", run.name: "<RUN>"}
    if parent is not None:
        names.update({str(parent): "<PARENT>", parent.name: "<PARENT>"})
    # Each name only where it stands whole: not inside a longer name or path component.
    pattern = "|".join(rf"(?<![\w.-]){re.escape(k)}(?![\w.-])" for k in sorted(names, key=len, reverse=True))
    return {"run": run, "cwd": Path.cwd(), "norm_map": names, "norm_re": re.compile(pattern)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ref", help="the run on the old code")
    ap.add_argument("new", help="the same run on the new code")
    ap.add_argument(
        "--parent", nargs=2, metavar=("REF_PARENT", "NEW_PARENT"), help="the runs a fresh-directory resume resumed from"
    )
    args = ap.parse_args()
    ref, new = Path(args.ref).resolve(), Path(args.new).resolve()
    parents = tuple(Path(p).resolve() for p in args.parent) if args.parent else (None, None)
    da = json.loads((ref.parent / (ref.name + ".json")).read_text())
    db = json.loads((new.parent / (new.name + ".json")).read_text())
    SIDES[0].update(_side(ref, parents[0], da["code"]))
    SIDES[1].update(_side(new, parents[1], db["code"]))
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
            SIDES[0]["json_dir"], SIDES[1]["json_dir"] = pa.parent, pb.parent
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
    if args.parent:
        print(f"PARENTS {parents[0].name}  {parents[1].name}")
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
