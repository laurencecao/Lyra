#!/usr/bin/env python3
"""Fetch codeparrot-clean shards and convert them to the parquet layout data.py expects.

Why: python-edu is 2 shards / 0.64 GB (~0.19B of our tokens), which cannot carry
the 10% code share of a 6.4B run. codeparrot-clean is the ungated alternative
(54 json.gz files, 12.8 GB, ~3.3 B/token with our 16k vocab).

Unlike fetch_parquet.py this needs a conversion step: the Hub serves json.gz
lines of {"content": ...}, data.py reads a parquet column. Output goes to
<dest>/codeparrot--codeparrot-clean__codeparrot-clean/*.parquet, matching
local_shards()' <repo with / -> -->__<config> convention.

  python scripts/fetch_codeparrot.py --dest /data/lyra/parquet --files 8
  python scripts/fetch_codeparrot.py --dest ... --files 8 --force

Idempotent: shards already converted are skipped; a partial download is resumed
by aria2 (-c). Each input file becomes one parquet part, converted in parallel
(one process per shard) because a serial pass over 8 x 245 MB is ~20 minutes.
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = "codeparrot/codeparrot-clean"
TAG = "codeparrot--codeparrot-clean__codeparrot-clean"
ENDPOINT = "https://hf-mirror.com"

CONVERT = r'''
import gzip, json, sys
import pyarrow as pa, pyarrow.parquet as pq
src, dst = sys.argv[1], sys.argv[2]
docs = []
with gzip.open(src, "rt", encoding="utf-8", errors="ignore") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        c = d.get("content") or ""
        if c:
            docs.append(c)
pq.write_table(pa.table({"content": pa.array(docs, pa.string())}), dst, compression="zstd")
print("%s docs=%d" % (dst, len(docs)))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="same dir passed to data.py --local-dir")
    ap.add_argument("--files", type=int, default=8,
                    help="how many json.gz shards to take (8 ~= 2.0 GB ~= 0.65B tokens)")
    ap.add_argument("--force", action="store_true", help="re-convert parts that already exist")
    args = ap.parse_args()

    dest = Path(args.dest)
    raw = dest / "_cc_raw"
    out = dest / TAG
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi
    api = HfApi(endpoint=ENDPOINT)
    paths = sorted(f.path for f in api.list_repo_tree(REPO, repo_type="dataset", recursive=True)
                   if f.path.endswith(".json.gz"))[: args.files]
    if not paths:
        sys.exit("[cc] no shards listed for %s" % REPO)
    print("[cc] %d shards from %s" % (len(paths), REPO))

    # aria2 rejects a bare URL list when the server hands back a content-hash
    # name, so pin the output name ourselves.
    urls = dest / "_cc_urls.txt"
    with open(urls, "w") as fh:
        for p in paths:
            fh.write("%s/datasets/%s/resolve/main/%s\n  out=%s\n"
                     % (ENDPOINT, REPO, p, p.replace("/", "_")))
    rc = subprocess.call(["aria2c", "-c", "-x8", "-s8", "-j4", "-k1M",
                          "--file-allocation=none", "--console-log-level=warn",
                          "-d", str(raw), "-i", str(urls)])
    if rc not in (0, None):
        print("[cc] aria2 exit %s (partial files keep their .aria2 control file)" % rc)

    todo = []
    for i, p in enumerate(paths):
        dst = out / ("part-%03d.parquet" % i)
        if dst.exists() and not args.force:
            continue
        src = raw / p.replace("/", "_")
        if not src.exists():
            print("[cc] missing %s -- rerun to resume the download" % src)
            continue
        todo.append((src, dst))

    procs = []
    for i, (src, dst) in enumerate(todo):
        log = out.parent / ("_cc_conv_%03d.log" % i)
        procs.append((subprocess.Popen([sys.executable, "-c", CONVERT, str(src), str(dst)],
                                       stdout=open(log, "w"), stderr=subprocess.STDOUT), dst, log))
    for p, dst, log in procs:
        p.wait()
        print("[cc] %s -> %s (rc=%s)" % (dst.name, log.name, p.returncode))
    print("[cc] done: %d parquet parts under %s" % (len(list(out.glob("*.parquet"))), out))


if __name__ == "__main__":
    main()
