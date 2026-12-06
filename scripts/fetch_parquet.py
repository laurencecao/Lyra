
#!/usr/bin/env python3
"""Fetch the parquet shards the build consumes, using aria2 multi-connection.

Why this exists: data.py's Hub stream reads parquet through HTTP range requests and
gets ~0.5-0.9 MB/s per stream on hf-mirror (measured), while aria2 -x8 on the same
host reached 75 MB/s (1.88 GB in 25 s). Once the shards are local, data.py reads
them with pyarrow at disk speed and the tokenizer pool becomes the limit.

Layout matches data.py's --local-dir convention:
    <dest>/<repo with / -> -->__<config>/*.parquet

Idempotent: aria2 continues partial files and skips completed ones by size.

  python scripts/fetch_parquet.py --dest /data/lyra/parquet
  python scripts/fetch_parquet.py --dest ... --only fineweb-edu
"""
import argparse
import subprocess
import sys
from pathlib import Path

# (repo, hub prefix, data.py config name, how many shards to take)
SOURCES = [
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/", "sample-10BT", 14),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/", "cosmopedia-v2", 12),
    ("HuggingFaceTB/smollm-corpus", "python-edu/", "python-edu", 12),
]
ENDPOINT = "https://hf-mirror.com"


def plan(only):
    from huggingface_hub import HfApi

    api = HfApi(endpoint=ENDPOINT)
    jobs = []
    for repo, prefix, config, limit in SOURCES:
        if only and config not in only:
            continue
        tree = api.list_repo_tree(repo, repo_type="dataset", recursive=True)
        files = [f for f in tree if getattr(f, "path", "").startswith(prefix)
                 and f.path.endswith(".parquet")]
        files.sort(key=lambda f: f.path)
        files = files[:limit]
        tag = repo.replace("/", "--") + "__" + config
        outdir = Path(args.dest) / tag
        outdir.mkdir(parents=True, exist_ok=True)
        for f in files:
            url = "%s/datasets/%s/resolve/main/%s" % (ENDPOINT, repo, f.path)
            jobs.append((url, outdir, Path(f.path).name, getattr(f, "size", None)))
    return jobs


def main():
    jobs = plan(set(args.only) if args.only else None)
    total = sum(j[3] or 0 for j in jobs)
    print("[fetch] %d shards, %.2f GB, dest=%s" % (len(jobs), total / 1e9, args.dest))

    listfile = Path(args.dest) / "aria2.txt"
    with open(listfile, "w", encoding="utf-8") as fh:
        for url, outdir, name, _ in jobs:
            fh.write(url + "\n")
            fh.write("  out=%s\n" % name)
            fh.write("  dir=%s\n" % outdir)

    cmd = ["aria2c", "-i", str(listfile), "-j", str(args.jobs), "-x", str(args.conn),
           "-s", str(args.conn), "-k", "4M", "--file-allocation=none",
           "--continue=true", "--auto-file-renaming=false", "--allow-overwrite=false",
           "--console-log-level=warn", "--summary-interval=15",
           "--max-tries=5", "--retry-wait=3"]
    print("[fetch] " + " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)

    missing = [(outdir / name, size) for _, outdir, name, size in jobs
               if not (outdir / name).exists()
               or (size and (outdir / name).stat().st_size != size)]
    got = sum((outdir / name).stat().st_size for _, outdir, name, _ in jobs
              if (outdir / name).exists())
    print("[fetch] rc=%d  on disk %.2f GB  incomplete=%d" % (rc, got / 1e9, len(missing)))
    for path, size in missing[:10]:
        print("   MISSING %s (%s bytes)" % (path, size))
    return 0 if not missing else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="/data/home/laurence/lyra/parquet")
    ap.add_argument("--jobs", type=int, default=4, help="files in flight")
    ap.add_argument("--conn", type=int, default=8, help="connections per file")
    ap.add_argument("--only", nargs="*", default=None, help="subset of config names")
    args = ap.parse_args()
    sys.exit(main())
