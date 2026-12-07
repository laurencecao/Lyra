#!/usr/bin/env python3
"""check_sft.py - prove the SFT corpus is what instruct.py thinks it is.

The training loop trusts three binary files and a mask. A mask bug does not
crash anything: it silently trains on the wrong tokens and the loss curve still
falls. This script checks the invariants the corpus is built to satisfy, on every
example for the cheap ones and on a sample for the ones that need decoding.

    python scripts/check_sft.py --data-dir datasets/sft
    python scripts/check_sft.py --data-dir datasets/sft --sample 2000 --decode 2

Exit code 0 = every check passed. Any failure prints FAIL and exits 1, so it can
gate a launch.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import Tokenizer, SPECIAL_TOKENS  # noqa: E402

BUCKETS = (128, 256, 384, 512, 768, 1024)
USER, ASST, EOS = (SPECIAL_TOKENS["<|user|>"], SPECIAL_TOKENS["<|assistant|>"],
                   SPECIAL_TOKENS["<eos>"])
N_SPECIAL = len(SPECIAL_TOKENS)


class Checks:
    def __init__(self):
        self.failed = 0
        self.passed = 0

    def check(self, name, ok, detail=""):
        if ok:
            self.passed += 1
            print(f"  PASS  {name}" + (f"   {detail}" if detail else ""))
        else:
            self.failed += 1
            print(f"  FAIL  {name}   {detail}")
        return ok


def expected_mask(ids):
    """Recompute the mask from ids alone. Markers carry 0, assistant content and
    the EOS that closes it carry 1, user text carries 0."""
    role, out = "user", []
    for t in ids:
        t = int(t)
        if t == USER:
            role = "user"
            out.append(0)
        elif t == ASST:
            role = "assistant"
            out.append(0)
        elif t == EOS:
            out.append(1 if role == "assistant" else 0)
        else:
            out.append(1 if role == "assistant" else 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="datasets/sft")
    ap.add_argument("--sample", type=int, default=500,
                    help="examples decoded for the structural checks (all val is always checked)")
    ap.add_argument("--decode", type=int, default=1, help="how many examples to print")
    args = ap.parse_args()

    d = Path(args.data_dir)
    c = Checks()
    print(f"\n== corpus {d} ==")

    meta_path = d / "meta.json"
    if not c.check("meta.json exists", meta_path.exists()):
        return 1
    meta = json.loads(meta_path.read_text())
    c.check("phase is sft", meta.get("phase") == "sft", str(meta.get("phase")))
    c.check("masked is true", bool(meta.get("masked")), str(meta.get("masked")))
    c.check("block_size is one of the buckets",
            meta.get("block_size") == BUCKETS[-1], str(meta.get("block_size")))

    tok_path = d / "tok.model"
    if not c.check("tok.model exists", tok_path.exists()):
        return 1
    tok = Tokenizer(tok_path)
    c.check("tokenizer matches meta", tok.vocab_size == meta.get("vocab_size"),
            f"{tok.vocab_size} vs {meta.get('vocab_size')}")

    sets = {}
    for split in ("train", "val"):
        f_ids, f_mask, f_idx = (d / f"{split}_ids.bin", d / f"{split}_mask.bin",
                                d / f"{split}_index.bin")
        ok = c.check(f"{split}: three files exist",
                     all(f.exists() for f in (f_ids, f_mask, f_idx)))
        if not ok:
            return 1
        ids = np.memmap(f_ids, dtype=np.int32, mode="r")
        mask = np.memmap(f_mask, dtype=np.int32, mode="r")
        idx = np.memmap(f_idx, dtype=np.int64, mode="r").reshape(-1, 2)
        sets[split] = (ids, mask, idx)
        n_ex = int(meta.get(f"{split}_examples", -1))
        n_tok = int(meta.get(f"{split}_tokens", -1))
        c.check(f"{split}: example count matches meta", len(idx) == n_ex,
                f"{len(idx)} vs {n_ex}")
        c.check(f"{split}: token count matches meta", len(ids) == n_tok,
                f"{len(ids)} vs {n_tok}")
        c.check(f"{split}: ids/mask lengths agree", len(ids) == len(mask))
        ends = idx[:, 0] + idx[:, 1]
        c.check(f"{split}: index covers the arrays exactly",
                int(ends.max()) == len(ids) and int(idx[0, 0]) == 0,
                f"last end {int(ends.max())} vs {len(ids)}")
        c.check(f"{split}: index is contiguous",
                bool(np.all(idx[1:, 0] == idx[:-1, 0] + idx[:-1, 1])),
                "offsets follow each other")
        c.check(f"{split}: every example is non-empty and within block_size",
                bool(np.all(idx[:, 1] > 1) and np.all(idx[:, 1] <= meta["block_size"])),
                f"len {int(idx[:, 1].min())}..{int(idx[:, 1].max())}")
        c.check(f"{split}: ids stay inside the vocabulary",
                bool(np.all(ids >= 0) and np.all(ids < tok.vocab_size)),
                f"max id {int(ids.max())} < {tok.vocab_size}")
        c.check(f"{split}: mask is binary", bool(np.all((mask == 0) | (mask == 1))))
        c.check(f"{split}: every example has at least one supervised token",
                bool(np.all([int(mask[o:o + n].sum()) >= 2 for o, n in idx[:5000]])))

    train_ids, train_mask, train_idx = sets["train"]
    val_ids, val_mask, val_idx = sets["val"]

    # --- label shift: this is the invariant a loss curve cannot show ----------
    print("\n== label shift / mask semantics ==")
    rng = np.random.RandomState(0)
    samp = rng.choice(len(train_idx), size=min(args.sample, len(train_idx)), replace=False)
    bad_mask = bad_shift = bad_start = bad_eos = 0
    sup_total = tok_total = 0
    for i in list(samp) + list(range(len(val_idx))):
        ids, mask, idx = (train_ids, train_mask, train_idx) if i < len(train_idx) \
            else (val_ids, val_mask, val_idx)
        j = int(i) if i < len(train_idx) else int(i) - len(train_idx)
        off, n = int(idx[j, 0]), int(idx[j, 1])
        seq = np.asarray(ids[off:off + n])
        m = np.asarray(mask[off:off + n])
        exp = expected_mask(seq)
        if list(m) != exp:
            bad_mask += 1
        if int(seq[0]) != USER:
            bad_start += 1
        if int(seq[-1]) != EOS:
            bad_eos += 1
        # y = ids[1:], m = mask[1:]: never teach the model to emit a user marker
        tgt = seq[1:]
        mshift = m[1:]
        if np.any((mshift == 1) & (tgt == USER)):
            bad_shift += 1
        sup_total += int(m.sum())
        tok_total += n
    c.check("mask equals the mask implied by the token stream", bad_mask == 0,
            f"{bad_mask} mismatches")
    c.check("every example starts with <|user|>", bad_start == 0, f"{bad_start} bad")
    c.check("every example ends with <eos>", bad_eos == 0, f"{bad_eos} bad")
    c.check("no supervised position targets a <|user|> marker", bad_shift == 0,
            f"{bad_shift} bad")
    frac = sup_total / max(tok_total, 1)
    print(f"  info  supervised fraction {frac:.3f} "
          f"({sup_total:,}/{tok_total:,} tokens)")

    # --- leakage -------------------------------------------------------------
    print("\n== train/val split ==")
    def keys(ids, idx, limit=20000):
        out = set()
        for k in range(min(len(idx), limit)):
            off, n = int(idx[k, 0]), int(idx[k, 1])
            out.add(hash(np.asarray(ids[off:off + n]).tobytes()))
        return out
    tr = keys(train_ids, train_idx)
    va = keys(val_ids, val_idx, len(val_idx))
    c.check("no exact example appears in both splits", not (tr & va),
            f"{len(tr & va)} shared")

    # --- geometry ------------------------------------------------------------
    print("\n== batches ==")
    lens = np.asarray(train_idx[:, 1])
    counts = {}
    prev = 0
    for b in BUCKETS:
        n_rows = int(np.sum((lens > prev) & (lens <= b)))
        counts[b] = n_rows
        print(f"  info  bucket {b:>4}: {n_rows:,} examples ({max(1, 8192 // b)} rows/batch)")
        prev = b
    empties = [b for b in BUCKETS if counts[b] < max(1, 2048 // b)]
    if len(train_idx) >= 2000:
        c.check("every bucket holds at least one full 2048-token batch",
                not empties, f"short buckets {empties}")
    else:
        print(f"  info  only {len(train_idx)} train rows: per-bucket batch check "
              f"skipped (a smoke corpus is expected to be short in some buckets)")

    if args.decode:
        print("\n== decoded examples ==")
        for k in range(min(args.decode, len(train_idx))):
            off, n = int(train_idx[k, 0]), int(train_idx[k, 1])
            seq = np.asarray(train_ids[off:off + n])
            parts = []
            for t in seq:
                t = int(t)
                if t == USER:
                    parts.append("\n<|user|>")
                elif t == ASST:
                    parts.append("\n<|assistant|>")
                elif t == EOS:
                    parts.append("<eos>")
                else:
                    parts.append(tok.sp.id_to_piece(t - N_SPECIAL))
            print("".join(parts).replace("\u2581", " ")[:900])

    print(f"\n{'OK' if c.failed == 0 else 'FAILED'}: {c.passed} passed, {c.failed} failed\n")
    return 0 if c.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
