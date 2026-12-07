# instruct.py - Lyra SFT-1 SECOND VOICE
"""Supervised fine-tuning: turn the pretrained base into an assistant.

The loss mask keeps only the second voice in each exchange. Role markers and
user text carry weight zero; assistant content and its terminating EOS carry
weight one. That EOS target is what stops the base model's habit of answering
and then drifting into more document text.

Batches are length-bucketed with one example per row and padding masked out.
Packing several examples into one row would need block-diagonal attention,
which Lyra's causal SDPA path does not support, so rows stay isolated.
"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np

# Imported before torch on purpose, same reason as train.py: Comet reads the
# environment at import time and warns if torch got there first. A missing
# package is not an error — the tracker degrades to a no-op.
try:
    import comet_ml  # noqa: F401
except Exception:
    comet_ml = None

_ALLOC_CONF = (os.environ.get("PYTORCH_ALLOC_CONF")
               or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
               or "expandable_segments:True")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _ALLOC_CONF
os.environ["PYTORCH_ALLOC_CONF"] = _ALLOC_CONF

import torch
import torch.nn.functional as F

try:  # torch >= 2.9 warns about the old allocator variable; only CUDA init reads it
    if tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 9):
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
except Exception:
    pass

try:
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"
except Exception:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

from data import Tokenizer, SPECIAL_TOKENS
from model import GPT, GPTConfig


def _comet_configured():
    """A key in the env or in ~/.comet.config turns logging on; offline mode
    needs no key because the zip is uploaded later. Same rule as train.py."""
    if os.environ.get("COMET_MODE") == "offline":
        return True
    if os.environ.get("COMET_API_KEY"):
        return True
    try:
        from comet_ml.config import get_config
        return bool(get_config("comet.api_key"))
    except Exception:
        return False


class SftCometTracker:
    """Comet ML logging for SFT, on by default whenever a key is present.

    Three rules, all of them about not letting telemetry cost a run:
      - no comet_ml, no key -> print one line and carry on locally;
      - any SDK error disables it once instead of raising into the loop;
      - training points are sampled (--comet-every), eval points always land.

    A separate class from train.py's on purpose: SFT's loss is masked, so every
    token count has to be reported twice (all positions vs supervised ones), and
    the batch geometry changes with the length bucket — neither of which the
    pretraining tracker knows about.
    """

    def __init__(self, args, cfg, params, meta, base_info, total, warmup,
                 device, val_base=None, bucket_counts=None):
        self.exp, self.every = None, max(1, args.comet_every)
        self.t0 = time.time()
        if args.no_comet:
            print("[comet] disabled by --no-comet")
            return
        if comet_ml is None:
            print("[comet] comet_ml not installed; logging stays local "
                  "(pip install comet_ml)")
            return
        if not _comet_configured():
            print("[comet] no API key in COMET_API_KEY or ~/.comet.config; "
                  "logging stays local")
            return
        name = args.comet_name or (f"sft-{args.hw or 'custom'}"
                                   f"-mt{args.micro_tokens}a{args.accum_steps}"
                                   f"-{time.strftime('%m%d-%H%M')}")
        kw = dict(project_name=args.comet_project, auto_metric_logging=False,
                  auto_param_logging=False, parse_args=False,
                  auto_output_logging="simple")
        if args.comet_workspace:
            kw["workspace"] = args.comet_workspace
        offline_dir = os.environ.get("COMET_OFFLINE_DIRECTORY")
        if not offline_dir and os.environ.get("COMET_MODE") == "offline":
            offline_dir = "offline"
        exp_cls = comet_ml.Experiment
        if offline_dir:
            exp_cls = getattr(comet_ml, "OfflineExperiment", comet_ml.Experiment)
            kw["offline_directory"] = offline_dir
        try:
            self.exp = exp_cls(**kw)
            self.exp.set_name(name)
            if args.comet_tags:
                self.exp.add_tags([t.strip() for t in args.comet_tags.split(",") if t.strip()])
            gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
            # --- what the run is ---------------------------------------------
            self.exp.log_parameters({
                "phase": "sft", "designation": meta.get("designation", ""),
                "hw": str(args.hw), "micro_tokens": args.micro_tokens,
                "accum_steps": args.accum_steps,
                "tokens_per_step": args.micro_tokens * args.accum_steps,
                "checkpoint": args.checkpoint, "compile": not args.no_compile,
                "lr": args.lr, "min_lr": args.lr / 10, "epochs": args.epochs,
                "max_steps": total, "warmup": warmup,
                "warmup_frac": args.warmup_frac, "eval_every": args.eval_every,
                "eval_batches": args.eval_batches, "log_every": args.log_every,
                "comet_every": args.comet_every,
                "comet_layer_every": args.comet_layer_every, "seed": args.seed,
                "params": params, "n_layer": cfg.n_layer, "n_embd": cfg.n_embd,
                "n_head": cfg.n_head, "vocab_size": cfg.vocab_size,
                "block_size_cfg": cfg.block_size,
                "block_size_data": meta.get("block_size"),
                "masked": bool(meta.get("masked")),
            })
            # --- where it starts from ----------------------------------------
            base_params = {
                "base_path": args.base,
                "base_step": base_info.get("step"),
                "base_phase": base_info.get("phase", "pretrain"),
                "base_val": base_info.get("best_val"),
                "val_base": val_base,
            }
            self.exp.log_parameters({k: v for k, v in base_params.items()
                                     if v is not None})
            # --- the corpus ---------------------------------------------------
            train_ex = meta.get("train_examples") or 0
            val_ex = meta.get("val_examples") or 0
            train_tok = meta.get("train_tokens") or 0
            asst_tok = meta.get("train_assistant_tokens") or 0
            data_params = {
                "train_examples": train_ex, "val_examples": val_ex,
                "train_tokens": train_tok,
                "train_assistant_tokens": asst_tok,
                "val_tokens": meta.get("val_tokens"),
                "val_assistant_tokens": meta.get("val_assistant_tokens"),
                "assistant_frac": round(asst_tok / train_tok, 5) if train_tok else None,
                "tokenizer_from": meta.get("tokenizer_from", ""),
            }
            self.exp.log_parameters({k: v for k, v in data_params.items()
                                     if v is not None})
            for src in (meta.get("sources") or {}).items():
                sname, sdata = src
                if isinstance(sdata, dict):
                    self.exp.log_parameter(f"src_{sname}_kept", sdata.get("kept"))
                    self.exp.log_parameter(f"share_{sname}",
                                           round(float(sdata.get("share") or 0), 4))
            for w in (meta.get("buckets") or []):
                self.exp.log_parameter(f"bucket_{w}", int((bucket_counts or {}).get(w, 0)))
            others = {
                "gpu": gpu, "torch": torch.__version__, "cuda": str(torch.version.cuda),
                "hostname": os.uname().nodename, "cpu_count": os.cpu_count(),
                "dtype": "bf16-autocast", "data_dir": args.data_dir,
                "ckpt_dir": args.ckpt_dir,
                "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
                if device.type == "cuda" else 0.0,
            }
            try:
                others["driver"] = open("/proc/driver/nvidia/version").readline().strip()
            except OSError:
                pass
            self.exp.log_others({k: str(v) for k, v in others.items()})
            self.exp.log_system_info("run.command", " ".join(sys.argv))
            print(f"[comet] logging to {args.comet_project}/{name}")
        except Exception as e:  # noqa: BLE001 - telemetry must not stop training
            print(f"[comet] unavailable ({type(e).__name__}: {e}); logging stays local")
            self.exp = None

    @property
    def on(self):
        return self.exp is not None

    def _kill(self, e):
        print(f"[comet] disabled after error ({type(e).__name__}: {e})")
        self.exp = None

    def metrics(self, step, force=False, **vals):
        if self.exp is None:
            return
        if not force and step % self.every:
            return
        try:
            self.exp.log_metrics({k: float(v) for k, v in vals.items() if v is not None},
                                 step=int(step))
        except Exception as e:  # noqa: BLE001
            self._kill(e)

    def text(self, label, body):
        if self.exp is None:
            return
        try:
            self.exp.log_text(body, metadata={"label": label})
        except Exception:
            try:
                self.exp.log_other(label, body[:4000])
            except Exception as e:  # noqa: BLE001
                self._kill(e)

    def layer_series(self, step, prefix, tensors):
        """One metric per tensor under a shared prefix so Comet draws one chart."""
        if self.exp is None or not tensors:
            return
        try:
            self.exp.log_metrics({k: float(v) for k, v in tensors.items()},
                                 prefix=prefix, step=int(step))
        except Exception as e:  # noqa: BLE001
            self._kill(e)

    def hist(self, step, name, values):
        if self.exp is None or not values:
            return
        try:
            self.exp.log_histogram_3d([float(v) for v in values], name=name, step=int(step))
        except Exception as e:  # noqa: BLE001
            self._kill(e)

    def param(self, key, value):
        if self.exp is None or value is None:
            return
        try:
            self.exp.log_parameter(key, value)
        except Exception as e:  # noqa: BLE001
            self._kill(e)

    def code(self, path):
        if self.exp is None:
            return
        try:
            self.exp.log_code(path)
        except Exception:
            pass

    def asset(self, path, name=None):
        if self.exp is None or not os.path.exists(path):
            return
        try:
            self.exp.log_asset(path, file_name=name or os.path.basename(path))
        except Exception:
            pass

    def wall(self):
        return time.time() - self.t0

    def end(self):
        if self.exp is not None:
            try:
                self.exp.end()
            except Exception:
                pass
            self.exp = None


def layer_norms(model, kind="grad"):
    """Per-tensor L2 norm keyed by a short layer name (same key shape as train.py,
    so an SFT chart sits next to the pretraining one without renaming)."""
    out = {}
    for name, prm in model.named_parameters():
        t = prm.grad if kind == "grad" else prm.data
        if t is None:
            continue
        short = (name.replace("blocks.", "b").replace("transformer.", "")
                 .replace(".weight", "").replace(".bias", ".b"))
        out[short] = round(float(t.detach().norm()), 6)
    return out


def raw_model(m):
    return getattr(m, "_orig_mod", m)


def preview_text(dataset, tok, meta, n=3):
    """A few training examples exactly as the model sees them: markers named and
    supervised spans listed, so a mask bug is visible in the experiment on day
    one instead of being inferred from a loss curve on day three."""
    names = {SPECIAL_TOKENS["<|user|>"]: "\n<|user|>",
             SPECIAL_TOKENS["<|assistant|>"]: "\n<|assistant|>",
             SPECIAL_TOKENS["<eos>"]: "<eos>"}
    n_special = len(SPECIAL_TOKENS)
    out = [f"vocab {tok.vocab_size} · masked {meta.get('masked')} · "
           f"block {meta.get('block_size')} · train {meta.get('train_examples')} ex"]
    for i in range(min(n, len(dataset))):
        ids, mask = dataset.get(i)
        parts, runs, cur, start = [], [], None, 0
        for j in range(len(ids)):
            t, mv = int(ids[j]), int(mask[j])
            parts.append(names.get(t) or tok.sp.id_to_piece(t - n_special))
            if mv != cur:
                if cur is not None:
                    runs.append((cur, start, j - 1))
                cur, start = mv, j
        if cur is not None:
            runs.append((cur, start, len(ids) - 1))
        body = "".join(parts).replace("\u2581", " ")
        sup = [f"{a}-{b}" for v, a, b in runs if v == 1]
        out.append(f"\n--- example {i} · {len(ids)} tokens · "
                   f"supervised {int(mask.sum())} · loss spans {', '.join(sup) or 'NONE'}"
                   f"\n{body[:1500]}")
    return "\n".join(out)


RESET = "\033[0m"; BOLD = "\033[1m"
def fg(n): return f"\033[38;5;{n}m"
def bg(n): return f"\033[48;5;{n}m"

VIOLET, INK, DIMINK, FAINT = 99, 252, 244, 240
GREEN, YELLOW, RED, PANEL = 77, 214, 196, 238
STRIDES = {"none": 0, "selective": 2, "full": 1}

# SFT presets. Tokens per optimizer step stays at 8,192 (= micro-tokens x accum),
# so the LR keeps its meaning; a bigger card takes it in one micro-batch.
SFT_HW = {
    "3060ti":  dict(micro_tokens=2048, accum_steps=4),
    "5090":    dict(micro_tokens=8192, accum_steps=1),
    "a100-40": dict(micro_tokens=8192, accum_steps=1),
    "a100-80": dict(micro_tokens=8192, accum_steps=1),
}
# must match sft_data.py: snapping to these ceilings gives six static shapes
BUCKETS = (128, 256, 384, 512, 768, 1024)
ANSI_RE = re.compile(r"\033\[[0-9;]*m")
SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"

PROBES = [
    "Hello!",
    "What is the capital of France?",
    "Who are you?",
    "Explain gravity in one sentence.",
]


def vislen(s): return len(ANSI_RE.sub("", s))
def pad(s, w):
    gap = w - vislen(s)
    return s + " " * gap if gap > 0 else s


def sparkline(vals, width=28):
    vals = list(vals)[-width:]
    if len(vals) < 2:
        return fg(DIMINK) + "·" * width + RESET
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return fg(VIOLET) + "".join(BLOCKS[max(0, min(7, int((v - lo) / rng * 7)))] for v in vals) + RESET


def bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    filled = frac * width
    full = int(filled)
    parts = " ▏▎▍▌▋▊▉█"
    s = "█" * full
    if full < width:
        s += parts[int((filled - full) * 8)]
        s += "░" * (width - full - 1)
    return s


def vram_info(frac):
    if frac < 0.85: return GREEN, "NORMAL"
    if frac < 0.95: return YELLOW, "HIGH"
    return RED, "CRITICAL"


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


class Dashboard:
    def __init__(self, cfg, params, total_steps, tag, enabled=True):
        self.cfg, self.params, self.total, self.tag = cfg, params, total_steps, tag
        self.enabled = enabled
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=max(10, self.W - 38))
        self.frame = 0
        self.sample = ""
        self.t0 = time.time()
        if enabled:
            sys.stdout.write("\033[?1049h\033[2J\033[?25l"); sys.stdout.flush()

    def panel(self, title, body):
        W = self.W
        rows = [fg(PANEL) + "╭" + fg(VIOLET) + BOLD + f"─{title} " + RESET
                + fg(PANEL) + "─" * max(0, W - 4 - len(title)) + "╮" + RESET]
        for line in body:
            rows.append(fg(PANEL) + "│" + RESET + pad(line, W - 2) + fg(PANEL) + "│" + RESET)
        rows.append(fg(PANEL) + "╰" + "─" * (W - 2) + "╯" + RESET)
        return rows

    def draw(self, st, loss, val, best, lr, eps, vgb, vlive, vresv, vtotal, bucket, bs):
        if not self.enabled:
            return
        self.frame += 1
        W = self.W; bw = W - 38
        spin = fg(VIOLET) + SPIN[self.frame % len(SPIN)] + RESET
        frac = st / self.total if self.total else 0
        rows = self.panel(f" LYRA SFT-1 · {self.cfg.n_layer}L/{self.cfg.n_head}H ", [
            f"{fg(DIMINK)}params{RESET} {fg(INK)}{self.params/1e6:.1f}M{RESET}   "
            f"{fg(DIMINK)}vocab{RESET} {fg(INK)}{self.cfg.vocab_size}{RESET}   "
            f"{fg(DIMINK)}lr{RESET} {fg(INK)}{lr:.2e}{RESET}   {fg(DIMINK)}{self.tag}{RESET}"])
        rows += self.panel(" PROGRESS ", [
            f"{fg(VIOLET)}{bar(frac, bw)}{RESET} {fg(INK)}{frac*100:5.1f}%{RESET}",
            f"{spin} {fg(INK)}step {st:,}/{self.total:,}{RESET}   "
            f"{fg(DIMINK)}examples{RESET} {fg(INK)}{eps:,}{RESET}   "
            f"{fg(DIMINK)}batch{RESET} {fg(INK)}{bs}@{bucket}{RESET}   "
            f"{fg(DIMINK)}ETA{RESET} {fg(INK)}{fmt_time((self.total-st)*max(time.time()-self.t0,1)/max(st,1))}{RESET}"])
        lc = GREEN if loss < 2.0 else (YELLOW if loss < 3.5 else RED)
        vs = f"{fg(INK)}{val:.4f}{RESET}" if val is not None else fg(FAINT) + "  —  " + RESET
        rows += self.panel(" METRICS ", [
            f"{fg(DIMINK)}loss    {RESET} {fg(lc)}{BOLD}{loss:.4f}{RESET}   {sparkline(self.hist, W - 38)}",
            f"{fg(DIMINK)}val     {RESET} {vs}   {fg(DIMINK)}best{RESET} {fg(INK)}{best:.4f}{RESET}"])
        vc, label = vram_info(vgb / vtotal if vtotal else 0)
        rows += self.panel(" VRAM ", [
            f"{fg(vc)}{bar(vgb/vtotal if vtotal else 0, bw)}{RESET} {fg(vc)}{BOLD}{vgb:.2f}{RESET}"
            f"{fg(DIMINK)}/{vtotal:.2f} GB device{RESET}",
            f"{fg(vc)}{BOLD}● {label}{RESET}  {fg(FAINT)}live {vlive:.2f} · reserved {vresv:.2f} GB{RESET}"])
        if self.sample:
            s = self.sample.replace("\n", " ")[: (W - 4) * 3]
            rows += self.panel(" ASSISTANT ", [fg(DIMINK) + s[i:i + W - 4] + RESET
                                               for i in range(0, len(s), W - 4)] or [""])
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n"); sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()


class SftSet:
    """Memmapped examples with an (offset, length) index, grouped by bucket."""
    def __init__(self, out_dir, split):
        self.ids = np.memmap(Path(out_dir) / f"{split}_ids.bin", dtype=np.int32, mode="r")
        self.mask = np.memmap(Path(out_dir) / f"{split}_mask.bin", dtype=np.int32, mode="r")
        idx = np.memmap(Path(out_dir) / f"{split}_index.bin", dtype=np.int64, mode="r")
        self.index = idx.reshape(-1, 2)
        self.buckets = defaultdict(list)
        for i, (_, n) in enumerate(self.index):
            # ceiling, not exact length: exact lengths produced hundreds of
            # one-off shapes, thrashed the compile cache, and dropped every
            # group smaller than its own batch size
            w = next((b for b in BUCKETS if b >= int(n)), BUCKETS[-1])
            self.buckets[w].append(i)

    def __len__(self):
        return len(self.index)

    def get(self, i):
        off, n = self.index[i]
        return self.ids[off:off + n], self.mask[off:off + n]


class BatchBuilder:
    """One example per row, right-padded. Buffers cached per (rows, width) so
    every tensor handed to the model is contiguous. A strided slice of one big
    buffer makes inductor insert copies and multiply its stride guards."""
    def __init__(self, dataset, device):
        self.ds = dataset
        self.device = device
        self.cache = {}

    def _buf(self, b, width):
        key = (b, width)
        if key not in self.cache:
            h = [torch.zeros((b, width), dtype=torch.long).pin_memory() for _ in range(3)]
            d = [torch.zeros((b, width), dtype=torch.long, device=self.device) for _ in range(3)]
            self.cache[key] = (h, d)
        return self.cache[key]

    def build(self, rows, width):
        b = len(rows)
        (hx, hy, hm), (dx, dy, dm) = self._buf(b, width)
        hx.zero_(); hy.zero_(); hm.zero_()
        hxn, hyn, hmn = hx.numpy(), hy.numpy(), hm.numpy()
        valid = sup = 0
        for j, i in enumerate(rows):
            ids, mask = self.ds.get(i)
            n = len(ids)
            # targets shift by one; the final EOS is the last supervised position
            hxn[j, :n - 1] = ids[:-1]
            hyn[j, :n - 1] = ids[1:]
            hmn[j, :n - 1] = mask[1:]
            valid += n - 1
            sup += int(mask[1:].sum())
        dx.copy_(hx, non_blocking=True)
        dy.copy_(hy, non_blocking=True)
        dm.copy_(hm, non_blocking=True)
        # geometry, so the log can separate "the batch got wider" from "the model
        # got worse": a bucket mix shift moves the mean loss on its own
        stats = {"rows": b, "width": width, "valid": valid, "sup": sup,
                 "slots": b * width}
        return dx, dy, dm, stats


def ce_loss(logits, targets, mask, chunk=1024):
    bt = logits.shape[0] * logits.shape[1]
    lg, tg = logits.reshape(bt, -1), targets.reshape(bt)
    m = mask.reshape(bt).float()
    acc = torch.zeros((), device=logits.device, dtype=torch.float32)
    for i in range(0, bt, chunk):
        ce = F.cross_entropy(lg[i:i + chunk].float(), tg[i:i + chunk], reduction="none")
        acc = acc + (ce * m[i:i + chunk]).sum()
    return acc / m.sum().clamp(min=1.0)


def get_lr(step, warmup, total, hi, lo):
    if step < warmup:
        return hi * (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(1, total - warmup)
    return lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * min(p, 1.0)))


def epoch_batches(dataset, micro_tokens, rng):
    """Yield (rows, width). Batch size derives from bucket width so the token
    footprint per micro-batch stays roughly constant across shapes."""
    order = []
    for width, idxs in dataset.buckets.items():
        rows = list(idxs)
        rng.shuffle(rows)
        bs = max(1, micro_tokens // width)
        for k in range(0, len(rows) - bs + 1, bs):
            order.append((rows[k:k + bs], width))
    rng.shuffle(order)
    return order


@torch.no_grad()
def respond(model, tok, prompt, device, max_new=110, temperature=0.7, top_k=40, penalty=1.15):
    """Local sampler so this file does not depend on model.generate's signature."""
    ids = tok.encode(f"<|user|>{prompt}<|assistant|>")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    stop = {tok.eos_token_id, tok.user_token_id}
    out = []
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    for _ in range(max_new):
        ctx = idx[:, -model.cfg.block_size:]
        with amp:
            logits, _ = model(ctx)
        s = logits[0, -1, :].float()
        if penalty != 1.0:
            seen = torch.unique(idx[0])
            v = s[seen]
            s[seen] = torch.where(v > 0, v / penalty, v * penalty)
        s = s / max(temperature, 1e-6)
        if top_k:
            kth = torch.topk(s, min(top_k, s.size(-1))).values[-1]
            s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
        nxt = torch.multinomial(F.softmax(s, dim=-1), num_samples=1)
        tid = int(nxt.item())
        if tid in stop:
            break
        out.append(tid)
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    return tok.decode(out).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/sft")
    p.add_argument("--base", default="checkpoints/pretrain/best.pt")
    p.add_argument("--ckpt-dir", default="checkpoints/instruct")
    # 2048 not 4096: SFT adds masked-CE temporaries on top of the pretrain
    # footprint, and full checkpointing is the only stride proven on this card.
    # --hw raises micro-tokens and drops accumulation; tokens/step stays 8192.
    p.add_argument("--hw", choices=sorted(SFT_HW), default=None)
    p.add_argument("--micro-tokens", type=int, default=None)
    p.add_argument("--accum-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--checkpoint", choices=list(STRIDES), default="full")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--eval-batches", type=int, default=12,
                   help="validation batches per eval; raise it for the real run")
    p.add_argument("--no-comet", action="store_true",
                   help="disable Comet ML (default: on when a key is present)")
    p.add_argument("--comet-project", default=os.environ.get("COMET_PROJECT", "lyra"))
    p.add_argument("--comet-workspace", default=os.environ.get("COMET_WORKSPACE", ""))
    p.add_argument("--comet-name", default=os.environ.get("COMET_NAME", ""),
                   help="experiment name; default sft-<hw>-mt<micro>a<accum>-<time>")
    p.add_argument("--comet-tags", default=os.environ.get("COMET_TAGS", ""))
    p.add_argument("--comet-every", type=int, default=10,
                   help="one training point per N optimizer steps (eval always logs)")
    p.add_argument("--comet-layer-every", type=int, default=50,
                   help="one per-layer grad/weight snapshot per N steps")
    args = p.parse_args()

    base = SFT_HW.get(args.hw, dict(micro_tokens=2048, accum_steps=4))
    args.micro_tokens = args.micro_tokens if args.micro_tokens is not None else base["micro_tokens"]
    args.accum_steps = args.accum_steps if args.accum_steps is not None else base["accum_steps"]
    if args.micro_tokens < 256 or args.accum_steps < 1:
        p.error("--micro-tokens must be >= 256 and --accum-steps >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    py_rng = __import__("random").Random(args.seed)

    with open(f"{args.data_dir}/meta.json") as f:
        meta = json.load(f)
    if not meta.get("masked"):
        raise SystemExit("meta says unmasked; run sft_data.py, not data.py, for this dir")

    base = torch.load(args.base, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**base["cfg"])
    if cfg.vocab_size != meta["vocab_size"]:
        raise SystemExit(f"vocab mismatch: base {cfg.vocab_size} vs data {meta['vocab_size']}. "
                         "SFT must reuse the pretrain tokenizer.")

    if int(meta.get("block_size") or cfg.block_size) > cfg.block_size:
        raise SystemExit(f"corpus block_size {meta.get('block_size')} > model block_size "
                         f"{cfg.block_size}; rebuild the corpus or lower --block-size")
    base_info = {"step": base.get("step"), "phase": base.get("phase", "pretrain"),
                 "best_val": base.get("best_val")}

    model = GPT(cfg).to(device)
    model.load_state_dict(base["model"])
    _bv = base_info.get("best_val")
    print(f"[sft] base {args.base} step={base_info.get('step')} "
          f"val={_bv:.4f}" if isinstance(_bv, (int, float)) else
          f"[sft] base {args.base} step={base_info.get('step')} val=None")
    del base
    torch.cuda.empty_cache()
    model.set_checkpoint_stride(STRIDES[args.checkpoint])
    raw = model
    if not args.no_compile:
        # dynamic=False: bucketing yields at most six distinct shapes, so compile
        # six static graphs. Letting dynamo mark the dims dynamic disables
        # inductor's static memory planning and inflates the allocation high-water.
        model = torch.compile(model, dynamic=False)

    train = SftSet(args.data_dir, "train")
    val = SftSet(args.data_dir, "val")
    tb = BatchBuilder(train, device)
    vb = BatchBuilder(val, device)

    per_epoch = sum(len(idxs) // max(1, args.micro_tokens // w)
                    for w, idxs in train.buckets.items())
    steps_per_epoch = max(1, per_epoch // args.accum_steps)
    total = args.max_steps if args.max_steps > 0 else max(1, int(steps_per_epoch * args.epochs))
    warmup = max(1, int(total * args.warmup_frac))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0,
                            betas=(0.9, 0.95), fused=(device.type == "cuda"))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_path = f"{args.ckpt_dir}/best.pt"
    last_path = f"{args.ckpt_dir}/last.pt"
    resume_path = last_path if os.path.exists(last_path) else best_path
    start, best = 0, float("inf")
    if args.resume and os.path.exists(resume_path):
        c = torch.load(resume_path, map_location="cpu", weights_only=False)
        if c.get("cfg", {}).get("vocab_size") != cfg.vocab_size:
            print("[sft] checkpoint vocab mismatch, starting fresh")
        else:
            raw.load_state_dict(c["model"])
            opt.load_state_dict(c["optimizer"])
            start, best = c["step"], c["best_val"]
            print(f"[sft] resumed from {resume_path} at step {start}")
        del c
        torch.cuda.empty_cache()

    tok = Tokenizer(f"{args.data_dir}/tok.model")
    vtotal = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == "cuda" else 1.0
    tag = f"a{args.accum_steps}·{args.checkpoint}·{'cmp' if not args.no_compile else 'eager'}"
    dash = Dashboard(cfg, raw.num_params(), total, tag, enabled=sys.stdout.isatty())
    step = start
    seen_examples = 0

    def save(path):
        torch.save({"model": raw.state_dict(), "optimizer": opt.state_dict(),
                    "step": step, "best_val": best, "cfg": asdict(cfg),
                    "phase": "sft"}, path)

    def interrupt(sig, frm):
        try:
            save(f"{args.ckpt_dir}/interrupt.pt")
        except Exception:
            pass
        try:            # tracker exists only after the baseline eval
            tracker.end()
        except Exception:
            pass
        dash.close()
        print(f"\n[sft] interrupted at step {step}; saved interrupt.pt")
        sys.exit(130)
    signal.signal(signal.SIGINT, interrupt)

    @torch.no_grad()
    def evaluate(n=None):
        raw.eval()
        n = args.eval_batches if n is None else n
        batches = epoch_batches(val, args.micro_tokens, __import__("random").Random(99))[:n]
        tot, cnt, ex = 0.0, 0, 0
        for rows, width in batches:
            x, y, m, stats = vb.build(rows, width)
            with amp:
                lg, _ = raw(x)
            k = int(m.sum())
            if k:
                tot += ce_loss(lg, y, m).item() * k
                cnt += k
            ex += stats["rows"]
        raw.train()
        return (tot / max(cnt, 1)), ex, cnt

    # --- baseline: the base checkpoint on the same fixed val batches ----------
    # Without this "SFT helped" is an impression. With it, val_delta is a number
    # and a run that made the model worse shows up at the first eval point.
    val_base, _, _ = evaluate()
    print(f"[sft] base val (masked CE) {val_base:.4f}")

    bucket_counts = {w: len(idxs) for w, idxs in train.buckets.items()}
    tracker = SftCometTracker(args, cfg, raw.num_params(), meta, base_info, total,
                              warmup, device, val_base=val_base,
                              bucket_counts=bucket_counts)
    tracker.code("instruct.py")
    tracker.asset(f"{args.data_dir}/meta.json")
    tracker.asset(f"{args.data_dir}/tok.model")
    tracker.metrics(0, force=True, val_loss=val_base, val_base=val_base,
                    val_ppl=math.exp(min(val_base, 20.0)),
                    val_examples=len(val), val_tokens=meta.get("val_tokens"))
    tracker.text("corpus_preview@0", preview_text(train, tok, meta))
    print(f"[sft] buckets {dict(sorted(bucket_counts.items()))} · "
          f"steps/epoch {steps_per_epoch} · total {total}")

    model.train()
    opt.zero_grad(set_to_none=True)
    running = torch.zeros((), device=device)
    ema_loss = 0.0
    nwin, micro = 0, 0
    shown, val_loss = float("nan"), None
    vgb = vlive = vresv = vpeak = 0.0
    last_v = 0.0
    probe_i = 0
    best_at = 0
    sup_seen = 0                    # supervised (assistant) tokens consumed
    t_train0 = time.time()
    t_win = t_train0                # start of the current logging window
    t_data_win = 0.0                # seconds spent building batches this window
    geo = {"rows": 0, "slots": 0, "valid": 0, "sup": 0}
    # width -> [sum of batch mean CE, micro-batches]: a bucket-mix shift moves the
    # window mean on its own, so the mean alone cannot be read as progress
    bucket_acc = defaultdict(lambda: [0.0, 0])

    try:
        ep = 0
        while step < total:
            batches = epoch_batches(train, args.micro_tokens, py_rng)
            if not batches:
                raise SystemExit("no full batches; lower --micro-tokens")
            for rows, width in batches:
                _t0 = time.perf_counter()
                x, y, m, stats = tb.build(rows, width)
                t_data_win += time.perf_counter() - _t0
                cur_width, cur_bs = width, len(rows)
                for _k in geo:
                    geo[_k] += stats[_k]
                sup_seen += stats["sup"]
                with amp:
                    logits, _ = model(x)
                loss = ce_loss(logits, y, m) / args.accum_steps
                bucket_acc[width][0] += float(loss.detach()) * args.accum_steps
                bucket_acc[width][1] += 1
                loss.backward()
                running += loss.detach() * args.accum_steps
                seen_examples += len(rows)
                micro += 1
                if micro < args.accum_steps:
                    continue
                micro = 0

                lr = get_lr(step, warmup, total, args.lr, args.lr / 10)
                for g in opt.param_groups:
                    g["lr"] = lr
                will_log = (nwin + 1) >= args.log_every or (step + 1) == total
                want_layers = ((step + 1) % args.comet_layer_every == 0
                               or step + 1 == total)
                # grads must be read before the optimizer consumes them; 30 small
                # reductions on logged windows only is far under 1% of a step
                layer_grads = (layer_norms(raw, "grad")
                               if (will_log and want_layers) else {})
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                nwin += 1

                if nwin >= args.log_every or step == total:
                    # running holds accum_steps masked means per optimizer step
                    n = nwin
                    now = time.time()
                    dt = max(now - t_win, 1e-6)
                    shown = (running / (n * args.accum_steps)).item()
                    ema_loss = shown if ema_loss == 0 else 0.9 * ema_loss + 0.1 * shown
                    running.zero_(); nwin = 0
                    dash.hist.append(shown)
                    if now - last_v >= 5.0:
                        free_b, total_b = torch.cuda.mem_get_info()
                        vgb = (total_b - free_b) / 1e9
                        vlive = torch.cuda.memory_allocated() / 1e9
                        vresv = torch.cuda.memory_reserved() / 1e9
                        vpeak = torch.cuda.max_memory_allocated() / 1e9
                        last_v = now
                    slots = max(geo["slots"], 1)
                    tracker.metrics(
                        step,
                        loss=shown, loss_ema=ema_loss,
                        ppl=math.exp(min(shown, 20.0)),
                        lr=lr, lr_frac=lr / args.lr,
                        grad_norm=float(grad_norm),
                        step_s=dt / max(n, 1),
                        data_ms=1000.0 * t_data_win / max(n, 1),
                        tok_per_s=geo["slots"] / dt,
                        valid_tok_per_s=geo["valid"] / dt,
                        sup_tok_per_s=geo["sup"] / dt,
                        examples_per_s=geo["rows"] / dt,
                        tokens=step * args.micro_tokens * args.accum_steps,
                        sup_tokens=sup_seen,
                        examples=seen_examples,
                        epoch=seen_examples / max(len(train), 1),
                        progress=step / total,
                        wall_h=(now - t_train0) / 3600.0,
                        vram_gb=vgb, vram_live=vlive, vram_reserved=vresv,
                        vram_peak=vpeak, vram_frac=(vgb / vtotal if vtotal else 0.0),
                        batch_width=cur_width, batch_rows=cur_bs,
                        pad_frac=1.0 - geo["valid"] / slots,
                        sup_frac=geo["sup"] / slots,
                        best_val=(best if best != float("inf") else None),
                        best_step=(best_at or None),
                    )
                    if tracker.on:
                        tracker.layer_series(
                            step, "loss_by_bucket",
                            {str(w): v[0] / v[1] for w, v in bucket_acc.items()})
                        if layer_grads:
                            tracker.layer_series(step, "grad_norm_by_layer", layer_grads)
                            tracker.hist(step, "grad_norm_layers", layer_grads.values())
                            tracker.layer_series(step, "weight_norm_by_layer",
                                                 layer_norms(raw, "w"))
                    bucket_acc = defaultdict(lambda: [0.0, 0])
                    t_win = now
                    t_data_win = 0.0
                    geo = {"rows": 0, "slots": 0, "valid": 0, "sup": 0}

                    if step % args.eval_every == 0 or step == total:
                        _t_eval = time.time()
                        val_loss, val_ex, val_sup = evaluate()
                        improved = val_loss < best
                        if improved:
                            best, best_at = val_loss, step
                            save(best_path)
                        save(last_path)
                        probe = PROBES[probe_i % len(PROBES)]
                        probe_i += 1
                        answer = respond(raw, tok, probe, device)
                        dash.sample = f"{probe}  ->  {answer}"
                        # eval points always land: they are the curve that matters
                        tracker.metrics(
                            step, force=True,
                            val_loss=val_loss,
                            val_ppl=math.exp(min(val_loss, 20.0)),
                            val_delta=val_loss - val_base,
                            best_val=best, best_step=best_at,
                            val_gap=(val_loss - shown) if shown == shown else None,
                            eval_ms=1000.0 * (time.time() - _t_eval),
                            eval_batches=args.eval_batches,
                            eval_examples=val_ex, eval_sup_tokens=val_sup,
                            improved=1.0 if improved else 0.0,
                        )
                        tracker.text(f"sample@{step}",
                                     f"PROMPT: {probe}\n\nANSWER:\n{answer}")
                        torch.cuda.empty_cache()
                    dash.draw(step, shown, val_loss, best, lr, seen_examples,
                              vgb, vlive, vresv, vtotal, cur_width, cur_bs)
                    if not dash.enabled:
                        print(f"step {step}/{total} loss {shown:.4f} "
                              f"val {val_loss if val_loss is not None else float('nan'):.4f} "
                              f"lr {lr:.2e} vram {vgb:.2f}GB", flush=True)
                if step >= total:
                    break
            ep += 1
            if args.max_steps <= 0 and ep >= math.ceil(args.epochs):
                break
    except BaseException:
        tracker.end()
        raise
    finally:
        dash.close()

    save(f"{args.ckpt_dir}/final.pt")
    # --- what the run ended with, one row per quantity -----------------------
    summary = {
        "final_step": step,
        "best_val": best if best != float("inf") else None,
        "best_step": best_at or None,
        "val_final": val_loss,
        "val_base": val_base,
        "val_delta": (val_loss - val_base) if val_loss is not None else None,
        "wall_h": (time.time() - t_train0) / 3600.0,
        "examples": seen_examples,
        "tokens": step * args.micro_tokens * args.accum_steps,
        "sup_tokens": sup_seen,
        "epochs_done": seen_examples / max(len(train), 1),
        "vram_peak": vpeak,
    }
    tracker.metrics(step, force=True,
                    **{k: v for k, v in summary.items() if v is not None})
    os.makedirs(args.ckpt_dir, exist_ok=True)
    with open(os.path.join(args.ckpt_dir, "sft_summary.json"), "w") as f:
        json.dump({k: (float(v) if isinstance(v, (int, float)) else v)
                   for k, v in summary.items()}, f, indent=2)
    tracker.asset(os.path.join(args.ckpt_dir, "sft_summary.json"))
    probes = [f"PROMPT: {p}\nANSWER:\n{respond(raw, tok, p, device)}" for p in PROBES]
    tracker.text("final_probes", "\n\n".join(probes))
    tracker.end()
    print(f"\n[sft] done. steps={step} best val={best:.4f} -> {best_path}")
    for line in probes:
        print("  " + line.replace("\n", " "))


if __name__ == "__main__":
    main()
