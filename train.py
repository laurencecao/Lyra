# train.py - Lyra trainer: benchmarked configs, selective checkpointing, sync-free loop
import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np

# Imported before torch on purpose: Comet reads the environment at import time and
# warns ("get all data logged automatically") if torch got there first. A missing
# package is not an error — the tracker degrades to a no-op.
try:
    import comet_ml  # noqa: F401
except Exception:
    comet_ml = None

# must precede torch import: expandable segments avoid fixed-pool fragmentation.
# torch >= 2.9 renamed the variable (PYTORCH_ALLOC_CONF) and warns when the old
# name is still set; write both, then drop the old one once torch is imported.
_ALLOC_CONF = (os.environ.get("PYTORCH_ALLOC_CONF")
               or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
               or "expandable_segments:True")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _ALLOC_CONF
os.environ["PYTORCH_ALLOC_CONF"] = _ALLOC_CONF

import torch
import torch.nn.functional as F

try:  # the deprecated alias is only read at CUDA init, so dropping it here is safe
    if tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 9):
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
except Exception:
    pass

# fp32 matmul precision. Ampere exposed TF32 through allow_tf32; torch >= 2.9
# deprecates that switch in favour of fp32_precision, and Blackwell (sm_120) keeps
# TF32 but never uses it on the hot path here because autocast runs bf16. Setting
# it still matters for the few fp32 ops (the fused CE log-softmax, the logit scale),
# so try the new API first and fall back to the old attribute.
def _set_fp32_precision():
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        return
    except Exception:
        pass
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


_set_fp32_precision()
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)
torch.backends.cudnn.benchmark = True

# module level, aliased: a function-local `import torch._dynamo` would shadow
# `torch` inside that function and break every earlier torch.* reference
try:
    import torch._dynamo as _dynamo
except Exception:
    _dynamo = None

from data import Tokenizer
from model import GPT, GPTConfig, PRESETS, generate

RESET = "\033[0m"; BOLD = "\033[1m"
def fg(n): return f"\033[38;5;{n}m"
def bg(n): return f"\033[48;5;{n}m"

VIOLET, INK, DIMINK, FAINT = 99, 252, 244, 240
GREEN, YELLOW, RED, PANEL = 77, 214, 196, 238

ANSI_RE = re.compile(r"\033\[[0-9;]*m")
def vislen(s): return len(ANSI_RE.sub("", s))
def pad(s, w):
    gap = w - vislen(s)
    return s + " " * gap if gap > 0 else s

SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"
STRIDES = {"none": 0, "selective": 2, "full": 1}

# Hardware presets. Every preset keeps the token budget per optimizer step at
# 32,768 (= micro_batch x block_size x accum), so the LR schedule and the step
# count keep the meaning they had on the 3060 Ti. A bigger card wins by raising
# the micro-batch, not by rewiring the optimizer.
HW_PRESETS = {
    "3060ti":  dict(batch_size=4,  accum_steps=8, lr=6e-4),
    "5090":    dict(batch_size=32, accum_steps=1, lr=6e-4),
    "a100-40": dict(batch_size=32, accum_steps=1, lr=6e-4),
    "a100-80": dict(batch_size=32, accum_steps=1, lr=6e-4),
}


def device_budget_gb(fraction=0.92):
    """Usable VRAM for weight+activation+optimizer state, in GB.

    Two ceilings, whichever is lower: a fraction of total memory (fragmentation
    headroom), and a fraction of what is actually *free* right now -- a shared
    host may already have an inference server holding 6 GB, and a hint computed
    from total memory would then recommend a batch that cannot fit.
    Returns 0.0 when there is no CUDA device (bench then skips the hint)."""
    if not torch.cuda.is_available():
        return 0.0
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    try:
        free = torch.cuda.mem_get_info()[0] / 1e9
    except Exception:
        free = total
    return round(min(total, free) * fraction, 1)


def check_device_arch(device):
    """Fail fast when the installed torch has no compiled kernel for this GPU.

    A wheel built for cu121 imports fine on a 5090 and then dies inside the first
    matmul with "no kernel image is available for execution on the device",
    several minutes into setup. Checking the arch list up front turns that into a
    one-line error with the fix in it."""
    if device.type != "cuda":
        return
    cap = torch.cuda.get_device_capability(device)
    sm = f"sm_{cap[0]}{cap[1]}"
    archs = list(torch.cuda.get_arch_list())
    if not archs:            # older builds do not report an arch list
        return
    if any(a == sm or a.startswith(sm + "a") for a in archs):
        return
    raise SystemExit(
        f"[gpu] {torch.cuda.get_device_name(device)} is {sm}, but this torch "
        f"({torch.__version__}, cu{torch.version.cuda}) only ships {', '.join(archs)}.\n"
        f"      Install a CUDA 12.8+ wheel: pip install --index-url "
        f"https://download.pytorch.org/whl/cu128 torch\n"
        f"      (RTX 50 / sm_120 needs torch >= 2.7; run scripts/doctor.py to re-check.)")


def sparkline(vals, width=30):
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


def loss_color(l):
    return RED if l < 0.5 else (YELLOW if l < 1.5 else GREEN)


def vram_info(frac):
    # device-wide usage includes torch's reserved pool, which is reclaimable,
    # so the thresholds sit higher than a live-tensor gauge would
    if frac < 0.85: return GREEN, "NORMAL"
    if frac < 0.95: return YELLOW, "HIGH"
    return RED, "CRITICAL"


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


class Dashboard:
    def __init__(self, cfg, params, target_tokens, tag, enabled=True):
        self.cfg, self.params, self.target, self.tag = cfg, params, target_tokens, tag
        self.enabled = enabled
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=max(10, self.W - 40))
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

    def draw(self, st, mx, loss, lr, tps, eta, vfrac, vgb, vpeak, vtotal, val, best, done,
             vlive=0.0, vresv=0.0):
        if not self.enabled:
            return
        self.frame += 1
        W = self.W; bw = W - 40
        spin = fg(VIOLET) + SPIN[self.frame % len(SPIN)] + RESET
        rows = self.panel(f" LYRA · {self.cfg.n_layer}L/{self.cfg.n_head}H/{self.cfg.n_embd}d ", [
            f"{fg(DIMINK)}params{RESET} {fg(INK)}{self.params/1e6:.1f}M{RESET}   "
            f"{fg(DIMINK)}vocab{RESET} {fg(INK)}{self.cfg.vocab_size}{RESET}   "
            f"{fg(DIMINK)}lr{RESET} {fg(INK)}{lr:.1e}{RESET}   "
            f"{fg(DIMINK)}{self.tag}{RESET}"])
        frac = st / mx if mx else 0
        rows += self.panel(" PROGRESS ", [
            f"{fg(VIOLET)}{bar(frac, bw)}{RESET} {fg(INK)}{frac*100:5.1f}%{RESET}",
            f"{spin} {fg(INK)}step {st:,}/{mx:,}{RESET}   "
            f"{fg(DIMINK)}tokens{RESET} {fg(INK)}{done/1e9:.3f}B/{self.target/1e9:.2f}B{RESET}   "
            f"{fg(DIMINK)}elapsed{RESET} {fg(INK)}{fmt_time(time.time()-self.t0)}{RESET}   "
            f"{fg(DIMINK)}ETA{RESET} {fg(INK)}{fmt_time(eta)}{RESET}"])
        lc = loss_color(loss)
        vs = f"{fg(INK)}{val:.4f}{RESET}" if val is not None else fg(FAINT) + "  —  " + RESET
        rows += self.panel(" METRICS ", [
            f"{fg(DIMINK)}loss    {RESET} {fg(lc)}{BOLD}{loss:.4f}{RESET}   {sparkline(self.hist, W - 40)}",
            f"{fg(DIMINK)}val     {RESET} {vs}   {fg(DIMINK)}best{RESET} {fg(INK)}{best:.4f}{RESET}   "
            f"{fg(DIMINK)}speed{RESET} {fg(INK)}{tps/1000:.1f}k tok/s{RESET}"])
        vc, label = vram_info(vfrac)
        rows += self.panel(" VRAM ", [
            f"{fg(vc)}{bar(vfrac, bw)}{RESET} {fg(vc)}{BOLD}{vgb:.2f}{RESET}"
            f"{fg(DIMINK)}/{vtotal:.2f} GB device{RESET}",
            f"{fg(vc)}{BOLD}● {label}{RESET}  {fg(FAINT)}torch live {vlive:.2f} · "
            f"reserved {vresv:.2f} · peak {vpeak:.2f} GB{RESET}"])
        if loss < 0.5:
            rows += self.panel(" WARNING ", [
                f"{bg(RED)}{fg(232)}{BOLD} ⚠ LOSS < 0.5 on raw text — check for duplicated/sharded data {RESET}"])
        if self.sample:
            s = self.sample.replace("\n", " ")[: (W - 4) * 3]
            rows += self.panel(" SAMPLE ", [fg(DIMINK) + s[i:i + W - 4] + RESET
                                            for i in range(0, len(s), W - 4)] or [""])
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n"); sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()


def _comet_configured():
    """A key can come from the env or from ~/.comet.config (what 'comet login'
    writes); asking the SDK's own config resolver covers both. Offline mode is
    allowed with no key at all because the zip is uploaded later."""
    if os.environ.get("COMET_MODE") == "offline":
        return True
    if os.environ.get("COMET_API_KEY"):
        return True
    try:
        from comet_ml.config import get_config
        return bool(get_config("comet.api_key"))
    except Exception:
        return False


class CometTracker:
    """Optional Comet ML logging, on by default whenever a key is present.

    Three rules, all of them about not letting telemetry cost a run:
      - no comet_ml, no COMET_API_KEY -> print one line and carry on locally;
      - any SDK error disables it once instead of raising into the train loop;
      - training points are sampled (--comet-every), eval points always land,
        because 200k steps x one POST each is a lot of chat for a curve nobody
        can read at that resolution.
    """

    def __init__(self, args, cfg, params, meta, max_steps, tps_step, device, warmup):
        self.exp, self.every = None, max(1, args.comet_every)
        if args.no_comet:
            print("[comet] disabled by --no-comet")
            return
        if comet_ml is None:
            print("[comet] comet_ml not installed; logging stays local "
                  "(pip install comet_ml)")
            return
        if not _comet_configured():
            print("[comet] no API key in COMET_API_KEY or ~/.comet.config; logging stays local")
            return
        name = args.comet_name or (f"{args.preset}-{args.hw or 'custom'}"
                                   f"-b{args.batch_size}-{time.strftime('%m%d-%H%M')}")
        kw = dict(project_name=args.comet_project, auto_metric_logging=False,
                  auto_param_logging=False, parse_args=False, auto_output_logging="simple")
        if args.comet_workspace:
            kw["workspace"] = args.comet_workspace
        # comet_ml 3.59 has no COMET_MODE switch: offline is a class plus a
        # directory. Without this a "COMET_MODE=offline" run quietly uploads
        # live, which is worse than failing because nobody looks.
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
            self.exp.log_parameters({
                "preset": args.preset, "hw": str(args.hw), "batch_size": args.batch_size,
                "accum_steps": args.accum_steps, "tokens_per_step": tps_step,
                "block_size": args.block_size, "lr": args.lr, "max_steps": max_steps,
                "total_tokens": max_steps * tps_step, "params": params,
                "checkpoint": args.checkpoint, "compile": not args.no_compile,
                "n_layer": cfg.n_layer, "n_embd": cfg.n_embd, "n_head": cfg.n_head,
                "vocab_size": cfg.vocab_size, "block_size_cfg": cfg.block_size,
            })
            self.exp.log_parameters({
                "warmup": warmup,
                "min_lr": args.lr / 10, "epochs": args.epochs,
                "eval_every": args.eval_every, "eval_batches": args.eval_batches,
                "log_every": args.log_every, "comet_every": args.comet_every,
                "comet_layer_every": args.comet_layer_every,
                "train_tokens": meta.get("train_tokens"),
                "val_tokens": meta.get("val_tokens"),
                "vocab_size_meta": meta.get("vocab_size"),
                "masked": meta.get("masked", True),
            })
            for src in (meta.get("sources") or []):
                if isinstance(src, dict):
                    self.exp.log_parameter(f"src_{src.get('name', '?')}", src.get("tokens"))
                    self.exp.log_parameter(f"share_{src.get('name', '?')}",
                                           round(float(src.get("share", 0.0)), 4))
            others = {
                "gpu": gpu, "torch": torch.__version__, "cuda": str(torch.version.cuda),
                "hostname": os.uname().nodename, "cpu_count": os.cpu_count(),
                "seed": 1337, "dtype": "bf16-autocast",
                "data_dir": args.data_dir, "ckpt_dir": args.ckpt_dir,
                "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
                if device.type == "cuda" else 0.0,
            }
            try:
                others["driver"] = open("/proc/driver/nvidia/version").readline().strip()
            except OSError:
                pass
            # log_other stores strings; ints/floats would be coerced by the SDK but
            # a mixed dict has been a source of "cannot be cast" errors before
            self.exp.log_others({k: str(v) for k, v in others.items()})
            self.exp.log_system_info("run.command", " ".join(sys.argv))
            print(f"[comet] logging to {args.comet_project}/{name}")
        except Exception as e:  # noqa: BLE001 - telemetry must not stop training
            print(f"[comet] unavailable ({type(e).__name__}: {e}); logging stays local")
            self.exp = None

    def _kill(self, e):
        print(f"[comet] disabled after error ({type(e).__name__}: {e})")
        self.exp = None

    def metrics(self, step, force=False, **vals):
        if self.exp is None:
            return
        if not force and step % self.every:
            return
        try:
            self.exp.log_metrics({k: float(v) for k, v in vals.items()}, step=int(step))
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
        """One metric per tensor under a shared prefix, so Comet draws them in
        one chart. Used for per-layer grad/weight norms: the aggregate norm says
        the run is stable, these say *where* it is not."""
        if self.exp is None or not tensors:
            return
        try:
            flat = {k: float(v) for k, v in tensors.items()}
            self.exp.log_metrics(flat, prefix=prefix, step=int(step))
        except Exception as e:  # noqa: BLE001
            self._kill(e)

    def hist(self, step, name, values):
        if self.exp is None or not values:
            return
        try:
            self.exp.log_histogram_3d([float(v) for v in values], name=name, step=int(step))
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

    def end(self):
        if self.exp is not None:
            try:
                self.exp.end()
            except Exception:
                pass
            self.exp = None


class WindowSource:
    """Random windows over a memmap, into reused pinned + device buffers.
    Reuse is safe: the next H2D copy is enqueued after the previous backward."""
    def __init__(self, ids_path, mask_path, block, batch, device):
        self.ids = np.memmap(ids_path, dtype=np.int32, mode="r")
        self.mask = (np.memmap(mask_path, dtype=np.int32, mode="r")
                     if mask_path and os.path.exists(mask_path) else None)
        self.n, self.bs = len(self.ids), block
        assert self.n > block + 2, f"{ids_path} too small"
        self._offs = np.arange(block, dtype=np.int64)
        self._hx = torch.empty((batch, block), dtype=torch.long).pin_memory()
        self._hy = torch.empty_like(self._hx).pin_memory()
        self._dx = torch.empty((batch, block), dtype=torch.long, device=device)
        self._dy = torch.empty_like(self._dx)
        if self.mask is not None:
            self._hm = torch.empty_like(self._hx).pin_memory()
            self._dm = torch.empty_like(self._dx)

    def get_batch(self):
        b = self._hx.shape[0]
        starts = np.random.randint(0, self.n - self.bs - 1, size=(b, 1), dtype=np.int64)
        return self.batch_at(starts)

    def fixed_starts(self, n_batches, seed):
        """Window starts for n_batches batches, drawn once from a private RNG so
        every evaluation scores the same text and the training stream is untouched."""
        rng = np.random.RandomState(seed)
        b = self._hx.shape[0]
        return [rng.randint(0, self.n - self.bs - 1, size=(b, 1)).astype(np.int64)
                for _ in range(n_batches)]

    def batch_at(self, starts):
        idx = starts + self._offs
        # zero-copy gather: write directly into the pinned memory's numpy view
        # instead of allocating an intermediate torch tensor via from_numpy
        np.copyto(self._hx.numpy(), self.ids[idx])
        np.copyto(self._hy.numpy(), self.ids[idx + 1])
        self._dx.copy_(self._hx, non_blocking=True)
        self._dy.copy_(self._hy, non_blocking=True)
        if self.mask is None:
            return self._dx, self._dy, None
        np.copyto(self._hm.numpy(), self.mask[idx + 1])
        self._dm.copy_(self._hm, non_blocking=True)
        return self._dx, self._dy, self._dm


def ce_loss(logits, targets, mask):
    """Fused CE loss. No chunking loop, no manual fp32 cast. 
    F.cross_entropy handles bf16 natively and does the softmax in fp32 internally.
    Removing the Python loop lets torch.compile fuse the whole thing."""
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        reduction="none" if mask is not None else "mean"
    )
    if mask is not None:
        loss = (loss * mask.view(-1).float()).sum() / mask.sum().clamp(min=1)
    return loss


def get_lr(step, warmup, mx, hi, lo):
    if step < warmup:
        return hi * (step + 1) / warmup
    p = (step - warmup) / max(1, mx - warmup)
    return lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * p))


def build(cfg, device, stride, compile_on):
    model = GPT(cfg).to(device)
    model.set_checkpoint_stride(stride)
    if compile_on:
        # default mode: fast compilation, no CUDAGraphs.
        # max-autotune enables CUDAGraphs for the backward pass, which crashes
        # when combined with gradient accumulation and set_to_none=True because
        # the .grad tensors are freed and reallocated, breaking static memory addresses.
        model = torch.compile(model, mode="default")
    return model


def layer_norms(model, kind="grad"):
    """Per-tensor L2 norm keyed by a short layer name.

    The aggregate clip norm answers "is the run stable"; these answer "where is
    it not" — one flat line next to one that spikes is the shape of a bad layer.
    Norms are taken in the parameter's own dtype: upcasting 326M params to fp32
    per call would copy 1.3 GB for a number we only plot.
    """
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


def decay_groups(model):
    """Weight decay on matrices only: decaying the 1-D RMSNorm gains pulls them
    toward zero for no benefit. Tied wte/lm_head appears once in parameters()."""
    params = [p for p in model.parameters() if p.requires_grad]
    return ([p for p in params if p.dim() >= 2], [p for p in params if p.dim() < 2])


def make_optimizer(model, lr, weight_decay=0.1):
    decay, no_decay = decay_groups(model)
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=True)


def load_optimizer_state(opt, model, sd):
    """Load an optimizer state, including one saved before the decay split.
    Old checkpoints have one group indexed in model.parameters() order; map
    each parameter's state to its index in the new two-group layout."""
    if len(sd["param_groups"]) == len(opt.param_groups):
        opt.load_state_dict(sd)
        return
    if len(sd["param_groups"]) != 1:
        raise ValueError(f"optimizer state has {len(sd['param_groups'])} groups, expected 1 or "
                         f"{len(opt.param_groups)}")
    print("[train] legacy single-group optimizer state: mapping it to decay/no-decay groups")
    old_order = [p for p in model.parameters() if p.requires_grad]
    new_order = [p for g in opt.param_groups for p in g["params"]]
    new_index = {id(p): i for i, p in enumerate(new_order)}
    old_ids = sd["param_groups"][0]["params"]
    if len(old_ids) != len(new_order):
        raise ValueError("legacy optimizer state does not match the model's parameters")
    state = {new_index[id(old_order[k])]: sd["state"][old_id]
             for k, old_id in enumerate(old_ids) if old_id in sd["state"]}
    legacy = {k: v for k, v in sd["param_groups"][0].items() if k not in ("params", "weight_decay")}
    groups = []
    for g, cur in zip(opt.state_dict()["param_groups"], opt.param_groups):
        groups.append({**g, **legacy, "weight_decay": cur["weight_decay"]})
    opt.load_state_dict({"state": state, "param_groups": groups})


def bench_grid(budget_gb, batches=None):
    """Candidate rows, wide enough for 32 GB cards.

    The old grid stopped at batch 8 because the card it was written for had 8 GB.
    Scanning 2/4/8 on a 5090 measures the slow corner and prints "pick 8", which is
    the one row that leaves 4x of the card idle. Batch sizes are chosen from the
    usable budget; checkpointing modes are paired per batch, and full
    checkpointing is only probed on small batches where memory actually binds."""
    if batches:
        sizes = [int(x) for x in str(batches).split(",") if x.strip()]
    elif budget_gb >= 60:
        sizes = [16, 24, 32, 48, 64]
    elif budget_gb >= 26:
        sizes = [8, 16, 24, 32]
    elif budget_gb >= 18:
        sizes = [8, 12, 16, 24]
    elif budget_gb >= 10:
        sizes = [4, 8, 12, 16]
    else:
        sizes = [2, 4, 8]
    rows = [(b, "none") for b in sizes] + [(b, "selective") for b in sizes]
    rows += [(b, "full") for b in sizes if b <= 8]
    return rows


def bench(args, cfg, device, data_dir, masked):
    budget = args.bench_budget_gb or device_budget_gb()
    grid = bench_grid(budget, args.bench_batches)
    steps = max(4, args.bench_steps)
    warm = min(5, steps)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    try:
        free = torch.cuda.mem_get_info()[0] / 1e9
    except Exception:
        free = 0.0
    print(f"\n[bench] {name}  free now {free:.1f} GB, usable budget {budget:.1f} GB "
          f"(other processes count against it; --bench-budget-gb overrides)")
    print(f"{'batch':>6} {'ckpt':>10} {'tok/s':>10} {'peak GB':>9}  note")
    print("-" * 52)
    results = []
    for batch, mode in grid:
        model = opt = src = None
        try:
            if _dynamo is not None:
                _dynamo.reset()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = build(cfg, device, STRIDES[mode], not args.no_compile)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
            src = WindowSource(f"{data_dir}/train_ids.bin",
                               f"{data_dir}/train_mask.bin" if masked else None,
                               args.block_size, batch, device)
            amp = torch.autocast("cuda", dtype=torch.bfloat16)
            model.train()
            t0 = None
            for i in range(warm + steps):
                if i == warm:
                    torch.cuda.synchronize(); t0 = time.time()
                x, y, m = src.get_batch()
                with amp:
                    logits, _ = model(x)
                ce_loss(logits, y, m).backward()
                opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.time() - t0
            tps = steps * batch * args.block_size / dt
            peak = torch.cuda.max_memory_allocated() / 1e9
            results.append((tps, peak, batch, mode))
            print(f"{batch:>6} {mode:>10} {tps:>10,.0f} {peak:>9.2f}  ok", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"{batch:>6} {mode:>10} {'-':>10} {'-':>9}  OOM", flush=True)
        except Exception as exc:
            print(f"{batch:>6} {mode:>10} {'-':>10} {'-':>9}  "
                  f"{type(exc).__name__}: {str(exc)[:40]}", flush=True)
        finally:
            # a failed row must not leak into the next config's memory budget
            del model, opt, src
            torch.cuda.empty_cache()
    print("-" * 52)
    fit = [r for r in results if r[1] <= budget]
    if fit:
        tps, peak, batch, mode = max(fit)
        print(f"Fastest row inside {budget:.1f} GB: batch {batch} ckpt {mode} "
              f"({tps:,.0f} tok/s at {peak:.2f} GB).")
        print(f"  --batch-size {batch} --checkpoint {mode} --accum-steps "
              f"{max(1, round(32768 / (batch * args.block_size)))}")
        print("  Keep tokens/step at 32,768 when changing the batch; that is what "
              "keeps the LR and the step count comparable.\n")
    else:
        print(f"No row fit inside {budget:.1f} GB; rerun with --bench-budget-gb "
              f"or a smaller --bench-batches list.\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/pretrain")
    p.add_argument("--ckpt-dir", default="checkpoints/pretrain")
    p.add_argument("--preset", choices=list(PRESETS), default="medium")
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--hw", choices=sorted(HW_PRESETS), default=None,
                   help="hardware preset for batch/accum/lr; explicit flags still win")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--accum-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--tokens", type=float, default=0, help="token budget; overrides --epochs")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=8,
                   help="validation batches per eval; the same fixed windows every time")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--no-comet", action="store_true",
                   help="disable Comet ML (default: on when COMET_API_KEY is set)")
    p.add_argument("--comet-project", default=os.environ.get("COMET_PROJECT", "lyra"))
    p.add_argument("--comet-workspace", default=os.environ.get("COMET_WORKSPACE", ""))
    p.add_argument("--comet-name", default="", help="experiment name; default preset-hw-batch-time")
    p.add_argument("--comet-tags", default=os.environ.get("COMET_TAGS", ""))
    p.add_argument("--comet-every", type=int, default=100,
                   help="log one training point every N optimizer steps (eval points always log)")
    p.add_argument("--comet-layer-every", type=int, default=200,
                   help="log per-layer grad/weight norms every N steps")
    p.add_argument("--checkpoint", choices=list(STRIDES), default="selective")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--sample-prompt", default="The capital of France is")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--print-config", action="store_true",
                   help="resolve --hw/--batch/--lr and exit without touching the GPU")
    p.add_argument("--bench-batches", default=None,
                   help="comma list, e.g. 8,16,24,32; default derived from usable VRAM")
    p.add_argument("--bench-budget-gb", type=float, default=0.0,
                   help="usable VRAM for the 'fastest row' hint; default 92%% of total")
    p.add_argument("--bench-steps", type=int, default=20,
                   help="timed steps per bench row (plus warmup)")
    args = p.parse_args()
    if args.eval_batches < 1:
        p.error("--eval-batches must be at least 1")

    # One place resolves defaults so --hw and an explicit flag can be combined.
    base = HW_PRESETS.get(args.hw, dict(batch_size=4, accum_steps=8, lr=6e-4))
    args.batch_size = args.batch_size if args.batch_size is not None else base["batch_size"]
    args.accum_steps = args.accum_steps if args.accum_steps is not None else base["accum_steps"]
    args.lr = args.lr if args.lr is not None else base["lr"]
    if args.batch_size < 1 or args.accum_steps < 1:
        p.error("--batch-size and --accum-steps must be at least 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    check_device_arch(device)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"[gpu] {props.name}  {props.total_memory / 1e9:.1f} GB  "
              f"sm_{props.major}{props.minor}  torch {torch.__version__} "
              f"cu{torch.version.cuda}")
    torch.manual_seed(1337)
    torch.set_float32_matmul_precision("high")

    with open(f"{args.data_dir}/meta.json") as f:
        meta = json.load(f)
    masked = meta.get("masked", True)
    if masked and not os.path.exists(f"{args.data_dir}/train_mask.bin"):
        raise SystemExit("meta says masked but train_mask.bin is missing")

    cfg = GPTConfig(**PRESETS[args.preset], vocab_size=meta["vocab_size"], block_size=args.block_size)

    if args.bench:
        bench(args, cfg, device, args.data_dir, masked)
        return

    tps_step = args.batch_size * args.accum_steps * args.block_size
    if args.max_steps > 0:
        max_steps = args.max_steps
    elif args.tokens > 0:
        max_steps = max(1, int(args.tokens / tps_step))
    else:
        max_steps = max(1, int(args.epochs * meta["train_tokens"] / tps_step))
    warmup = min(2000, max_steps // 50)

    if args.print_config:
        # resolve-only mode: proves what a preset expands to without touching the GPU
        print(json.dumps({
            "hw": args.hw, "preset": args.preset, "block_size": args.block_size,
            "batch_size": args.batch_size, "accum_steps": args.accum_steps,
            "tokens_per_step": tps_step, "lr": args.lr, "max_steps": max_steps,
            "warmup": warmup, "checkpoint": args.checkpoint, "compile": not args.no_compile,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "data_dir": args.data_dir, "ckpt_dir": args.ckpt_dir,
        }, indent=2))
        return

    model = build(cfg, device, STRIDES[args.checkpoint], not args.no_compile)
    params = raw_model(model).num_params()

    train_src = WindowSource(f"{args.data_dir}/train_ids.bin",
                             f"{args.data_dir}/train_mask.bin" if masked else None,
                             args.block_size, args.batch_size, device)
    val_src = WindowSource(f"{args.data_dir}/val_ids.bin",
                           f"{args.data_dir}/val_mask.bin" if masked else None,
                           args.block_size, args.batch_size, device)
    # random windows made val loss move with the sample as well as the model, so
    # best.pt could be picked on noise: score the same windows at every eval
    val_starts = val_src.fixed_starts(args.eval_batches, seed=1234)

    opt = make_optimizer(model, args.lr)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path = f"{args.ckpt_dir}/best.pt"
    last_path = f"{args.ckpt_dir}/last.pt"
    # best.pt only advances when val improves, so a long flat stretch leaves it
    # stale and --resume silently rewinds thousands of steps. last.pt tracks
    # progress; best.pt stays the artifact you export.
    resume_path = last_path if os.path.exists(last_path) else ckpt_path
    start, best = 0, float("inf")
    if args.resume and os.path.exists(resume_path):
        # host RAM, not GPU: map_location=device left a second full copy of the
        # weights alive in `c` for the whole run, which is exactly the 1.3GB
        # that pushed a 6.9GB peak past an 8.2GB card on every resume
        print(f"[train] resuming from {resume_path}")
        c = torch.load(resume_path, map_location="cpu", weights_only=False)
        sc = c.get("cfg", {})
        if (sc.get("n_layer"), sc.get("n_embd"), sc.get("n_head"), sc.get("vocab_size")) != \
           (cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab_size):
            print(f"[train] ignoring {ckpt_path}: architecture mismatch, starting fresh")
        else:
            raw_model(model).load_state_dict(c["model"])
            load_optimizer_state(opt, model, c["optimizer"])
            start, best = c["step"], c["best_val"]
            print(f"[train] resumed at step {start} (best {best:.4f})")
        del c
        torch.cuda.empty_cache()

    tok = Tokenizer(f"{args.data_dir}/tok.model")
    vtotal = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == "cuda" else 1.0
    tag = f"b{args.batch_size}×{args.accum_steps} · ckpt:{args.checkpoint} · compile:{not args.no_compile}"
    dash = Dashboard(cfg, params, max_steps * tps_step, tag, enabled=sys.stdout.isatty())
    tracker = CometTracker(args, cfg, params, meta, max_steps, tps_step, device, warmup)
    tracker.code(__file__)
    tracker.asset(f"{args.data_dir}/meta.json")
    tracker.asset(f"{args.data_dir}/tok.model")
    t_start = time.time()
    step = start

    def save(path):
        torch.save({"model": raw_model(model).state_dict(), "optimizer": opt.state_dict(),
                    "step": step, "best_val": best, "cfg": asdict(cfg)}, path)

    def interrupt(sig, frm):
        try:
            save(f"{args.ckpt_dir}/interrupt.pt")
        except Exception:
            pass
        dash.close()
        tracker.end()
        print(f"\n[train] interrupted at step {step}; saved interrupt.pt")
        sys.exit(130)
    signal.signal(signal.SIGINT, interrupt)

    @torch.no_grad()
    def evaluate():
        # eager module: flipping train/eval on a compiled one makes dynamo build
        # a second graph and re-guard the training graph on the way back
        raw = raw_model(model)
        raw.eval()
        tot, cnt = 0.0, 0
        for starts in val_starts:
            x, y, m = val_src.batch_at(starts)
            with amp:
                lg, _ = raw(x)
            k = int(m.sum()) if m is not None else y.numel()
            tot += ce_loss(lg, y, m).item() * k
            cnt += k
        raw.train()
        return tot / max(cnt, 1)

    @torch.no_grad()
    def sample():
        raw = raw_model(model)
        raw.eval()
        ids = tok.encode(args.sample_prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=next(raw.parameters()).device)
        out = []
        for t in generate(raw, idx, max_new=120, temperature=0.8, top_k=40):
            if t == tok.eos_token_id:
                break
            out.append(t)
        raw.train()
        return tok.decode(out)

    model.train()
    opt.zero_grad(set_to_none=True)
    running = torch.zeros((), device=device)
    nwin = 0                      # optimizer steps in the current logging window
    vlive = vresv = 0.0
    t_data_win = 0.0              # seconds spent waiting on the loader this window
    last_t, ema, ema_loss, last_v, vgb, vpeak = time.time(), 0.0, 0.0, 0.0, 0.0, 0.0
    val, shown = None, float("nan")

    try:
        while step < max_steps:
            t_data = 0.0
            for _ in range(args.accum_steps):
                _t0 = time.perf_counter()
                x, y, m = train_src.get_batch()
                t_data += time.perf_counter() - _t0
                with amp:
                    logits, _ = model(x)
                loss = ce_loss(logits, y, m) / args.accum_steps
                loss.backward()
                running += loss.detach() * args.accum_steps
            t_data_win += t_data

            lr = get_lr(step, warmup, max_steps, args.lr, args.lr / 10)
            for g in opt.param_groups:
                g["lr"] = lr
            # grads must be read before the optimizer consumes them; 30 small
            # reductions on logged windows only is far under 1% of a step
            will_log = (nwin + 1) >= args.log_every or (step + 1) == max_steps
            # per-layer norms are 30 extra reductions and 30 extra series: every
            # 200 steps is enough to see a layer drift, and keeps the API quiet
            want_layers = (step + 1) % args.comet_layer_every == 0 or (step + 1) == max_steps
            layer_grads = (layer_norms(raw_model(model), "grad")
                           if (will_log and want_layers) else {})
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            nwin += 1

            if nwin >= args.log_every or step == max_steps:
                now = time.time()
                dt = now - last_t
                ema_inst = nwin * tps_step / max(dt, 1e-6)
                ema = ema_inst if ema == 0 else 0.9 * ema + 0.1 * ema_inst
                last_t = now
                # running holds accum_steps mean-losses per optimizer step: divide
                # by both counts, not just the window length
                shown = (running / (nwin * args.accum_steps)).item()
                sec_per_step = dt / max(nwin, 1)
                data_ms = 1000.0 * t_data_win / max(nwin, 1)
                ema_loss = shown if ema_loss == 0 else 0.9 * ema_loss + 0.1 * shown
                running.zero_()
                nwin = 0
                t_data_win = 0.0
                dash.hist.append(shown)
                if now - last_v >= 5.0:
                    free_b, total_b = torch.cuda.mem_get_info()
                    vgb = (total_b - free_b) / 1e9   # driver-level, matches nvidia-smi
                    vlive = torch.cuda.memory_allocated() / 1e9
                    vresv = torch.cuda.memory_reserved() / 1e9
                    vpeak = torch.cuda.max_memory_allocated() / 1e9
                    last_v = now
                if step % args.eval_every == 0 or step == max_steps:
                    _t_eval = time.time()
                    val = evaluate()
                    if val < best:
                        best = val
                        save(ckpt_path)
                    # progress checkpoint, written even when val did not improve
                    save(last_path)
                    dash.sample = sample()
                    # eval points always land: they are the curve that matters
                    tracker.metrics(step, force=True, val_loss=val,
                                    val_ppl=math.exp(min(val, 20.0)),
                                    best_val=best, val_gap=val - shown,
                                    eval_ms=1000.0 * (time.time() - _t_eval),
                                    tokens=step * tps_step)
                    wnorm = layer_norms(raw_model(model), "w")
                    tracker.layer_series(step, "weight_norm_by_layer", wnorm)
                    tracker.text(f"sample@{step}", dash.sample)
                    # sampling walked 120 odd sequence lengths through the allocator;
                    # hand the fragments back before training asks for big blocks
                    torch.cuda.empty_cache()
                tracker.metrics(
                    step, loss=shown, ppl=math.exp(min(shown, 20.0)),
                    loss_ema=ema_loss, lr=lr, lr_frac=lr / args.lr,
                    grad_norm=float(grad_norm),
                    tok_per_s=ema, tok_per_s_inst=ema_inst,
                    step_s=sec_per_step, data_ms=data_ms,
                    tokens=step * tps_step,
                    epoch=step * tps_step / max(meta.get("train_tokens", 1), 1),
                    vram_gb=vgb, vram_live=vlive, vram_reserved=vresv,
                    vram_peak=vpeak, vram_frac=vgb / max(vtotal, 1e-9))
                if layer_grads:
                    tracker.layer_series(step, "grad_norm_by_layer", layer_grads)
                    tracker.hist(step, "grad_norm_layers", list(layer_grads.values()))
                eta = (max_steps - step) * tps_step / max(ema, 1)
                dash.draw(step, max_steps, shown, lr, ema, eta, vgb / vtotal, vgb, vpeak,
                          vtotal, val, best, step * tps_step, vlive=vlive, vresv=vresv)
                if not dash.enabled:
                    # device-wide GB includes every other process on the card; on a
                    # shared host that number says nothing about this run, so print
                    # the live/peak allocation next to it.
                    print(f"step {step}/{max_steps} loss {shown:.4f} {ema/1000:.1f}k tok/s "
                          f"vram {vgb:.2f}GB device ({vlive:.2f} live, {vpeak:.2f} peak)",
                          flush=True)
    finally:
        dash.close()
        tracker.metrics(step, force=True, final_step=step, best_val=best,
                        wall_h=(time.time() - t_start) / 3600.0,
                        vram_peak=vpeak)
        tracker.end()

    save(f"{args.ckpt_dir}/final.pt")
    print(f"\n[train] done. steps={step} best val={best:.4f} -> {ckpt_path}")
    print(f"[sample] {args.sample_prompt}{sample()}")


if __name__ == "__main__":
    main()
