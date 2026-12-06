#!/usr/bin/env python3
"""Pre-flight check for the GPU the trainer will actually run on.

Run this on the new host before the first training start:

    python scripts/doctor.py            # human report
    python scripts/doctor.py --json     # machine-readable

It answers the four questions that otherwise fail *inside* the training loop:
is there a CUDA device, does the installed torch ship kernels for it, can it do
bf16, and can torch.compile build a graph here.

Exit codes: 0 train-ready, 3 torch has no kernel for this GPU, 4 no CUDA device.
"""
import argparse
import json
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--skip-compile", action="store_true", help="skip the torch.compile probe")
    ap.add_argument("--skip-matmul", action="store_true", help="skip the bf16 matmul probe")
    args = ap.parse_args()

    checks = []

    def add(name, ok, detail, fatal=False):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail), "fatal": fatal})

    info = {"python": sys.version.split()[0]}

    try:
        import torch
    except Exception as exc:                                    # pragma: no cover
        add("import torch", False, f"{type(exc).__name__}: {exc}", fatal=True)
        return report(info, checks, args.json)

    info.update(torch=torch.__version__, cuda=torch.version.cuda)
    add("torch", True, f"{torch.__version__} (cu{torch.version.cuda})")

    if not torch.cuda.is_available():
        add("cuda device", False, "torch.cuda.is_available() is False", fatal=True)
        return report(info, checks, args.json)

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info.update(device=props.name, capability=f"sm_{props.major}{props.minor}",
                vram_gb=round(props.total_memory / 1e9, 1))
    add("cuda device", True, f"{props.name}, {info['vram_gb']} GB, {info['capability']}, "
                             f"driver {torch.version.cuda}")

    archs = list(torch.cuda.get_arch_list())
    info["arch_list"] = archs
    sm = info["capability"]
    if archs:
        ok = any(a == sm or a.startswith(sm + "a") for a in archs)
        add("kernel image", ok, f"{sm} vs built {', '.join(archs)}", fatal=not ok)
    else:  # very old builds do not publish an arch list
        add("kernel image", True, "arch list unavailable; skipped")

    add("bf16", torch.cuda.is_bf16_supported(), "autocast dtype used by the trainer",
        fatal=not torch.cuda.is_bf16_supported())
    add("flash sdp", torch.backends.cuda.flash_sdp_enabled(),
        "attention backend; math fallback is disabled in train.py")

    if not args.skip_matmul:
        try:
            a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
            b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
            for _ in range(3):
                a @ b
            torch.cuda.synchronize()
            t0 = time.time()
            n = 10
            for _ in range(n):
                a @ b
            torch.cuda.synchronize()
            tflops = 2 * 4096 ** 3 * n / (time.time() - t0) / 1e12
            info["bf16_matmul_tflops"] = round(tflops, 1)
            # 3060 Ti ~ 25-30, 5090 ~ 180-210, A100 ~ 120-140. A tenth of the
            # paper number means TF32/legacy kernels or a power/thermal cap.
            add("bf16 matmul", tflops > 10, f"{tflops:.1f} TFLOPS (4096^3, steady)")
        except Exception as exc:                               # pragma: no cover
            add("bf16 matmul", False, f"{type(exc).__name__}: {exc}", fatal=True)

    if not args.skip_compile:
        try:
            import torch._dynamo as dynamo
            dynamo.reset()
            fn = torch.compile(lambda x: torch.relu(x @ x), mode="default")
            x = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
            fn(x)
            torch.cuda.synchronize()
            add("torch.compile", True, "default mode builds and runs (Triton present)")
        except Exception as exc:
            # train.py also runs without compile: pass --no-compile. Not fatal.
            add("torch.compile", False,
                f"{type(exc).__name__}: {str(exc)[:160]} -> rerun training with --no-compile")

    return report(info, checks, args.json)


def report(info, checks, as_json):
    fatal = [c for c in checks if c["fatal"]]
    info["ok"] = not fatal
    info["fatal_failures"] = [c["check"] for c in fatal]
    if as_json:
        print(json.dumps({**info, "checks": checks}, ensure_ascii=False, indent=2))
    else:
        print(f"python {info.get('python')}  torch {info.get('torch', '?')}  "
              f"cuda {info.get('cuda', '?')}")
        if info.get("device"):
            print(f"device {info['device']}  {info.get('vram_gb')} GB  {info.get('capability')}")
        print("-" * 68)
        for c in checks:
            mark = "ok  " if c["ok"] else ("FAIL" if c["fatal"] else "warn")
            print(f"[{mark}] {c['check']:<16} {c['detail']}")
        print("-" * 68)
        if info["ok"]:
            print("ready: run scripts/train_5090.sh (or train.py --hw 5090) after the data build")
        else:
            print("NOT ready: " + ", ".join(info["fatal_failures"]))
    if info["ok"]:
        return 0
    return 3 if info.get("device") else 4


if __name__ == "__main__":
    sys.exit(main())
