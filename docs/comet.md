# Experiment tracking (Comet ML)

The trainer logs to Comet when a key is present and stays silent when it is not.
Nothing about the run depends on it: if the SDK is missing, the key is unset, or a
single request fails, the run prints one line and keeps training.

## 1. Turn it on

```bash
export COMET_API_KEY=...            # comet.com -> Settings -> API keys
export COMET_PROJECT=lyra           # optional, default "lyra"
export COMET_WORKSPACE=your-team    # optional; omit for the key's default workspace
./scripts/train_5090.sh
```

```bash
./scripts/train_5090.sh --no-comet                     # force off
./scripts/train_5090.sh --comet-name run-3 --comet-tags 5090,ablation
COMET_MODE=offline ./scripts/train_5090.sh             # write a local zip, upload later
comet upload offline/*.zip                             # push the zip when online
```

The key is read from `COMET_API_KEY` first, then from `~/.comet.config` (what
`comet login` writes), so a host that has been logged in needs no env at all.

Offline mode is the answer for a box with no egress: everything is buffered into
`./offline/<key>.zip` (or `$COMET_OFFLINE_DIRECTORY`) and `comet upload` replays
it, steps and all.

**SDK quirk, verified on comet_ml 3.59:** there is no `COMET_MODE` handling in
the SDK — plain `Experiment()` under `COMET_MODE=offline` uploads *live*. train.py
maps the variable to `OfflineExperiment(offline_directory=...)` itself. If you run
the SDK directly, pass the argument or set `COMET_OFFLINE_DIRECTORY`.

## 2. What lands in the experiment

**Parameters** (set once, searchable in the table view): preset, hw, batch_size,
accum_steps, tokens_per_step, block_size, lr, min_lr, warmup, max_steps,
total_tokens, params, n_layer, n_embd, n_head, vocab_size, checkpoint, compile,
eval_every, eval_batches, log_every, comet_every, epochs, train_tokens,
val_tokens, masked, and one `src_*` / `share_*` pair per corpus source.

**Other** (non-numeric, shown in the overview): gpu, gpu_total_gb, driver, torch,
cuda, hostname, cpu_count, seed, dtype, data_dir, ckpt_dir, run.command.

**Training metrics**, written every `--comet-every` optimizer steps (default
100 — about one point per 40 s at 5090 speed; the dashboard still redraws every
`--log-every` steps, Comet does not need that resolution):

| metric | meaning |
|---|---|
| `loss` | mean CE over the window (the number the dashboard prints) |
| `loss_ema` | 0.9-EMA of `loss`; the flat-line view |
| `ppl` | `exp(loss)`, clipped at e^20 so a bad step cannot break the axis |
| `lr` / `lr_frac` | current LR and its fraction of the peak (shows warmup/decay shape) |
| `grad_norm` | **pre-clip** global gradient norm (torch's `clip_grad_norm_` return) |
| `tok_per_s` / `tok_per_s_inst` | smoothed and instantaneous throughput |
| `step_s` | wall-clock seconds per optimizer step in the window |
| `data_ms` | ms per step spent waiting on the loader (host-bound vs GPU-bound) |
| `tokens` / `epoch` | tokens consumed, and that as a fraction of `train_tokens` |
| `vram_gb` | device-level VRAM in use (what `nvidia-smi` shows) |
| `vram_live` / `vram_reserved` / `vram_peak` | this process: allocated, reserved, peak allocated |
| `vram_frac` | `vram_gb / total` — the number that decides whether batch 48 fits |

**Per-layer series**, one metric per tensor (Comet groups them by prefix into a
single chart), written on logged windows:

| prefix | what |
|---|---|
| `grad_norm_by_layer/*` | L2 norm of each parameter's gradient, read before the optimizer step |
| `grad_norm_layers` | 3D histogram of those norms — one glance shows whether one layer is off-distribution |

**Evaluation metrics**, always written (every `--eval-every` steps):

| metric | meaning |
|---|---|
| `val_loss` | CE on the fixed validation windows |
| `val_ppl` | `exp(val_loss)` |
| `best_val` | best value seen so far (the number `best.pt` is chosen on) |
| `val_gap` | `val_loss - loss`: positive and growing means overfitting |
| `eval_ms` | wall time of the eval pass |
| `weight_norm_by_layer/*` | L2 norm of every parameter at this step |

**Text**: every eval writes its generated sample as a Comet text asset labelled
`sample@<step>`, so you can read what the model produced at step 500, 5000, 50000
side by side in the UI.

**Artifacts**: `train.py` (via `log_code`), `meta.json` and `tok.model` at start;
final-step summary (`final_step`, `best_val`, `wall_h`, `vram_peak`) at the end.

**System metrics**: Comet's own agent samples CPU/GPU/memory every
`comet.system_metric_interval` seconds, independently of the trainer.

## 3. Cost controls

- `--comet-every N` — one training point per N optimizer steps. Eval points are
  never sampled: they are the curve that decides the run.
- `--no-comet` — no SDK import, no network, nothing.
- A 6.4B-token run at batch 32 is ~195k steps; at the default 100 that is ~2k
  points of ~15 scalars — a few MB of traffic in total, and the SDK batches
  requests in the background.
- `--comet-layer-every N` (default 200) thins the per-layer series; they cost 30
  reductions plus 30 series per point.

## 4. Failure policy

Every SDK call is wrapped. The first exception prints
`[comet] disabled after error (...)` and the tracker turns into a no-op for the
rest of the run — a dead API key must not cost 20 GPU-hours. The one thing that
is *not* wrapped is the import of `comet_ml` itself: it happens once, inside a
try, and a missing package is reported as `comet_ml not installed`.

## 5. Verifying without a key

```bash
COMET_MODE=offline ./scripts/train_5090.sh --tokens 2e6 --max-steps 20 --comet-every 5
ls offline/            # a .zip per run; comet upload <zip> when you have a key
```

The zip is written when the experiment ends, so an interrupted run answers
`SIGINT` through the trainer's handler and still ends it.

The offline zip is the cheapest proof that the wiring works end to end, and it is
what to use on a host that cannot reach comet.com.
