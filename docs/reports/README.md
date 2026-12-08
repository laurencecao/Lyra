# Training-curve report · Lyra 326M

Static, self-contained HTML report of both training runs (pretrain + SFT) with the
per-panel "four questions" analysis (owner / formula / normative range / mechanism).

- `lyra-training-curves-20261207.html` — 43 inline SVGs, 382 KB, no external assets.
- `work/` — the generator. `data.json` is the frozen Comet pull (512 metrics × 2 runs);
  `layers.json` is the per-tensor gradient snapshot.

## Sources

| run | Comet experiment | local log |
|---|---|---|
| pretrain (194,396 steps) | `a9d0f1b4d5c94e0fa3b6e5d3d20ef11d` | `../../logs/train.log` |
| SFT (8,883 steps) | `75e55f773c38496bbec1375e4b9bd619` | `../../logs/sft-1207-1853.log` |

Both logs are the verbatim stdout of the runs on the 5090 pod (`/root/lyra`), sha256
`8904f0c2…` and `820362a8…`.

## Regenerate

```bash
cd work && python3 build.py     # writes ../lyra-training-curves-20261207.html
```

`data.json` is a snapshot, not a live query — the report is reproducible offline.
