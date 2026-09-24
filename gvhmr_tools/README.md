# GVHMR tools

These scripts run **inside a GVHMR checkout**, not in the analysis environment,
because they import `hmr4d` internals. Copy this directory into the GVHMR
repository as `tools/violence/`:

```bash
cp -r gvhmr_tools /path/to/GVHMR/tools/violence
export WGVD_ROOT=/path/to/this/repo   # makes wg_violence importable
```

| Script | Purpose |
|---|---|
| `extract_multi.py` | Multi-person recovery: tracks the top-K people and lifts each into one shared gravity-aligned world frame |
| `extract_list.py` | List-driven extraction over a clip list, resumable, optionally saves per-person world joint trajectories |
| `batch_extract.py` | Corpus-scale extraction with sampling and resume |
| `exp_camera_robustness.py` | Camera-motion severity experiment on recovered motion |
| `viz_overlay.py` | Qualitative figure: input frames with projected 3D bodies above the recovered world-frame motion |

Example:

```bash
python tools/violence/extract_list.py \
    --list runs/exp/main_list.json \
    --out runs/exp/wg.jsonl \
    --traj-dir runs/exp/traj --k 2
```
