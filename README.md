# Learning Violence Dynamics in World Coordinates

Metric 3D human motion for violence detection.

Official code for the paper *Learning Violence Dynamics in World Coordinates:
Metric 3D Human Motion for Violence Detection*, published in the proceedings of
the **IEEE International Conference on Tools with Artificial Intelligence
(ICTAI) 2026**, pp. 1254–1262.
[Read the paper on IEEE Xplore](https://doi.org/10.1109/ictai70596.2026.00177)

Kushal Badal, Md Tasnim Alam, Xiaohong Yuan, Kaushik Roy
Department of Computer Science, North Carolina Agricultural and Technical State University

[![Demo: a fight clip on the left, both people recovered as 3D bodies in the middle, and distance and wrist speed on the right](docs/demo_3d.gif)](docs/demo_3d.mp4)

*A fight clip from RWF-2000 that was held out from training, shown at half speed. Left: the input
video. Middle: both people recovered in 3D on a 0.5 m grid. Right: distance and wrist speed.
Faces are blurred. [Full-quality video](docs/demo_3d.mp4)*

---

## Overview

Most violence detection systems represent motion in the **image plane**, through
optical flow or 2D pose. Those features entangle human motion with camera
motion and depend on focal length, resolution, viewpoint, and frame rate, which
is a major reason benchmark accuracy does not survive deployment.

This project represents violence in the **3D world** instead. Every tracked
person is lifted by a world-grounded human motion recovery model
([GVHMR](https://github.com/zju3dv/GVHMR)) into a single gravity-aligned metric
world frame. That yields interaction signals no image-plane method can compute:

- estimated inter-person distance in meters
- closing velocity in meters per second
- 3D limb speed and acceleration
- posture relative to gravity, including falls

Two heads consume the world-frame motion: a 13-dimensional hand-crafted metric
feature set, and a compact two-stream GRU (254K parameters) trained directly on
the trajectories with world-frame symmetry augmentations such as rotation about
the gravity axis. The output is fused with image-plane features, and a routing
scheme falls back to the image-plane branch when 3D recovery fails.

## Key results

Full-corpus protocol (5,300 clips, 1,440-clip test split with recovery):

| Features | Pooled | Hockey | RWF-2000 | SCFD | RLVS |
|---|---:|---:|---:|---:|---:|
| Image-plane baseline | 78.4 | 81.9 | 72.3 | 61.5 | 84.6 |
| World-grounded, hand-crafted | 72.2 | 61.4 | 70.9 | 65.4 | 80.1 |
| **World-grounded, learned** | **83.1** | 85.9 | 79.9 | **79.5** | 85.0 |
| **Fusion (learned + image-plane)** | **86.5** | **90.6** | **83.8** | **79.5** | **87.9** |

Official RWF-2000 train/validation protocol:

| Method | Accuracy |
|---|---:|
| Image-plane features | 79.8 |
| World-grounded learned, 3-seed ensemble | 84.0 |
| Fusion with image-plane, full 400 clips with fallback | 88.0 |
| MViTv2-S fine-tuned | 91.8 |
| MViTv2-S with world-grounded fusion | 92.3 |

A fine-tuned video transformer remains stronger on pooled curated benchmarks
(95.6% under the same full-corpus protocol). The contribution here is not
absolute accuracy but a compact, interpretable, deployment-oriented alternative
that outperforms deployed feature systems on every dataset and attaches
estimated physical evidence to every decision.

The evaluation also contributes two methodological findings:

1. **Synthetic camera-motion perturbations mislead robustness testing in both
   directions.** They leave image-plane classifiers unharmed, and its false
   alarm rate even drops, while selectively degrading hand-crafted features
   computed from 3D recovery because the warp corrupts mesh recovery itself.
2. **Cross-dataset transfer can fail for semantic rather than representational
   reasons.** Hockey Fights transfers near chance for every representation
   class because its non-violent class, normal play, is itself high-contact and
   high-motion.

## Repository layout

```
wg_violence/          Core package (runs in a standard PyTorch environment)
  wg_features.py        13 metric world-frame interaction features
  selftest.py           Offline unit test of the feature logic (no GPU needed)
  wg_learned.py         Two-stream GRU dynamics model, training and evaluation
  wg_classify.py        Classifier over hand-crafted features
  baseline_2d.py        Image-plane feature baseline
  extract_2d_list.py    List-driven image-plane feature extraction
  train_video.py        MViTv2-S video backbone fine-tuning
  add_camera_motion.py  Synthetic pan, shake, zoom and motion blur
  make_list.py          Deterministic clip lists and train/test splits
  exp_analysis.py       Result tables for the paper
  gvhmr_runner.py       GVHMR output to world joints to features

gvhmr_tools/          Scripts that run inside a GVHMR checkout
  extract_multi.py      Multi-person recovery into one shared world frame
  extract_list.py       List-driven extraction with trajectory saving
  batch_extract.py      Resumable corpus-scale extraction
  exp_camera_robustness.py  Camera-motion severity experiment
  viz_overlay.py        Qualitative figure: frames plus recovered 3D bodies

figures/              Scripts that regenerate every figure in the paper
```

## Installation

Two environments are used because GVHMR pins older dependencies.

**1. GVHMR environment** (3D recovery only). Follow the
[GVHMR installation guide](https://github.com/zju3dv/GVHMR), then copy
`gvhmr_tools/` into the GVHMR checkout as `tools/violence/`:

```bash
git clone https://github.com/zju3dv/GVHMR
cd GVHMR
conda create -y -n gvhmr python=3.10 && conda activate gvhmr
pip install -r requirements.txt && pip install -e .
cp -r /path/to/this/repo/gvhmr_tools tools/violence
export WGVD_ROOT=/path/to/this/repo    # makes wg_violence importable
```

GVHMR additionally needs the SMPL-X body model, which is license gated and must
be downloaded after registering at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/).
Place `SMPLX_NEUTRAL.npz` at `inputs/checkpoints/body_models/smplx/`.

**2. Analysis environment** (features, models, figures):

```bash
conda create -y -n wgvd python=3.10 && conda activate wgvd
pip install -r requirements.txt
```

Verify the core feature logic with no GPU and no data:

```bash
python -m wg_violence.selftest     # expects 7/7 checks passed
```

## Datasets

Datasets are **not** redistributed here. Obtain each from its original source.

| Dataset | Clips | Domain |
|---|---:|---|
| [RWF-2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) | 2,000 | Real surveillance footage |
| [RLVS](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) (Real Life Violence Situations) | 2,000 | In the wild, phone footage |
| [Hockey Fights](https://academictorrents.com/details/38d9ed996a5a75a039b84cf8a137be794e7cee89) | 1,000 | Broadcast sports |
| [SCFD](https://github.com/seymanurakti/fight-detection-surv-dataset) (Surveillance Camera Fight Dataset) | 300 | Public surveillance |

Expected directory layout, with `Fight/` and `NonFight/` subfolders:

```
dataset/
  RWF-2000/{train,val}/{Fight,NonFight}/*.avi
  rlvs/{Fight,NonFight}/*.mp4
  Hockey/{Fight,NonFight}/*.avi
  SCFD/{Fight,NonFight}/*.mp4
```

## Reproducing the experiments

```bash
# 1. Deterministic clip list and train/test split
python -m wg_violence.make_list --dataset-root /path/to/dataset \
    --datasets RWF-2000 rlvs Hockey SCFD --per-class 1000 --out-dir runs/exp

# 2. World-grounded recovery and trajectories (GVHMR environment)
python tools/violence/extract_list.py --list runs/exp/main_list.json \
    --out runs/exp/wg.jsonl --traj-dir runs/exp/traj --k 2

# 3. Image-plane baseline features
python -m wg_violence.extract_2d_list --list runs/exp/main_list.json \
    --out runs/exp/b2.jsonl

# 4. Train the learned dynamics model
python -m wg_violence.wg_learned train --exp runs/exp --epochs 80

# 5. Camera-motion robustness clips
python -m wg_violence.add_camera_motion --list runs/exp/test_list.json \
    --out-dir runs/exp/perturbed --out-list runs/exp/pert_list.json \
    --pan 0.12 --zoom 0.15 --shake 0.035 --blur

# 6. Result tables, and figures
python -m wg_violence.exp_analysis runs/exp
python figures/make_figures.py && python figures/make_diagrams.py
```

The image-plane baseline uses the feature extractor of the MARVEL system, which
is published separately; `baseline_2d.py` imports it and the path is set at the
top of that file.

Runtime: end-to-end extraction is roughly three to eight seconds per five-second
clip on a single RTX 4090, with the top-two person cap and a single video decode
pass. Detection, tracking and per-person pose extraction dominate that cost;
GVHMR inference itself is under half a second per clip.

## Notes and limitations

- The pipeline retains the **top two tracks** per clip, since violence is
  predominantly dyadic. This truncates group violence and discards bystander
  context. Recovery cost is linear in the number of people, so raising the cap
  is a compute choice rather than an architectural one.
- Monocular recovery carries scale and depth uncertainty, so distances and
  velocities are **estimates rather than calibrated measurements**. Validation
  against calibrated multi-person 3D ground truth is future work.
- 3D recovery succeeds on 87% to 100% of clips depending on dataset. Failures
  concentrate on low-resolution, far-field footage and are routed to the
  image-plane fallback.

## Ethical use

This is surveillance technology and false positives carry real cost. The system
is designed for human review, with every alert accompanied by interpretable
metric evidence rather than an opaque score. Person detection and human mesh
recovery backbones are known to exhibit demographic performance disparities that
propagate to any downstream detector, so auditing recovery coverage and accuracy
across demographic groups is necessary before any deployment.

## Citation

```bibtex
@inproceedings{badal2026wgvd,
  title     = {Learning Violence Dynamics in World Coordinates:
               Metric 3D Human Motion for Violence Detection},
  author    = {Badal, Kushal and Alam, Md Tasnim and Yuan, Xiaohong and
               Roy, Kaushik},
  booktitle = {IEEE International Conference on Tools with Artificial
               Intelligence (ICTAI)},
  pages     = {1254--1262},
  year      = {2026},
  doi       = {10.1109/ictai70596.2026.00177}
}
```

This work builds on the image-plane system described in:

```bibtex
@inproceedings{badal2025marvel,
  title     = {MARVEL: Multi-modal Analysis and Reasoning for Violence
               Explanation with Large Language Models},
  author    = {Badal, Kushal and Dasgupta, Subhram and Alam, Md Tasnim and
               Yuan, Xiaohong and Roy, Kaushik},
  booktitle = {IEEE International Conference on Machine Learning and
               Applications (ICMLA)},
  pages     = {615--622},
  year      = {2025},
  doi       = {10.1109/icmla66185.2025.00090}
}
```

## Acknowledgements

This work uses [GVHMR](https://github.com/zju3dv/GVHMR) for world-grounded human
motion recovery, [SMPL-X](https://smpl-x.is.tue.mpg.de/) for the body model, and
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for detection
and tracking.

## License

MIT, see [LICENSE](LICENSE). Datasets and third-party models retain their own
licenses.
