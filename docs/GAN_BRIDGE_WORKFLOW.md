# FCOS: RGB, Intermediate Bridge, GAN-IR and Real IR

Use `--workflow gan_bridge` to train a detector with two intermediate domains:
a synthetic intermediate view (`randommono_srd` by default, or
`randommono_clahe_bezier` / `saga`) and a frozen RGB→IR GAN view (`ir_gan`). Each
iteration uses one domain batch. The scheduler interleaves domains according to
the 5-stage **`E5_v2` Stage-2-Only `SRD`** ratios below rather than training on
long contiguous domain blocks.

| Stage | Default End (`12,000` iters) | RGB | Intermediate (`randommono_srd` / `randommono_clahe_bezier` / `saga`) | GAN-IR | Real IR |
| --- | --- | --- | --- | --- | --- |
| 1: RGB warmup | `12.5%` (`1,500`) | 100% | 0% | 0% | 0% |
| 2: anti-shock dual bridge | `29.2%` (`3,500`) | 50% | 30% (`600` SRD) | 20% (`400`) | 0% |
| 3: GAN-dominant transition | `58.3%` (`7,000`) | 30% | 0% | 60% (`2,100`) | 10% |
| 4: GAN-heavy adaptation | `83.3%` (`10,000`) | 20% | 0% | 60% (`1,800`) | 20% |
| 5: target focus | `100.0%` (`12,000`) | 20% | 0% | 40% (`800`) | 40% |

Counts approach the requested ratios over time; short stages may not contain a
complete ratio period. Stage boundaries round upward to whole iterations. For
fewer than five iterations, some later stages can be empty.

## Run

The existing project environment must provide PyTorch, Torchvision, OpenCV
(with `cv2.createCLAHE`), and `pycocotools` for COCO evaluation.

```bash
python example_flir.py \
  --data_root /path/to/flir/align \
  --workflow gan_bridge \
  --gan-weights /path/to/latest_net_G_A.pth \
  --pretrained-rgb-teacher /path/to/best_rgb_teacher.pth \
  --pretrained-rgb-teacher-key rgb_teacher \
  --fc-use-projector \
  --output_dir outputs/gan_bridge_clean_rgb \
  --eval-pseudo-labels
```

In PowerShell, put the command on one line or replace the shell continuation
backslashes with PowerShell backticks. Paths above are placeholders.

Key default settings on `feat/unified-srd-clean-rgb-oracle`:
- **Intermediate domain (`--intermediate-domain randommono_srd`):** pure-PyTorch GPU 6-step
  `RandomMono-SRD` (letterbox-fixed `04f759a`) calibrated once on disjoint unlabeled `ir_train`
  (48-bin 1D Radial PSD + Gamma-Anchored DC + MAD Haar SWT Denoise + Noise-Gated DDE).
  Switchable to `randommono_clahe_bezier` or `saga`; toggle denoising with `--srd-denoise` / `--no-srd-denoise`.
- **`E5_v2` Stage-2-Only `SRD` ratios:** `10:0:0:0 → 5:3:2:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4`
  (keeps `SRD` anti-shock buffer in Stage 2, then reallocates Stages 3–5 budget to `ir_gan` = `5,100` iters).
- `total_iters = 12000`, `batch_size = 4`, `grad_accum_steps = 1`, `base_lr = 0.004`,
  `warmup_iters = 1000`, `cosine_decay_start_fraction = 0.6`, `min_lr_ratio = 0.25` (floor `0.001`).
- `strong_aug = True`, `strong_aug_erasing = False`, `strong_aug_stage1_only = True`
  (mild photometric + Small-Patch MIC `prob=0.8, patch=32, ratio=0.35` on `ir_real` in Stages 2–5).
- **D1 Stage-5 IR threshold lock:** `ir_teacher.phase4 = (0.015, 0.35)` matching `phase3`
  (override via `--ir-phase4-top-ratio` and `--ir-phase4-min-hm`).
- **Optional Frozen Clean RGB Oracle:** `--pretrained-rgb-teacher <ckpt>` (with
  `--pretrained-rgb-teacher-key rgb_teacher|student`, default `rgb_teacher`).
- **Optional Feature Consistency Projector:** `--fc-use-projector` / `--no-fc-use-projector`
  (default `False`).

`--bridge-phase-fractions` gives five cumulative stage end fractions (default
`0.125 0.29166 0.58333 0.83333 1.0`). The legacy `--phase1-end`, `--phase2-end`
and `--phase3-end` flags are rejected for this workflow because they cannot
describe its five stages. Teacher initialization defaults to half of Stage 1
(`ema.start_steps = 750` at `12,000` iters) to warm-smooth `teacher_slow` (`rgb_teacher`),
then seeds `teacher_ir` from `teacher_slow` at the start of Stage 2.

`--domain-sampling` controls the original curriculum workflow. The GAN bridge
always uses per-iteration interleaving. `--workflow curriculum` and
`--workflow rgb_baseline` still work without GAN weights.

The original curriculum's `--phase4-rgb-ratio` controls its final-stage RGB
supervision. GAN bridge uses its own four-domain ratios instead, including in
the final stage. Its source GT weight remains `--bridge-source-sup-weight`.

Optional fixed-subset and final full IR teacher audits are available with
`--eval-pseudo-labels`; see [pseudo-label evaluation](PSEUDO_LABEL_EVALUATION.md).
Their cadence is independent of the domain chosen for a training iteration.

## Required GAN artifact

Supply a pretrained **RGB -> IR** generator with 3 input channels, 1 output
channel, `ngf=64`, 9 residual blocks, reflection padding and instance normalization
without affine parameters, running statistics or dropout. Its tensor names match
the [`ResnetGenerator` in the upstream CycleGAN project](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py).
The local implementation is in `models/cyclegan_generator.py`.

The loader accepts a generator state dict, a `state_dict` wrapper, or a state dict
with a uniform `module.` prefix. Loading is strict; a different architecture or
the wrong translation direction must be corrected at the artifact/configuration
level. No repository is cloned and no pretrained teacher detector checkpoint is
required.

The GAN stays frozen, in evaluation mode and outside the detector optimizer.
Only GAN-IR iterations call it. Images enter as RGB floats in `[0,1]`, are mapped
to `[-1,1]` for the generator and back to `[0,1]` afterward. The single output
channel is repeated three times for FCOS. Translation is done one image at a time
to limit generator activation memory. Odd spatial sizes are padded on the bottom
and right, then cropped back to their original size.

## Views, GT, 3-Role Teacher Routing & Feature Consistency

RGB, Intermediate (`randommono_srd`, `randommono_clahe_bezier`, or `saga`), and GAN-IR each consume
a batch from the same labeled RGB loader (with LVIS Repeat Factor Sampling
`rgb_rfs_threshold=0.25`). Real IR uses the unlabeled IR loader. Shared horizontal
flipping happens before appearance conversion, and teacher/student detector
forwards reuse the student's selected resize.

When `--pretrained-rgb-teacher` is supplied, the workflow activates **3 distinct
teacher roles** with **zero extra teacher forwards per step** (at most 2 KD terms
per step):
1. **`teacher_ir`** (Fast EMA of `student`): target-domain adaptation on `intermediate` (S3–S5), `ir_gan` (S2–S5), and `ir_real` (S3–S5).
2. **`teacher_slow`** (Slow EMA of `student`, key `"rgb_teacher"` in checkpoints): temporal anti-confirmation-bias anchor on `rgb` (S2–S5) and `ir_real` (S3–S5, weights `0.5 / 0.4 / 0.3`).
3. **`teacher_rgb_clean`** (Frozen RGB Oracle, `eval() + requires_grad=False`, never EMA-updated): replaces `teacher_slow` **only** on paired-RGB domains (`intermediate` and `ir_gan`) for both **Privileged RGB KD** and **Feature Consistency** (one shared RGB forward reused by both losses). Never runs on `ir_real`.

| Stage & Domain | GT | KD Teacher(s) (weights) | Feature Consistency Teacher | EMA Target |
| --- | --- | --- | --- | --- |
| S1 (`rgb`) | Yes | None | Off | `teacher_slow` (from `ema_start`) |
| S2–S5 (`rgb`) | Yes | `teacher_slow` (`1.0`) | Off | `teacher_slow` |
| S2 (`intermediate`) | Yes | `teacher_rgb_clean` (`1.0`, or `teacher_slow` if unset) | `teacher_rgb_clean` (reused) | `teacher_slow` |
| S3–S5 (`intermediate`) | Yes | `teacher_ir` + `teacher_rgb_clean(rgb)` (`0.4 / 0.3 / 0.2`) | `teacher_rgb_clean` (reused) | `teacher_ir` |
| S2–S5 (`ir_gan`) | Yes | `teacher_ir` + `teacher_rgb_clean(rgb)` (`0.4 / 0.3 / 0.2 / 0.1`) | `teacher_rgb_clean` (reused) | `teacher_ir` |
| S3–S5 (`ir_real`) | **No** | `teacher_ir` + **`teacher_slow`** (`0.5 / 0.4 / 0.3`) | Off | `teacher_ir` |

**Feature Consistency (`P3–P5` object-level ROIAlign `3×3` cosine):**
- Controlled by `--color-consistency-weight` (default `0.5` on `intermediate`),
  `--gan-feature-consistency-weight` (default `0.25` on `ir_gan`), and
  `--feature-consistency-stage5-scale` (default `0.5`).
- With `--fc-use-projector`, an identity-initialized (`nn.init.dirac_`) per-level
  `1×1 Conv2d(C, C, bias=False)` (`FeatureConsistencyProjector`) projects `student_rois`
  into the teacher's feature space before cosine alignment. It trains jointly at `base_lr`,
  is saved/restored in checkpoints for resume, and is discarded at inference without
  modifying `student.state_dict()`.

When `--intermediate-domain saga` is selected, SAGA blends object regions toward
grayscale using source GT boxes; student/teacher alphas default to
`1.0 0.0 0.0 0.0 0.0` and `1.0 1.0 0.0 0.0 0.0` (configurable via
`--bridge-saga-student-alphas` and `--bridge-saga-teacher-alphas`).
`--bridge-saga-teachers` defaults to `none rgb ir ir ir`.

The five domain stages map to the existing four loss/HM policies as
`phase1, phase2, phase3, phase3, phase4`, with `ir_teacher.phase4` locked to
`(0.015, 0.35)` by default (D1). Dense FCOS distillation, class-balanced HM
filtering (`class_balance_min_share=0.15`, `class_min_hm_scales=(0.9, 1.0, 0.75)`),
and component loss weights are retained. In Stage 5, source-derived batches keep
GT weight controlled by `--bridge-source-sup-weight` (default `1.0`). Real IR
never receives GT. RTC and Direct Gate are not part of this workflow.

## Resume and logs

Repeat the same training command and add:

```bash
--resume output_flir/gan_bridge/final_model.pth
```

Checkpoints contain `student`, `rgb_teacher` (`teacher_slow`), `ir_teacher`,
optional `fc_projector` (when `--fc-use-projector` is enabled, restored strictly on
resume), optional `ir_spectral_stats` (fitted `RandomMono-SRD` target IR spectral stats,
restored on resume), `clean_rgb_teacher_source` metadata, optimizer, LR scheduler, domain
allocation progress, global step, teacher initialization state and evaluation
history. Metadata contains only model settings for standalone COCO evaluation.
Training restores runtime state directly, without comparing experiment metadata
or GAN generator identity. Existing checkpoints with the older metadata format
remain loadable. The domain scheduler restores its own state, so keep the same
stage schedule and `total_iters` when continuing the domain sequence.

Domain sequence continuation is deterministic. Complete numerical reproduction is
not promised: existing data-loader cursor/RNG state is not checkpointed. If a
forward throws or training is interrupted before an iteration completes, its
domain allocation is rolled back so the final checkpoint still matches the last
completed global step; consumed loader samples are not rolled back.

Iteration logs show the appearance domain, source loader, stage `1/5`–`5/5`, ratio,
teacher names, EMA target, loss components and SAGA alpha when applicable. Evaluation
continues using the project's existing AP50 and loss/HM phase labels; stages 3/4
share the adaptation policy. A real GAN checkpoint and FLIR data are needed to
measure accuracy; automated smoke tests do not establish an AP gain.

Training loaders use an ordered disjoint partition of `align_train.txt`: the first
`N // 2` IDs supply labeled RGB source images, and the remaining IDs supply
unlabeled real-IR target images. For an odd number of IDs, the extra ID belongs
to the target group. The manifest order is preserved and the partition is made
before filtering missing image files. Duplicate IDs and manifests with fewer than
two IDs are rejected. Split files are read from the data root, or from
`ImageSets/Main/` when absent at the root; the files themselves are not modified.

RGB, SAGA and GAN-IR all use the same source group. The curriculum and RGB-baseline
train loaders use this source partition too. Validation loaders and standalone
evaluation still use the complete `align_validation.txt` manifest. This implements
the disjoint training principle; matching the exact D3T benchmark also requires
matching its image IDs, ordering and evaluation protocol.

Start a new experiment and output directory when moving from the previous shared
RGB/IR training set to this partition. Resuming an old checkpoint does not erase
its earlier exposure to both modalities of the same scenes; the checkpoint loader
does not currently validate this data-partition change.

Inspect translated real samples before a long experiment: reusing RGB boxes
assumes the GAN preserves object geometry, which a tensor shape check alone
cannot establish.

## Verification

```bash
python -m pytest tests -q
```

The test suite includes bridge range/shape contracts, strict weight loading, SAGA,
`randommono_clahe_bezier`, and `randommono_srd` views (`tests/test_randommono_srd.py`),
all five `E5_v2` domain allocations, 3-role teacher routing & zero-extra-forward
guarantees (`tests/test_clean_rgb_oracle_kd.py`), end-to-end unified pipeline &
checkpoint resume parity (`tests/test_unified_pipeline.py`), `FeatureConsistencyProjector`
identity parity & strict checkpoint resume, dense distillation with a real Torchvision
FCOS head and lightweight backbone, standalone Kaggle notebook SHA-256 sync, bridge
diagnostics (`tests/test_bridge_diagnostics.py`), and offline pseudo-label diagnostics.
