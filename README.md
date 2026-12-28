# DAOD-RGB2IR

FLIR RGB → IR Unsupervised Domain Adaptive Object Detection (FCOS + ResNet50-FPN).

## Documentation

- **[Ablation Study, Benchmarks, Settings & Roadmap](ablation_study/README.md)** — Nguồn tổng hợp duy nhất về các mốc kỷ lục, cấu hình mặc định, kết quả ablation, quyết định thiết kế (`D1–D6`) và TODO.
- **[SAGA + GAN Bridge Workflow](docs/GAN_BRIDGE_WORKFLOW.md)** — Tài liệu kỹ thuật cho `--workflow gan_bridge` (4 domain, 5 stage, GAN artifact contract, disjoint split, checkpoint/resume).
- **[IR Pseudo-Label Diagnostics](docs/PSEUDO_LABEL_EVALUATION.md)** — Tài liệu kỹ thuật cho `--eval-pseudo-labels` và định nghĩa các metric kiểm định pseudo-label.
