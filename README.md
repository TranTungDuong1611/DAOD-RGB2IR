# DAOD-RGB2IR

FLIR RGB → IR Unsupervised Domain Adaptive Object Detection (**FCOS + ResNet50-FPN**, 5-stage `E5_v2` Stage-2-Only `RandomMono-SRD` + F-LSeSim GAN Bridge, Dual-Timescale EMA `teacher_ir` / `teacher_slow` + Frozen `teacher_rgb_clean` Oracle & Projected Feature Consistency).

## Documentation

- **[Ablation Study, Benchmarks, Settings & Roadmap](ablation_study/README.md)** — Nguồn tổng hợp duy nhất về các mốc kỷ lục, cấu hình mặc định, kết quả ablation (cả Teacher/FC lẫn miền trung gian phổ `RandomMono-SRD`), quyết định thiết kế (`D1–D7`), TODO và lệnh chạy chuẩn.
- **[SAGA + GAN Bridge Workflow](docs/GAN_BRIDGE_WORKFLOW.md)** — Tài liệu kỹ thuật cho `--workflow gan_bridge` (4 domain, 5 stage, 3-role teacher routing, Frozen Clean RGB Oracle, `1×1 Conv` FC Projector, GAN artifact contract, disjoint split, checkpoint/resume).
- **[IR Pseudo-Label Diagnostics](docs/PSEUDO_LABEL_EVALUATION.md)** — Tài liệu kỹ thuật cho `--eval-pseudo-labels`, định nghĩa các metric kiểm định pseudo-label và script chẩn đoán offline `tools/diagnose_slow_teacher.py`.
