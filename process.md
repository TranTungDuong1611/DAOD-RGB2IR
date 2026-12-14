# Nhật Ký Nghiên Cứu & Thực Nghiệm — UDA RGB→IR Object Detection (FLIR-Aligned)

> **Cập nhật lần cuối:** 2026-12-14  
> **Repository:** `DAOD-Duccuong` (FCOS ResNet50-FPN, PyTorch / Torchvision)  
> **Kỷ lục hiện tại (All-Time Best):** **`AP = 39.17% | AP50 = 73.71% | AP75 = 35.73%`** (`ir_teacher`, nhánh `feat/privileged-rgb-kd` chạy lịch 11k — `priv_rgb_11k_pure`)  
> **Nhánh mới nhất vừa hoàn thiện code (chờ chạy GPU):** `feat/mfr-ir-11k` (`4a8321c`, tích hợp **Asymmetric Training-Only Masked IR Feature Reconstruction Head** + lịch 11k, đã qua `ruff` và `379 passed, 153 subtests passed`)

---

## Mục lục

1. [Tổng quan bài toán, ràng buộc UDA & bối cảnh tài liệu](#1-tổng-quan-bài-toán-ràng-buộc-uda--bối-cảnh-tài-liệu)
2. [Hành trình cải tiến cốt lõi — Các mốc tăng điểm (Chặng 0 → Chặng IV)](#2-hành-trình-cải-tiến-cốt-lõi--các-mốc-tăng-điểm-chặng-0--chặng-iv)
3. [Bảng tổng hợp kết quả thực nghiệm (Master Results)](#3-bảng-tổng-hợp-kết-quả-thực-nghiệm-master-results)
4. [Các giả thuyết đã thử nhưng không vượt kỷ lục & Chẩn đoán nguyên nhân](#4-các-giả-thuyết-đã-thử-nhưng-không-vượt-kỷ-lục--chẩn-đoán-nguyên-nhân)
5. [Hướng mới nhất vừa hoàn thiện code: `feat/mfr-ir-11k`](#5-hướng-mới-nhất-vừa-hoàn-thiện-code-featmfr-ir-11k)
6. [Lộ trình các hướng sắp làm (Roadmap ưu tiên)](#6-lộ-trình-các-hướng-sắp-làm-roadmap-ưu-tiên)

---

## 1. Tổng quan bài toán, ràng buộc UDA & bối cảnh tài liệu

### 1.1. Thiết lập bài toán & chuẩn đánh giá
- **Bài toán:** *Unsupervised Domain Adaptive Object Detection (UDAOD)* chuyển miền từ ảnh ánh sáng nhìn thấy (**RGB**, có nhãn bounding box) sang ảnh hồng ngoại nhiệt (**IR / LWIR**, hoàn toàn **không có nhãn** trong lúc huấn luyện).
- **Bộ dữ liệu:** **FLIR ADAS Aligned** theo giao thức chia tách rời không ghép cặp (*strict unpaired / disjoint split*, tương thích với D3T / SwitchMix):
  - **Miền nguồn (RGB train có nhãn):** ~2.064 ảnh.
  - **Miền đích (IR train không nhãn):** ~2.065 ảnh (tách rời hoàn toàn về ID/cảnh với RGB train để tránh rò rỉ cặp ảnh).
  - **Tập đánh giá (IR val):** ~1.013 ảnh nhiệt thật.
  - **3 lớp mục tiêu:** `person`, `car`, `bicycle` (trong đó `bicycle` rất hiếm và mảnh, là điểm nghẽn chính của `AP` và `AP75`).
- **Kiến trúc detector cơ sở:** Torchvision `FCOS` backbone `ResNet50-FPN` (`COCO` pretrained), 1 mô hình Student và 2 mô hình Teacher EMA (`rgb_teacher`, `ir_teacher`).
- **Lưu ý chuẩn học thuật khi suy luận & báo cáo:** Trong hệ Mean Teacher / Dual-Teacher (D3T, SwitchMix, AT, CMT), **`ir_teacher`** là bản trung bình trượt EMA của chính mạng Student (cùng 100% kiến trúc, cùng số tham số, 0 chi phí inference phụ) nên việc chọn `best_ir_teacher.pth` để suy luận và báo cáo điểm chính là **hoàn toàn chuẩn mực** trong cộng đồng DAOD.

### 1.2. Tính hợp lệ học thuật của hướng dịch ảnh (F-LSeSim) + học có giám sát
- Việc huấn luyện một mạng dịch ảnh không cặp (*unpaired image-to-image translation* như CycleGAN, CUT, **F-LSeSim CVPR 2021**) từ ảnh RGB nguồn sang ảnh IR giả rồi kế thừa nhãn bounding box của miền nguồn để học có giám sát là **hướng kinh điển và được chấp nhận rộng rãi** trong UDA Object Detection (ví dụ: *CyCADA ICML 2018*, *Diversify & Match CVPR 2019*, *Progressive DA WACV 2020*, *DUNIT CVPR 2020*, *UMT CVPR 2021*, *AugGAN-Det PR 2023*, *ThermalDiffusion ICRA-W 2025*).
- **Điều kiện bắt buộc để reviewer chấp thuận trong bài báo strict UDA:**
  1. Mạng dịch ảnh (F-LSeSim) phải được huấn luyện **hoàn toàn không cặp** và **chỉ trên tập train** (tuyệt đối không chạm vào tập val IR và không dùng cặp RGB–IR đã căn chỉnh).
  2. Trong bảng Ablation cần chứng minh rõ phương pháp của ta **vượt xa** baseline `Source-only RGB` và `RGB + F-LSeSim supervised only` (khẳng định đóng góp chính nằm ở khung chuyển miền 5 giai đoạn, Dual-Teacher + Privileged RGB KD, Canonical FPN Spatial Cosine FC, Small-Patch MIC, và các mô-đun mới như MFR — chứ không chỉ "ăn nhờ" chất lượng ảnh sinh từ GAN).

### 1.3. Bối cảnh các công bố liên quan (Cập nhật tới cuối 2026)
| Công bố | Hội nghị / Tạp chí | Thời điểm | Detector / Setting | Cơ chế chính & Ghi chú so sánh |
|---|---|---:|---|---|
| **D3T** (Do et al.) | CVPR | 06/2024 | FCOS, FLIR disjoint | Dual-Teacher + Zigzag learning. Mốc chuẩn FLIR: **`69.30% AP50`** (Baseline `65.81%`). |
| **SAGA** (Manjunath et al.) | CVPRW (PBVS) | 06/2025 | D3T / CMT, FLIR + IndraEye | Semantic-Aware Gray color Augmentation, tăng `+0.4%` đến `+7.6%` mAP. |
| **SS-DC** (Zhang et al.) | arXiv:2507.12017 | 07/2025 | FLIR-ADAS UDAOD | Tách/ghép đặc trưng không gian–phổ (*SAID*). |
| **VIDA** (Park et al.) | ICIP | 09/2025 | FLIR / KAIST | Tận dụng Large Vision-Language Model cho UDA RGB→IR. |
| **SwitchMix** (Kim, Do, Ahn, Hwang) | ICEIC | 01/2026 | FCOS, FLIR disjoint | Cùng nhóm tác giả D3T; Dual-level Mix Teacher. **Đang thấp hơn bản hiện tại của ta (`73.71% AP50`).** |
| **HDAM** (Liu et al.) | JICN Vol. 2 No. 3 | 07–08/2026 | Faster R-CNN, Visible-FLIR→Thermal-FLIR | Attention phân cấp (`ECA`, `MGSD`, `ICA`), đạt `53.5% AP50` (khác backbone/split, dẫn chứng ở *Related Work*). |
| **UAV RGB-to-IR Translation** | arXiv:2609.02556 | 09/2026 | RF-DETR, UAV | Dịch ảnh RGB→IR (Diffusion/GAN) cho detector hồng ngoại — xác nhận hướng dịch ảnh vẫn rất nóng năm 2026. |
| **Thermal-Det** (Ranasinghe et al.) | CVPR | 2026 | Open-Vocab Thermal | Chưng cất từ frozen RGB teacher + LLM không cần nhãn nhiệt. |
| **TherA** | CVPR | 2026 | Thermal Translation | Dịch RGB→Thermal chú trọng đặc trưng vật lý bức xạ nhiệt. |
| **InfraNet / QualGate** (Feng et al.) | ECCV | 2026 | FLIR-Aligned / LLVIP (paired) | Kiến trúc bất đối xứng dùng nhánh RGB phụ trợ khi train qua cổng chất lượng `QualGate`, bỏ hẳn khi inference (`0` chi phí thêm). |

> **Định vị hiện tại:** Trên đúng giao thức chuẩn **FCOS + FLIR-Aligned disjoint 3 lớp (`person, car, bicycle`)**, bản tốt nhất của ta (`39.17% AP / 73.71% AP50 / 35.73% AP75`) đã vượt xa mốc **D3T (`69.30% AP50`, +4.41%)** và vượt **SwitchMix (ICEIC 01/2026)**. Các xu hướng hàng đầu CVPR/ECCV 2026 (bất đối xứng training-only, chưng cất RGB có chọn lọc, 0 chi phí inference) hoàn toàn trùng khớp với định hướng kiến trúc hiện tại của dự án.

---

## 2. Hành trình cải tiến cốt lõi — Các mốc tăng điểm (Chặng 0 → Chặng IV)

Trục phát triển chính đi qua 5 chặng rõ rệt, mỗi chặng đều giải quyết một nút thắt cụ thể quan sát được từ dữ liệu thực nghiệm:

```text
feat/fcos-distillation (3401797)  [Chặng 0: Baseline gốc]
  └── feat/gan-bridge-feature-consistency (4b90222)
        └── feat/gan-bridge-feature-consistency-ver2 (48441b6)  [Chặng I: 35.19 AP / 69.97 AP50]
              ├── feat/dual-teacher-ir-real-kd (ac3e3cc)
              ├── feat/small-object-bicycle-kd (f8a15e8)
              └── feat/fpn-level-feature-consistency (ddb62ea)
                    └── feat/gan-bridge-full-upgrades (2f73242) [Chặng II: 38.32 AP / 72.63 AP50]
                          └── feat/privileged-rgb-kd (97dcefa)  [Chặng III (10k): 38.90 AP / 73.54 AP50]
                                ├── priv_rgb_11k_pure (11k run) [Chặng IV (11k): 39.17 AP / 73.71 AP50 ★ BEST]
                                └── feat/mfr-ir-11k (4a8321c)   [Chặng V: MFR Head + 11k — Sẵn sàng chạy]
```

### Chặng 0 — Baseline khởi điểm (`feat/fcos-distillation`, commit `3401797`)
- Khung `gan_bridge` 5 giai đoạn chia đều (`20%` mỗi giai đoạn, `10.000` iter), tỷ lệ batch `RGB : MID : GAN-IR : IR-real` = `10:0:0:0 → 5:3:2:0 → 3:3:3:1 → 2:2:4:2 → 1:1:2:6`.
- Miền trung gian dùng trộn ảnh kiểu `SoftSAGA`; `ir_real` chỉ dùng 1 thầy (`ir_teacher`); chưa có Feature Consistency; tắt `center_sampling_radius=0.0`; box loss dùng `IoU`; KD top-K toàn cục không cân bằng lớp; LR dùng `MultiStepLR(70000,)` (gần như phẳng suốt 10k iter).
- **Lỗi tiềm ẩn phát hiện sau này:** hệ số `weight_logits = 4.0` vô tình nhân đè luôn vào `sup_loss_cls` của nhánh học có giám sát.

### Chặng I — Xây dựng nền tảng Cầu nối Trung gian + Feature Consistency (`feat/gan-bridge-feature-consistency` `4b90222` → `feat/gan-bridge-feature-consistency-ver2` `48441b6`)
Các nâng cấp chính đã đưa vào:
1. **Miền trung gian thuần (`MID`, `α = 0`):** `RandomMono → CLAHE (clip=2.0, tile=8×8, strength=0.5) → Positive Bézier (p=0.8, invert_prob=0.0)` — khử thiên kiến màu sắc, tăng tương phản cục bộ mà không đảo cực sắc độ làm lẫn người/nền.
2. **Tải trọng số F-LSeSim (`flsesim_resume_latest.pth`)** cho nhánh `ir_gan`, sinh ảnh nhiệt giả giữ cấu trúc hình học tốt hơn CycleGAN thuần.
3. **Feature Consistency P3–P5 bản đầu tiên:** ROIAlign `7×7` gộp trung bình trên cả 3 tầng P3–P5 dùng mất mát L1 (`weight = 3.0` cho MID, `1.5` cho GAN-IR; giảm một nửa ở Stage 5).
4. **Sửa lỗi trọng số loss (`cb8ce63`):** tách hẳn `sup_weight = (1.0, 1.0, 1.0)` khỏi `weight_logits = 4.0` của KD.
5. **Làm mượt `rgb_teacher` ngay từ Stage 1 (`542597e`):** bật EMA từ giữa Stage 1 (`ema.start_steps = warmup_end // 2`) kèm bộ đếm cập nhật EMA độc lập (`ema_updates`) cho từng teacher để warmup hệ số trượt công bằng.
6. **Lịch LR Flat-then-Cosine (`121dfdc`):** giữ phẳng đến 60% tổng số bước (`decay_start=0.6`), sau đó giảm theo cosine xuống sàn `min_lr_ratio=0.25`; đồng thời theo dõi và lưu riêng `best_ir_teacher.pth`.
7. **Tăng cường dữ liệu cho Student & Small-Patch MIC (`83ad67e`):** photometric theo từng ảnh (`blur=0.25`, brightness/contrast `0.5`) và **Small-Patch MIC** (cảm hứng từ *Hoyer et al., CVPR 2023*, hạ kích thước vá xuống `32×32` và tỷ lệ che `35%`, xác suất `0.8`, tô bằng giá trị trung bình kênh của chính ảnh đó trên `ir_real` để không xóa sổ vật thể nhỏ).
8. **Làm mềm Stage 5:** đổi tỷ lệ batch từ `1:1:2:6` sang **`2:1:3:4`** (giữ 20% RGB + 10% MID + 30% GAN-IR để neo nhãn sạch, tránh trôi tự học khi `ir_real` chiếm tới 60%).
- **Kết quả đạt được (`ver2`, 10k, RGB teacher trên IR val):** **`AP = 35.19% | AP50 = 69.97%`** (`AP50/bicycle ≈ 56.6%`, `AP75/bicycle ≈ 11.4%`, `AP_small ≈ 21.7%`).
- **Phát hiện then chốt từ thực nghiệm:** Khi đánh giá trực tiếp các teacher bằng `--model-key all`, ta phát hiện **`rgb_teacher` vẫn giữ độ chính xác rất cao và ổn định trên miền IR** ở các giai đoạn muộn vì nó không bao giờ bị cập nhật EMA trên nhãn giả nhiễu của `ir_real`. Đây chính là cơ sở trực tiếp sinh ra ý tưởng Dual-Teacher ở Chặng II và Privileged RGB KD ở Chặng III!

### Chặng II — Bộ 3 nâng cấp lớn (`feat/gan-bridge-full-upgrades`, commit `2f73242`)
Được phát triển độc lập trên 3 nhánh rồi hợp nhất sạch sẽ:
1. **Dual-Teacher KD trên `ir_real` (`feat/dual-teacher-ir-real-kd`, `ac3e3cc`):**
   - Cả `ir_teacher` và `rgb_teacher` cùng suy luận trên ảnh IR thật sạch (cùng dùng ngưỡng lọc chặt của nhánh IR), kết hợp tuyến tính lồi với tỷ trọng `rgb_teacher` giảm dần **`50% / 40% / 30%`** qua Giai đoạn 3–5.
   - Chỉ cập nhật EMA cho `ir_teacher` sau bước `ir_real`, giữ `rgb_teacher` hoàn toàn sạch làm mỏ neo ổn định.
2. **Nâng cấp Vật thể nhỏ & Lớp hiếm `bicycle` (`feat/small-object-bicycle-kd`, `f8a15e8`):**
   - Bật **`center_sampling_radius = 1.5`** trong FCOS để hạn chế anchor nhiễu ở rìa hộp vật thể nhỏ.
   - Chuyển mất mát hộp có giám sát sang **`GIoU`**.
   - **Class-Balanced KD Top-K:** bảo đảm tỷ phần tối thiểu `min_share = 0.15` cho từng lớp trong ngân sách Top-K, kết hợp hệ số nhân lên ngưỡng `min_hm` gốc theo lớp là **`(0.9, 1.0, 0.75)`** cho `(person, car, bicycle)` — tức hạ nhẹ ngưỡng lọc cho `person` (`×0.9`) và `bicycle` (`×0.75`) để tránh bỏ sót lớp hiếm/nhỏ.
   - **LVIS Repeat Factor Sampling (`t = 0.25`)** chỉ áp dụng trên dataloader RGB miền nguồn để tăng tần suất xuất hiện của các ảnh chứa `bicycle`.
3. **Canonical FPN-Level Spatial Cosine Feature Consistency (`feat/fpn-level-feature-consistency`, `ddb62ea`):**
   - Thay vì gộp chung `7×7` cả P3–P5 bằng L1 (làm vật thể nhỏ bị trộn nền trên P5), mỗi hộp GT được gán vào **đúng 1 tầng FPN chuẩn tắc** theo quy tắc `s0 = 112` (`√(w·h) < 112 → P3`, `[112, 224) → P4`, `≥ 224 → P5`) kèm chuẩn hóa chỉ trên các tầng có vật thể.
   - Dùng ROIAlign **`3×3` bảo toàn cấu trúc không gian cục bộ** và **khoảng cách Cosine** (bất biến theo biên độ độ sáng/tương phản giữa RGB và ảnh nhiệt), trọng số `0.5` cho MID, `0.25` cho GAN-IR (giảm một nửa ở Stage 5 còn `0.25` và `0.125`).
- **Kết quả đạt được (`10k`):** **`AP = 38.32% | AP50 = 72.63% | AP75 = 34.53%`** — bước nhảy vọt **+3.13% AP và +2.66% AP50** so với `ver2` (`AP_small` nhảy từ `~21.7% → 25.34%`, `AP50/bicycle` từ `~56.6% → 58.90%`, `AP75/bicycle` từ `~11.4% → 14.55%`)!

### Chặng III — Đột phá Privileged Cross-Domain RGB KD (`feat/privileged-rgb-kd`, commit `97dcefa`)
- **Ý tưởng cốt lõi ("0 thêm forward pass"):** Khi tính Feature Consistency cho nhánh `MID` và `GAN-IR`, đầu ra của `rgb_teacher(ảnh RGB gốc sạch)` vốn đã được tính sẵn trong bộ nhớ nhưng trước đó chỉ lấy feature FPN rồi bỏ phần dự đoán `(logits, box, quality)`. Vì `MID` khớp pixel 100% và `F-LSeSim` bảo toàn cấu trúc hình học với ảnh RGB gốc, ta tái sử dụng trực tiếp đầu ra đặc quyền (*privileged*) này để dạy kèm Student song song với `ir_teacher` theo tổ hợp lồi:
  - Trên **`MID` (Giai đoạn 3–5):** tỷ trọng `RGB_priv` giảm dần **`40% / 30% / 20%`**.
  - Trên **`GAN-IR` (Giai đoạn 2–5):** tỷ trọng `RGB_priv` giảm dần **`40% / 30% / 20% / 10%`** (dùng ngưỡng lọc nhánh RGB).
  - Sau các bước này vẫn chỉ cập nhật EMA cho `ir_teacher` để `rgb_teacher` không bị nhiễm miền.
- **Kết quả đạt được (`10k`, `best_ir_teacher.pth`):**
  - **`ir_teacher`:** **`AP = 38.90% | AP50 = 73.54% | AP75 = 35.16%`** (**+0.58 AP / +0.91 AP50** so với `full-upgrades`).
  - Đặc biệt: **`AP_large` tăng vọt +5.89%** (`52.65% → 58.54%`), **`AP50/bicycle` vượt mốc 60% (`60.54%`)**, `AP75/bicycle` đạt `15.32%`, và cả `rgb_teacher` (`38.79 / 73.25`) lẫn `student` (`38.49 / 72.76`) đều tăng đồng đều!

### Chặng IV — Kỷ lục hiện tại: Lịch 5 giai đoạn 11k iterations (`priv_rgb_11k_pure`)
- Sau khi phát hiện từ nhánh thử nghiệm `feat/priv-rgb-11k-tight-p4` rằng việc kéo nhẹ tổng bước lên `11.000` với phân bổ giai đoạn hợp lý là có ích (chỉ hỏng vì siết ngưỡng `min_hm`), ta chạy lại chính mã nguồn sạch của `feat/privileged-rgb-kd` ở cấu hình **11k thuần**:
  - `--total_iters 11000`
  - `--bridge-phase-fractions 0.13636 0.31818 0.54545 0.81818 1.0` → kết thúc 5 giai đoạn tại **`1.500 / 3.500 / 6.000 / 9.000 / 11.000`** (thời lượng từng giai đoạn: `1.5k / 2.0k / 2.5k / 3.0k / 2.0k`, `ema.start = 750`, `decay_start = 6.600`).
  - Giữ nguyên ngưỡng lọc gốc `ir_teacher.phase4 = (0.030, 0.25)`.
- **Kết quả đạt được (`best_ir_teacher.pth`, đỉnh eval `ir_teacher_mAP@0.5 = 0.7176` tại step `7.500`):**
  - **`ir_teacher`:** **`AP = 39.17% | AP50 = 73.71% | AP75 = 35.73%`** — **KỶ LỤC CAO NHẤT HIỆN TẠI!**
  - Toàn bộ chỉ số trọng yếu đều thiết lập đỉnh mới: `AP/car = 53.71%` (`AP50 = 85.55%`, `AP75 = 57.31%`), `AP/person = 38.75%` (`AP75 = 35.69%`), `AP50/bicycle = 60.79%`, `AP_small = 25.77%`, `AP_medium = 45.96%`, `AR100 = 54.38%`.
- **Điểm tồn đọng quan sát được ở bản 11k:**
  1. Ở Stage 5 (`9.000 → 11.000`, khi `ir_real` tăng lên 40% batch), `ir_teacher_mAP@0.5` trôi nhẹ từ đỉnh `0.7176` (step 7.500) xuống `0.7091` (step 9.000) và `0.6931` (step 11.000).
  2. Tại checkpoint tốt nhất của teacher, khoảng cách giữa `student` (`38.36% AP / 71.78% AP50`) và `ir_teacher` (`39.17% AP / 73.71% AP50`) rộng hơn so với bản 10k (chủ yếu do `AP/person` và `AP_large` của student bị nhiễu bởi LR cuối còn cao `min_lr_ratio = 0.25` + thiếu ràng buộc đặc trưng trực tiếp trên `ir_real`).
  3. Điểm nghẽn cứng còn lại của toàn hệ thống: **`AP75/bicycle = 14.19%`** (dù `AP50/bicycle` đã đạt `60.79%`, tức nhận diện có xe đạp tốt nhưng khung hộp chưa khít ở ngưỡng IoU 0.75).

---

## 3. Bảng tổng hợp kết quả thực nghiệm (Master Results)

### 3.1. Bảng so sánh toàn bộ các phiên bản đã huấn luyện (FLIR-Aligned IR Val — COCO Metrics)

> *Ghi chú: Tất cả giá trị đều được trích xuất chính xác từ các lần đánh giá `coco_ir_*.json` và tài liệu thực nghiệm đã xác nhận; các mốc chưa có breakdown JSON đầy đủ được đánh dấu rõ ràng.*

| # | Phiên bản / Nhánh | Commit | Iters | Model đánh giá | **AP** | **AP50** | **AP75** | AP/car | AP/per | AP/bic | AP50/bic | AP75/bic | AP_s | AP_m | AP_l | AR100 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **D3T (CVPR 2024 — Tham chiếu)** | — | — | FCOS | — | `69.30` | — | — | — | — | — | — | — | — | — | — |
| 1 | `gan-bridge-feature-consistency-ver2` | `48441b6` | 10k | `rgb_teacher` | `35.19` | `69.97` | — | — | — | — | `~56.6` | `~11.4` | `~21.7` | — | — | — |
| 2 | `gan-bridge-full-upgrades` | `2f73242` | 10k | `best` | `38.32` | `72.63` | `34.53` | `52.09` | `38.53` | `24.33` | `58.90` | `14.55` | `25.34` | `45.17` | `52.65` | `53.69` |
| 3 | `feat/privileged-rgb-kd` (10k) | `97dcefa` | 10k | `ir_teacher` | `38.90` | `73.54` | `35.16` | `53.05` | `38.15` | **`25.51`** | `60.54` | **`15.32`** | `25.46` | `45.58` | **`58.54`** | `54.23` |
| 4 | **`priv_rgb_11k_pure` ★ BEST** | `97dcefa` | **11k** | **`ir_teacher`** | **`39.17`** | **`73.71`** | **`35.73`** | **`53.71`** | **`38.75`** | `25.06` | **`60.79`** | `14.19` | **`25.77`** | **`45.96`** | `58.20` | **`54.38`** |
| 5 | `feat/uhl-class-fc-ir-real-fc` | `9f7dc48` | 10k | `ir_teacher` | *(thấp hơn nhẹ so với #3, không khác biệt đáng kể)* | — | — | — | — | — | — | — | — | — | — | — |
| 6 | `feat/domain-se-neck-v2-priv-rgb` | `4e91378` | 10k | `ir_teacher` | *(giảm so với #3)* | — | — | — | — | — | — | — | — | — | — | — |
| 7 | `feat/domain-se-neck-v2-uhl-ir-fc` | `cc41e23` | 10k | `ir_teacher` | *(giảm so với #3)* | — | — | — | — | — | — | — | — | — | — | — |
| 8 | `feat/bg-neg-mining-14k` | `12774d6` | 14k | `ir_teacher` | `38.42` | `72.91` | `34.54` | `52.97` | `37.80` | `24.51` | `59.01` | `13.63` | `25.16` | `44.99` | `54.41` | `53.79` |
| 9 | `feat/dual-teacher-consensus-14k` | `9b7c549` | 14k | `ir_teacher` | *(giảm so với #3)* | — | — | — | — | — | — | — | — | — | — | — |
| 10 | `feat/priv-rgb-11k-tight-p4` | `672a762` | 11k | `ir_teacher` | *(giảm do siết `min_hm`, nhưng xác nhận lịch 11k tốt)* | — | — | — | — | — | — | — | — | — | — | — |
| 11 | `feat/consensus-filter-bg-neg-11k` | `95db1ef` | 11k | `ir_teacher` | `38.63` | `73.09` | `34.73` | `53.46` | `38.48` | `23.96` | `58.77` | `12.93` | `25.62` | `45.42` | `53.46` | `54.33` |
| 12 | `feat/consensus-v2-11k` | `d2747a0` | 11k | eval log | *(đỉnh `ir_teacher=0.7160` @8k, tụt mạnh cuối Stage 5 xuống `0.6759`)* | — | — | — | — | — | — | — | — | — | — | — |
| 13 | **`feat/mfr-ir-11k` (MỚI)** | `4a8321c` | **11k** | *Chờ chạy* | *Pending* | *Pending* | *Pending* | — | — | — | — | — | — | — | — | — |

### 3.2. So sánh chi tiết 3 trọng số (`ir_teacher` vs `rgb_teacher` vs `student`) tại `best_ir_teacher.pth`

| Thí nghiệm | Đầu ra | AP | AP50 | AP75 | AP50/car | AP50/per | AP50/bic | AP_small | AP_medium | AP_large |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`priv_rgb_11k_pure` (11k ★)** | **`ir_teacher`** | **`39.17`** | **`73.71`** | **`35.73`** | **`85.55`** | `74.79` | **`60.79`** | **`25.77`** | `45.96` | `58.20` |
| | `rgb_teacher` | `39.02` | `73.20` | `35.53` | `85.11` | `74.18` | `60.31` | `25.28` | **`46.04`** | `58.44` |
| | `student` | `38.36` | `71.78` | `34.55` | `84.54` | `71.03` | `59.77` | `25.36` | `45.72` | `52.50` |
| **`feat/privileged-rgb-kd` (10k)** | **`ir_teacher`** | `38.90` | `73.54` | `35.16` | `85.19` | `74.89` | `60.54` | `25.46` | `45.58` | **`58.54`** |
| | `rgb_teacher` | `38.79` | `73.25` | `34.80` | `85.08` | `74.57` | `60.09` | `24.85` | `45.72` | `58.25` |
| | `student` | `38.49` | `72.76` | `34.80` | `83.70` | `74.55` | `60.03` | `25.12` | `45.10` | `57.97` |
| **`feat/consensus-filter-bg-neg-11k`** | `ir_teacher` | `38.63` | `73.09` | `34.73` | `85.45` | `75.04` | `58.77` | `25.62` | `45.42` | `53.46` |
| | `rgb_teacher` | `38.70` | `73.11` | `34.71` | `85.44` | `74.88` | `59.01` | `25.47` | `45.47` | `54.64` |
| | `student` | `38.00` | `72.31` | `34.09` | `84.04` | `75.10` | `57.77` | `25.35` | `44.68` | `50.90` |
| **`feat/bg-neg-mining-14k`** | `ir_teacher` | `38.42` | `72.91` | `34.54` | `85.27` | `74.47` | `59.01` | `25.16` | `44.99` | `54.41` |
| | `rgb_teacher` | `38.33` | `72.90` | `33.90` | `85.57` | `74.66` | `58.45` | `24.87` | `44.93` | `55.64` |
| | `student` | `38.19` | `72.82` | `33.52` | `85.16` | `75.10` | `58.21` | `25.07` | `44.39` | `56.85` |

### 3.3. So sánh động lực học quá trình huấn luyện (Training-Loop Eval `mAP@0.5`)

| Thí nghiệm | Đỉnh `ir_teacher` (Step) | Đỉnh `student` (Step) | Mốc vào Stage 5 | Mốc cuối train | Độ trôi `ir_teacher` (Đỉnh → Cuối) |
|---|---:|---:|---:|---:|---:|
| **`priv_rgb_11k_pure` (11k)** | **`0.7176`** (@7.500) | **`0.7094`** (@6.500) | `0.7091` (@9.000) | `0.6931` (@11.000) | `-2.45%` |
| `feat/consensus-v2-11k` (11k) | `0.7160` (@8.000) | `0.7020` (@7.000) | `0.7014` (@9.000) | `0.6759` (@11.000) | **`-4.01%`** (sụt nặng) |
| `feat/bg-neg-mining-14k` (14k) | `0.7135` (@9.500) | `0.7102` (@11.000) | `0.7097` (@11.000) | `0.7039` (@14.000) | `-0.96%` (nhưng đỉnh thấp) |

---

## 4. Các giả thuyết đã thử nhưng không vượt kỷ lục & Chẩn đoán nguyên nhân

Mỗi thí nghiệm không vượt kỷ lục đều để lại bằng chứng rất giá trị giúp thu hẹp không gian thiết kế và tránh lặp lại ngõ cụt:

### 4.1. `feat/uhl-class-fc-ir-real-fc` (`9f7dc48`, 10k)
- **Đã làm:** Uncertainty-aware Hard-label Learning (UHL) theo lớp + Feature Consistency có trọng số theo lớp + **ROI Feature Consistency trên pseudo-box của `ir_real` bị MIC che**.
- **Kết quả:** Gần tương đương / nhỉnh kém một chút so với `feat/privileged-rgb-kd` (`38.90 AP`).
- **Nguyên nhân:** Khác với `MID`/`GAN-IR` có ground-truth bounding box tuyệt đối chuẩn, trên `ir_real` ta chỉ có **pseudo-box**; khi pseudo-box bị lệch vị trí/kích thước hoặc nhận nhầm nền, ROIAlign trích đặc trưng sai vị trí sẽ kéo đặc trưng Student đi lệch. *(Bài học này trực tiếp dẫn tới thiết kế **MFR dense trên vùng bị MIC che không cần pseudo-box** ở `feat/mfr-ir-11k`!)*

### 4.2. `feat/domain-se-neck-v2-priv-rgb` (`4e91378`) & `feat/domain-se-neck-v2-uhl-ir-fc` (`cc41e23`)
- **Đã làm:** Thêm nhánh cổ chai thích nghi theo miền (*Identity-Skip Domain SE Residual Neck v2*) tách riêng 2 nhánh RGB và IR đặt sau FPN (5 khối SE riêng cho P3–P7).
- **Kết quả:** **Cả 2 nhánh đều giảm điểm** so với bản gốc tương ứng.
- **Chẩn đoán 3 "bẫy kiến trúc" cần tuyệt đối tránh:**
  1. **Overfitting đường tắt (Shortcut Overfitting):** Trên 4 giai đoạn đầu, khoảng 75% dữ liệu qua nhánh "IR" là ảnh tổng hợp (`MID` + `GAN-IR`), nên nhánh IR học thuộc đặc trưng giả của GAN thay vì đặc trưng tổng quát của IR thật.
  2. **Xung đột giữa Global Average Pooling (SE) và Small-Patch MIC:** Student nhìn ảnh bị che 35% patch (tô trung bình kênh), làm méo thống kê toàn cục của `SEBlock` so với Teacher nhìn ảnh sạch → phá vỡ sự đồng bộ đặc trưng Teacher–Student.
  3. **Phá vỡ không gian dùng chung của FCOS Head:** FCOS dùng **chung 1 đầu dự đoán** trên tất cả 5 tầng P3–P7; gắn 5 khối SE độc lập với trọng số khác nhau ở từng tầng làm lệch phân bố thang đo giữa các tầng FPN.

### 4.3. `feat/bg-neg-mining-14k` (`12774d6`, 14k) & `feat/dual-teacher-consensus-14k` (`9b7c549`, 14k)
- **Đã làm:** Kéo dài lịch train lên `14.000` iter (`2k / 3.5k / 5.5k / 3k`) kết hợp: (a) *Confident-BG Negative Mining* mạnh từ 1 teacher (`w=0.5`, `t_th=0.05`, `s_th=0.10`); (b) *Dual-Teacher Consensus* trộn cả bounding box trên `ir_real`.
- **Kết quả:** `bg-neg-mining-14k` chỉ đạt **`38.42% AP / 72.91% AP50`** (`AP_large` tụt mạnh `-4.13%` còn `54.41%`, `AP50/bicycle` tụt còn `59.01%`); `dual-teacher-consensus-14k` cũng giảm điểm.
- **Nguyên nhân:**
  1. **14k iterations quá dài** với tập FLIR ~2.065 ảnh: Phase 2 bị bão hòa sớm sau 4k bước (`0.6826`), đỉnh trễ nhưng thấp (`0.7135` @9.5k), Phase 4 trôi đều xuống `0.7034`.
  2. **Negative mining 1 thầy quá gắt (`w=0.5`):** Ở vật thể lớn (`AP_large`) hoặc lớp hiếm (`bicycle`), nếu 1 trong 2 thầy bỏ sót, lệnh phạt nền sẽ đè bẹp xác suất của Student trên chính đối tượng thật.
  3. **Trộn trung bình bounding box giữa 2 teacher:** Làm mờ/lệch cạnh hộp chính xác khi 1 teacher định vị tốt hơn teacher kia.

### 4.4. `feat/priv-rgb-11k-tight-p4` (`672a762`, 11k)
- **Đã làm:** Chuyển lịch xuống `11.000` iter (`1.5k / 2k / 2.5k / 3k / 2k`) đồng thời siết ngưỡng lọc `ir_teacher.phase4` từ `(0.030, 0.25)` thành `(0.020, 0.30)`.
- **Kết quả:** Điểm chung bị giảm do ngưỡng `0.30` cắt cụt toàn bộ các phát hiện IR thật hợp lệ nằm trong dải `[0.25, 0.30]` (đặc biệt là `person` nhỏ và `bicycle`).
- **Giá trị thu được:** Tách riêng yếu tố lịch `11k` khỏi việc siết ngưỡng đã trực tiếp tạo ra bản vô địch **`priv_rgb_11k_pure` (`39.17% AP / 73.71% AP50`)**!

### 4.5. `feat/consensus-filter-bg-neg-11k` (`95db1ef`, 11k)
- **Đã làm:** Giữ lịch 11k và ngưỡng gốc `(0.030, 0.25)`, áp dụng **Consensus v1** (tạo thầy ảo trộn HM để lọc, chỉ giữ `box_ir`, lọc luôn cả `bicycle`) + **Gentle Dual-Teacher BG Neg Mining** (`w=0.15`, `t_th=0.03`, `s_th=0.20`).
- **Kết quả:** **`38.63% AP / 73.09% AP50 / 34.73% AP75`** (`car = 53.46%` và `person = 38.48%` giữ khá tốt, nhưng **`AP/bicycle` tụt xuống `23.96%`** và **`AP_large` tụt xuống `53.46%`**).
- **Nguyên nhân:** Trộn trung bình HM làm các trường hợp `bicycle` chỉ 1 thầy thấy bị rớt ngưỡng; bỏ `box_rgb` làm mất lợi thế hộp rất chuẩn của `rgb_teacher` cho vật thể lớn (`AP_large`).

### 4.6. `feat/consensus-v2-11k` (`d2747a0`, 11k)
- **Đã làm:** Sửa 3 điểm yếu của v1 ngay trên nền `feat/privileged-rgb-kd` + 11k: chỉ lọc đồng thuận cho `person`/`car`, **bảo vệ `bicycle`** (không ép đồng thuận 2 thầy), **giữ cả 2 hộp `box_ir` và `box_rgb`**, và **tắt hẳn `bg_neg_mining`**.
- **Kết quả:** Đỉnh `ir_teacher_mAP@0.5` ở Phase 3 đạt rất sát kỷ lục (**`0.7160`** @8.000 vs `0.7176`), nhưng khi bước sang Stage 5 (`9.000 → 11.000`), **`ir_teacher` tụt mạnh `-4.01%`** (`0.7160 → 0.6759`) và `student` tụt sâu còn `0.6725` (có lúc chạm `0.6638`).
- **Chẩn đoán sâu:** Trong `detection_criterion.py`, mẫu số chuẩn hóa mất mát KD là `denominator = selected_hm.sum()`. Khi Consensus v2 lọc bớt các anchor chỉ 1 thầy tin tưởng mà **không có tín hiệu ràng buộc nền hay ràng buộc đặc trưng trên `ir_real`**, mẫu số bị thu nhỏ lại khiến trọng số hiệu dụng trên các anchor dương còn sót lại tăng vọt — khuếch đại lỗi dương tính giả (*confirmation bias*) đúng lúc tỷ lệ `ir_real` nhảy từ 20% lên 40% ở Stage 5!

### 4.7. Tổng kết 6 quy tắc vàng ("Do & Don't") rút ra từ thực nghiệm
1. **KHÔNG** thêm nhánh kiến trúc tách miền có tham số lớn sau FPN (tránh *synthetic shortcut overfitting* và phá vỡ không gian dùng chung của FCOS Head).
2. **KHÔNG** dùng toán tử Global Pooling (`SEBlock` / GAP) nhạy cảm với tỷ lệ che 35% của Small-Patch MIC.
3. **KHÔNG** kéo lịch train lên 14k hoặc siết `min_hm` Stage 5 vượt `0.25` trên FLIR 2k ảnh — lịch **`11k` (`1.5k / 2k / 2.5k / 3k / 2k`)** với ngưỡng gốc `(0.030, 0.25)` là vùng cân bằng tốt nhất hiện tại.
4. **KHÔNG** ép lớp hiếm `bicycle` qua lọc đồng thuận gắt hoặc negative mining 1 thầy — luôn bảo vệ recall cho `bicycle` và `AP_large`.
5. **KHÔNG** chạy ROI Feature Consistency trực tiếp trên pseudo-box nhiễu của `ir_real`.
6. **LUÔN** ưu tiên các cơ chế **training-only** (0 chi phí inference), **zero-init residual**, tận dụng **0 thêm forward pass**, và cung cấp ràng buộc **đặc trưng dày đặc (dense feature regularization)** trực tiếp trên `ir_real` để chống trôi Stage 5.

---

## 5. Hướng mới nhất vừa hoàn thiện code: `feat/mfr-ir-11k`

Dựa trực tiếp trên 6 bài học trên, ta vừa thiết kế, cài đặt và kiểm thử hoàn chỉnh nhánh **`feat/mfr-ir-11k`** (checkout sạch từ `feat/privileged-rgb-kd` `97dcefa`, gồm 2 commit `dd33ee1` và `4a8321c`, đã đẩy lên `origin/feat/mfr-ir-11k`).

### 5.1. Ý tưởng & Cơ chế kỹ thuật — Asymmetric Training-Only Masked IR Feature Reconstruction (`MFR`) Head
- **Vấn đề giải quyết:** Trước đây, Small-Patch MIC trên `ir_real` chỉ là phép tăng cường đầu vào; Student chưa hề có **ràng buộc đặc trưng trực tiếp trên miền đích IR thật** (Feature Consistency chỉ chạy trên `MID` và `GAN-IR`), đồng thời `ir_real` không có GT box nên ROI FC bị nhiễu.
- **Giải pháp:**
  1. Gắn một đầu dự đoán phụ trợ cực nhẹ **`MFRHead`** (`models/mfr_head.py`, ~0.66M tham số: `Conv 3×3 (256→256) + GroupNorm(32) + ReLU + Conv 1×1 (256→256)`, **khởi tạo 0** ở lớp cuối để không gây sốc gradient ban đầu), **dùng chung trọng số trên cả 3 tầng P3, P4, P5**.
  2. Trên nhánh `ir_real` (Stages 3–5), Student xử lý ảnh IR bị che bởi **Small-Patch MIC (`32×32`, `35%`)**, tạo ra đặc trưng FPN bị khuyết $F_S$. `MFRHead` thực hiện phần dư cục bộ $F_{\text{rec}} = F_S + \Delta(F_S)$ để **tái tạo lại đặc trưng FPN sạch tại đúng các ô lưới bị MIC che** (loại trừ hoàn toàn vùng padding từ `GeneralizedRCNNTransform`).
  3. **Mục tiêu tái tạo không tốn thêm forward pass (`mfr_target`):**
     - Mặc định **`"dual"`**: kết hợp lồi FPN của chính `ir_teacher` và `rgb_teacher` (vốn đã chạy xong trên ảnh IR sạch trong bước Dual-Teacher KD) theo đúng lịch trọng số `w_rgb = 0.5 / 0.4 / 0.3` ở Giai đoạn 3–5:
       $$F_T^{\text{dual}} = (1 - w_{\text{rgb}})\,\text{sg}(F_{T_{\text{ir}}}) + w_{\text{rgb}}\,\text{sg}(F_{T_{\text{rgb}}})$$
     - Tùy chọn ablation **`"ir"`**: chỉ dùng `ir_teacher` ($F_{T_{\text{ir}}}$).
  4. **Hàm mất mát:** Khoảng cách Cosine `1 - cos(F_rec, F_T)` chỉ tính trên các ô bị che (`mask_ratio >= 0.5`), trọng số mặc định **`mfr_weight = 0.2`**.
  5. **Bất đối xứng hoàn toàn (0 chi phí khi suy luận):** `MFRHead` **không tham gia nhánh phát hiện (FCOS Head)** và bị **loại bỏ hoàn toàn lúc inference/test** → giữ nguyên 100% số tham số, FPS và cấu trúc mạng suy luận gốc.

### 5.2. Trạng thái kiểm thử & file đã đồng bộ
- **Code lõi:** `models/mfr_head.py`, `models/fcos_adapter.py`, `configs/loss.py`, `configs/gan_bridge.py`, `loss/detection_criterion.py`, `training/trainer.py`, `training/lifecycle.py`, `example_flir.py`, `notebook_support.py`, `tools/build_kaggle_notebook.py`.
- **Notebook Kaggle:** Đã build lại đồng bộ hoàn toàn (`notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb`, 55 cells, 46 modules).
- **Kiểm tra tự động:** `ruff check` **All checks passed**, `pytest tests -q` đạt **`379 passed, 153 subtests passed`**.

### 5.3. Lệnh chạy thực nghiệm trên GPU (Ưu tiên chạy ngay)

**1. Chạy chính (`MFR dual-target`, `w=0.2`, lịch 11k mặc định của nhánh):**
```bash
nohup python -u example_flir.py \
  --workflow gan_bridge \
  --data_root "$DATA" \
  --gan-weights "$GAN" \
  --output_dir "$OUT_MFR_DUAL_11K" \
  --batch_size 4 \
  --workers 4 \
  > "$OUT_MFR_DUAL_11K/nohup.log" 2>&1 &
```

**2. Ablation đối chứng 1 (`MFR ir-only target` — chứng minh vai trò của Dual-Teacher FPN Target):**
```bash
python -u example_flir.py \
  --workflow gan_bridge \
  --data_root "$DATA" \
  --gan-weights "$GAN" \
  --output_dir "$OUT_MFR_IR_11K" \
  --mfr-target ir \
  --batch_size 4 \
  --workers 4
```

**3. Đánh giá sau huấn luyện bằng `evaluate_coco.py` (`--model-key all` trên `best_ir_teacher.pth`):**
```bash
python -u evaluate_coco.py \
  --checkpoint "$OUT_MFR_DUAL_11K/best_ir_teacher.pth" \
  --data-root "$DATA" \
  --domain ir \
  --model-key all \
  --output "$OUT_MFR_DUAL_11K/coco_ir_best_ir_teacher_all.json"
```

*(Ngoài ra có thể chạy kiểm chứng đường cơ sở 11k tắt MFR trực tiếp trên cùng nhánh bằng `--mfr-weight 0.0`.)*

---

## 6. Lộ trình các hướng sắp làm (Roadmap ưu tiên)

### Ưu tiên 1 — Ngắn hạn (Ngay sau khi có kết quả `feat/mfr-ir-11k`)
1. **Đánh giá & phân tích `feat/mfr-ir-11k`:**
   - So sánh trực tiếp `AP`, `AP50`, `AP75`, `AP_small`, `AP/bicycle`, độ rộng khoảng cách `student ↔ ir_teacher`, và đường cong Stage 5 (`9.000 → 11.000`) với `priv_rgb_11k_pure` (`39.17 / 73.71 / 35.73`).
   - Chạy thêm ablation `--mfr-target ir` (và kiểm tra độ nhạy `mfr_weight ∈ {0.1, 0.2, 0.3}` nếu cần).
2. **Thử nghiệm hạ sàn Learning Rate cuối (`--min-lr-ratio 0.05` hoặc `0.10` thay cho `0.25`):**
   - Hiện tại ở cuối 11k bước, LR vẫn ở mức 25% LR đỉnh (`min_lr_ratio = 0.25`), dễ khiến `student` dao động mạnh và `ir_teacher` bị trôi ở Stage 5 (`0.7176 → 0.6931`).
   - Việc hạ sàn LR giúp kiểm chứng xem có thể khóa chặt đỉnh hiệu năng ở Stage 4–5 và kéo `student` tiệm cận `ir_teacher` hay không (chỉ cần thêm `--min-lr-ratio 0.05` vào `example_flir.py`, cực dễ chạy ablation).

### Ưu tiên 2 — Nâng cấp Phương pháp giàu tính mới cho bài báo (Method-Level Novelty)
Nếu muốn bài báo có câu chuyện lý thuyết thật sắc nét bên cạnh `Privileged Dual-Teacher Bridge + MFR`, có 4 hướng bổ trợ mạnh nhất:

| Thứ tự | Hướng nghiên cứu | Cơ chế cốt lõi | Lợi ích kỳ vọng & Đóng góp học thuật |
|---:|---|---|---|
| **1** | **Dynamic Reliability-Guided Dual-Teacher Distillation** *(tinh thần QualGate ECCV 2026 cho strict UDA)* | Thay lịch trọng số cứng `50% / 40% / 30%` của 2 teacher bằng trọng số động tính tại mỗi anchor/ảnh từ độ bất định (*entropy / margin*) của `rgb_teacher` vs `ir_teacher`, kết hợp đo độ tin cậy ảnh dịch `GAN-IR` (*artifact-aware weighting*). | Tự động tin `ir_teacher` trong cảnh đêm/chói và tin `rgb_teacher` trong cảnh ngày/sắc nét; tránh học lỗi hallucination từ F-LSeSim. |
| **2** | **Cross-Modal Class-Prototype Bank & Contrastive Alignment (`RGB ↔ IR thật`)** | Duy trì 3 vector prototype chuẩn hóa (EMA từ đặc trưng `rgb_teacher` trên GT sạch của `person`, `car`, `bicycle`), kéo đặc trưng foreground `ir_real` lại gần prototype đúng lớp và đẩy xa lớp gây nhầm lẫn (`bicycle ↔ person`). | Giải quyết trực diện nhầm lẫn lớp hiếm `bicycle`, không cần pseudo-box sắc nét và vẽ được biểu đồ **t-SNE** căn chỉnh 2 miền cực thuyết phục cho paper. |
| **3** | **Frequency-Decoupled Feature Consistency (FFT Phase / High-Freq)** | Tách thành phần tần số cao / pha (chứa đường biên hình học bất biến theo miền) và biên độ (chứa độ sáng/bức xạ đặc thù miền) trong Feature Consistency giữa `RGB` và `MID`/`GAN-IR`. | Có nền tảng vật lý ảnh nhiệt–RGB rất rõ ràng; tránh ép đặc trưng nhiệt bắt chước màu sắc bề mặt của RGB. |
| **4** | **Geometry-Aware Box KD (`IoU(box_ir, box_rgb)`)** | Trên `ir_real`, chỉ chưng cất nhánh hồi quy hộp (`box_loss`) có trọng số tỷ lệ với mức đồng thuận hình học `IoU(box_ir, box_rgb)` giữa 2 teacher (vẫn bảo vệ `bicycle`). | Đánh thẳng vào điểm nghẽn `AP75` và `AP75/bicycle` mà không làm hỏng recall như Consensus v1. |

### Ưu tiên 3 — Nâng cấp Kiến trúc Model an toàn (Zero-Init, Domain-Shared, thân thiện với MIC)
Chỉ áp dụng các thay đổi tôn trọng nghiêm ngặt 3 nguyên tắc rút ra từ thất bại `domain-se-neck-v2` (không tách nhánh theo miền, không dùng GAP nhạy với MIC, khởi tạo 0 để bảo toàn pretrained COCO):
1. **Task-Aligned & Local-Context FCOS Head:** Bổ sung mô-đun giao tiếp nhẹ giữa nhánh `cls` và nhánh `reg` + cục bộ hóa ngữ cảnh (dilated / deformable conv khởi tạo dư 0) — trực tiếp giải quyết khoảng cách lớn giữa `AP50/bicycle (60.79%)` và `AP75/bicycle (14.19%)`.
2. **Early-Stage Instance-Normalized Structure Adapter (IBN-style Stem):** Đưa chuẩn hóa cục bộ (InstanceNorm/GroupNorm trộn dư nhẹ ở tầng đầu `conv1`/`layer1`) để khử chênh lệch thang xám/nhiệt độ môi trường ngay trước khi đặc trưng đi sâu vào ResNet50.
3. **High-Frequency Residual Bottom-Up FPN (PANet nhẹ):** Thêm đường nối dư từ dưới lên `P3 → P4 → P5` (zero-init) giúp giữ biên mảnh cho vật thể nhỏ (`AP_small`) và xe đạp (`bicycle`).

### Ưu tiên 4 — Checklist hoàn thiện thực nghiệm cho Bài báo / Luận văn
- [ ] **Hoàn thiện bảng Ablation Study chuẩn hóa** (cùng seed, cùng eval `--model-key all`):
  1. `Source-only RGB` (train thuần RGB trên FLIR disjoint, eval IR val).
  2. `RGB + F-LSeSim Supervised Only` (chứng minh dịch ảnh đơn thuần chưa đủ).
  3. `+ 5-Stage Bridge + MID (RandomMono-CLAHE-Bézier) + Small-Patch MIC` (mốc nền `ver2`).
  4. `+ Dual-Teacher IR-Real KD`.
  5. `+ Small-Object / Rare-Class Upgrades (Center Sampling + GIoU + Class-Balanced KD + LVIS RFS)`.
  6. `+ Canonical FPN Spatial Cosine Feature Consistency` (`38.32 AP / 72.63 AP50`).
  7. `+ Privileged Cross-Domain RGB KD` (`38.90 AP / 73.54 AP50` @10k → `39.17 AP / 73.71 AP50` @11k).
  8. `+ Asymmetric Training-Only MFR Head` (`feat/mfr-ir-11k`: so sánh `mfr_target=ir` vs `mfr_target=dual`).
- [ ] **Xác minh tính lặp lại & minh bạch dữ liệu:** Kiểm tra lại chính xác tập train của checkpoint `flsesim_resume_latest.pth` (đảm bảo strict unpaired, không rò rỉ tập val); chạy kiểm chứng ít nhất 2–3 random seeds cho bản chốt cuối cùng.
- [ ] **Mở rộng thuyết phục (nếu nộp hội nghị/tạp chí top):** Thử nghiệm kiểm chứng khả năng tổng quát trên thêm 1 bộ dữ liệu RGB→IR chuẩn khác (ví dụ **KAIST** hoặc **LLVIP**).
- [ ] **Cập nhật tài liệu:** Sau khi chốt kết quả `feat/mfr-ir-11k`, cập nhật đồng bộ sang `Current Method.docx` (bổ sung mục MFR Head + bảng kết quả mới nhất) và chuẩn hóa biểu đồ trực quan hóa (đường cong học 5 giai đoạn, ví dụ phát hiện trực quan trên cảnh ngày/đêm/xe đạp, và biểu đồ đặc trưng).
