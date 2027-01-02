# FLIR RGB → IR DAOD: Ablation Study, Benchmarks, Settings & Roadmap

> **Single Source of Truth** cho dự án **FLIR Aligned RGB → IR Unsupervised Domain Adaptive Object Detection** (FCOS + ResNet50-FPN COCO pretrained; nhánh hợp nhất **`feat/unified-srd-clean-rgb-oracle`** tổng hợp toàn bộ tinh hoa từ nhánh nền `feat/privileged-rgb-kd`, nhánh Teacher/FC `feat/clean-rgb-oracle-kd`, và nhánh Miền trung gian phổ `feat/spectral-intermediate-domain`).
> Tổng hợp trọn vẹn không bỏ sót: **(1) Trạng thái chứng minh & TODO**, **(2) Các mốc kỷ lục tốt nhất & full settings**, **(3) Bảng Ablation có kiểm soát (`E0–E2` Teacher/KD/FC, `teacher_rgb_clean`, và `E0–E5_v2` Miền trung gian `RandomMono-SRD`)**, **(4) Toàn bộ lịch sử các phiên bản thử nghiệm khác**, **(5) 7 Quyết định Thiết kế (`D1–D7`)**, và **(6) Cấu hình mặc định & lệnh chạy chuẩn**.

Quy ước đặt tên xuyên suốt:
- **`teacher_ir`**: Fast EMA của `student` (chuyên gia thích nghi miền đích IR).
- **`teacher_slow`**: Slow EMA của `student` (tên cũ trong code/log là `rgb_teacher`; đóng vai trò mỏ neo thời gian chống Confirmation Bias trên `ir_real`).
- **`teacher_rgb_clean`**: **Frozen RGB Oracle** đã pretrain xong đạt đỉnh kỷ lục trên `RGB Val` (`31.73 AP / 66.10 AP50`) và `Zero-Shot IR Val` (`33.92 AP / 66.92 AP50`) tại `step = 3,500` ([`best_rgb_teacher.pth`](https://www.kaggle.com/code/phamduccuong05/flir-pretrain-clean-rgb-teacher-6k), key `"rgb_teacher"`), đóng băng hoàn toàn cho bước tích hợp TODO 2–3.

---

## 1. Trạng thái Chứng minh Các Thành phần & TODO

### 1.1. Bảng tổng hợp trạng thái chứng minh

| Thành phần / Giả thuyết | Trạng thái | Bằng chứng định lượng cốt lõi (COCO IR Val 1,013 ảnh & PL Audit) | Kết luận hành động |
| :--- | :---: | :--- | :--- |
| **1. `teacher_slow` (Slow EMA) chống Confirmation Bias trên `ir_real`** | **ĐÃ CHỨNG MINH XONG** | So **`E0_new` vs `E1` (tắt `teacher_slow` trên `ir_real`)**:<br>• Sập S4→S5 giảm một nửa: **`-4.14%` vs `-8.35%`** (`0.6706` vs `0.6256` @12k; `E1` lao dốc sớm hơn ~1.5k–2k bước).<br>• Full-1013 PL Audit @12k: `GT Coverage` **`88.90%` vs `85.74%` (`+3.16%`)**, `bgFP` `86.74%` vs `87.53%`, `valid` `12.51%` vs `11.86%`.<br>• Matched-threshold 256 ảnh @12k: **`99.92–99.95%`** anchor `ir_only` là rác nền (`valid = 0.03–0.06%`); `teacher_slow` cứu ròng **`+52 → +69 GT`** (KD) / **`+58 → +73 GT`** (NMS), giữ COCO `final` cao hơn `teacher_ir` **`+2.02% → +4.08% AP50`** (riêng `bicycle` **`+9.51%`** ở `E0_v1`). | **GIỮ BẮT BUỘC** `teacher_slow` trên `ir_real` (`0, 0, 0.5, 0.4, 0.3`). Không thay bằng teacher thuần nguồn/GAN. |
| **2. `Privileged RGB KD` trên `saga` & `ir_gan`** | **ĐÃ CHỨNG MINH XONG** | So **`E0_new` vs `E0_no_priv` (tắt Privileged KD `0/0`)**:<br>• `ir_teacher`: **`38.74 / 73.09 / 35.77`** vs **`38.39 / 72.23 / 34.96`** → tụt **`-0.35 AP / -0.86 AP50 / -0.81 AP75`**.<br>• `student`: **`38.31 / 72.20 / 35.45`** vs **`37.23 / 70.05 / 34.51`** → tụt **`-1.08 AP / -2.15 AP50 / -0.94 AP75`**.<br>• `AP_small`: **`25.63 → 25.01` (`-0.62`)**; `car AP50`: `85.1 → 83.7`; `bicycle AP50`: `61.1 → 58.3`; đỉnh online thấp nhất bảng (`0.7052`), sập S5 nặng (`-7.01%`). | **GIỮ & NÂNG CẤP**: thay `teacher_slow` (`63.5–64.2%` RGB Val) bằng Frozen **`teacher_rgb_clean`** (`66–68%+` RGB Val). |
| **3. `Feature Consistency` (Consistency Loss)** | **ĐÃ CHỐT BỎ** *(2 vòng kiểm chứng độc lập đều giảm điểm)* | • Vòng 1 (`teacher_slow`): `E2` (`FC=0`) thắng `E0_new` (`FC=0.5/0.25`) trên hầu hết chỉ số (`38.96` vs `38.74`, `student 38.42 / 72.75`, `AP_S 25.94`).<br>• Vòng 2 (**Frozen `teacher_rgb_clean` `66.10% RGB / 66.92% IR 0-shot`**): giảm đơn điệu **`R1` (`FC=0`, `39.22 / 74.24`) > `R2` (`CleanFC-NoProj`, `39.09 / 73.71`) > `R3` (`CleanFC-Proj`, `38.68 / 73.48`)** (`ir_t`: `39.16 → 38.63 → 38.26`, `AP75`: `35.32 → 34.00 → 33.57`). | **CHỐT BỎ HẲN FC & Projector:** chỉ giữ **Output-level Privileged RGB KD** từ Frozen `teacher_rgb_clean`. |
| **4. Nguyên nhân sập Stage 5 (`-4% → -8.35%`)** | **ĐÃ CHỨNG MINH XONG** | Tại `step=10,000`, `ir_teacher.phase4` mở ngưỡng `(0.015, 0.35) → (0.030, 0.25)` + `class_balance_min_share=0.15` + `bicycle scale=0.75` (`0.1875`) ép ~256 anchor/batch ảo giác `bicycle` (`HM=0.51–0.56`) trên nền đường trống (`FLIR_10007`, `FLIR_09976`, `FLIR_09931`), đẩy `bgFP` từ `74% → 87%`. | **CHỐT D1**: khóa chặt `ir_teacher.phase4 = (0.015, 0.35)` bằng đúng `phase3`. |
| **5. `teacher_rgb_clean` (Frozen RGB Oracle học hình dáng)** | **ĐÃ TRAIN XONG** *(TODO 1 hoàn tất)* | Run [Kaggle `flir-pretrain-clean-rgb-teacher-6k`](https://www.kaggle.com/code/phamduccuong05/flir-pretrain-clean-rgb-teacher-6k) (`best_rgb_teacher.pth`, `step=3500`, Self-EMA `key="rgb_teacher"`):<br>• **Kỷ lục `RGB Val`:** **`31.73 AP / 66.10 AP50 / 26.38 AP75`** (`P=66.53 / C=80.73 / B=51.04`, hơn `teacher_slow` `+2.69% AP50` và `+7.10% bicycle`).<br>• **Kỷ lục Zero-Shot `IR Val` (chưa từng thấy IR/GAN):** **`33.92 AP / 66.92 AP50 / 28.93 AP75`** (`AP_S=19.51, B=54.94%`, vượt `Decoupled Pure-RGB` cũ `+4.5→+6.7 AP` / `+7.7→+10.6% AP50`).<br>• Self-EMA thắng `student` thuần **`+0.91 AP` (RGB)** & **`+2.75 AP / +5.17% AP50` (IR 0-shot)**. | **CHỐT DÙNG** `best_rgb_teacher.pth` (`key="rgb_teacher"`) làm Frozen RGB Oracle cho TODO 2–3. |
| **6. Miền trung gian phổ `RandomMono-SRD` (`feat/spectral-intermediate-domain`, `04f759a`)** | **ĐÃ CHỨNG MINH XONG** | • Chặn cú sốc nhảy thẳng `E1` (`59.00 AP50`, sập `-12.07%` @2k, `cos grad +0.069`, `23.3%` Head ngược chiều): `E2` (`SRD Only`, 0 GAN) đạt **`37.43 / 71.44`** (**`+12.44 AP50`** trên `E1`), `cos grad = +0.450` (`0%` xung đột).<br>• Vượt `CLAHE+Bézier` trên cùng nền 12k: `E5` (`38.92 / 73.20`, `stu 38.53 / 72.66`) > `E0_new` (`38.74 / 73.09`, `stu 38.31 / 72.20`).<br>• Phổ & hình học vượt trội GAN: `1D PSD L1 = 0.093` (vs GAN `0.230`), `Fourier Phase = 0.95` (vs `0.47`), `Small Edge IoU = 0.82` (vs `0.60`), `Small SSIM = 0.96` (vs `0.81`). Fix viền đen warp `04f759a` giảm `-30.2%` nhiễu nền trời đêm. | **CHỐT D7:** thay `CLAHE+Bézier` bằng **`RandomMono-SRD` (`04f759a`)** làm miền trung gian phổ. |
| **7. Tỷ lệ cầu 2 nhịp — `Stage-2-Only SRD` (`E5_v2`, `84f5b78`)** | **ĐÃ KIỂM CHỨNG — KÉM HƠN `E3` & `R1`** | • Cả **3/3 run độc lập** dùng `E5_v2` (`5:3:2:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4`) đều kẹt ở `38.57–38.89 AP / 73.31–73.40 AP50`: **`E5_v2`** (`38.57 / 73.31 / 33.91`, thua `E3` `-0.86 AP / -2.13 AP75`), **`U1_Proj`** (`38.89 / 73.40`, riêng `student 39.03 / 73.78`), **`U1_NoFC`** (`38.84 / 73.33`).<br>• Nguyên nhân: S2 chỉ luyện `400` bước `IR_GAN` cho `teacher_ir` (so với `1,000` ở `E3`), rồi cắt `SRD → 0%` đột ngột ở S3–S5 nên mất cả 2 lợi thế. | **ĐỐI CHỨNG ĐỒNG SEED (`seed=42`):** so **`U2` (`SRD-Full` 5-stage + `R1`)** vs **`U3` (`E3` + `R1`)** vs **`U1_NoFC` (`E5_v2` + `R1`, `seed=42`)**. |

### 1.2. TODO — Việc còn lại cần làm để chứng minh Consistency Loss & hoàn thiện workflow tốt nhất

> Hai trụ cột **`teacher_slow`** và **`Privileged RGB KD`** đã chứng minh xong, và **TODO 1 (`teacher_rgb_clean`) đã hoàn thành với kỷ lục `RGB 66.10% / Zero-Shot IR 66.92%`**. Việc còn lại duy nhất để chứng minh **`Feature Consistency` (Consistency Loss)** và tạo workflow tốt nhất là tích hợp `teacher_rgb_clean` vào `gan_bridge` và chạy cặp đối chứng:

- [x] **TODO 1 — Pretrain `teacher_rgb_clean` sạch (`HOÀN TẤT` — 2026-12-28):**
  - Đã tạo notebook độc lập [notebooks/pretrain_clean_rgb_teacher_flir.ipynb](../notebooks/pretrain_clean_rgb_teacher_flir.ipynb) (không sửa `.py` nền), chạy 6k iters trên đúng `2,064` ảnh RGB disjoint (`ColorJitter + RandomGrayscale + Blur`, tắt `RandomErasing`, `Self-EMA α=0.998`, cosine decay về `0.0002`).
  - Chọn được weight chiến thắng: **`best_rgb_teacher.pth` (`step = 3,500`, key `"rgb_teacher"`)** — xem chi tiết đầy đủ ở **Mục 3.2**.
- [x] **TODO 2 — Cài đặt Workflow mới (`D1` + `min_lr_ratio=0.25` + `erasing=False` + Frozen `teacher_rgb_clean` + Projector FC) (`HOÀN TẤT` — nhánh `feat/clean-rgb-oracle-kd`, commit `626d532`):**
  - **3 nâng cấp mặc định trên nhánh:** khóa ngưỡng Stage 5 `ir_teacher.phase4 = (0.015, 0.35)` (D1, có cờ `--ir-phase4-top-ratio` / `--ir-phase4-min-hm`), `min_lr_ratio = 0.25` (sàn `0.001`), và `strong_aug = True, strong_aug_erasing = False, strong_aug_stage1_only = True`.
  - **Frozen `teacher_rgb_clean` (`--pretrained-rgb-teacher <ckpt>`, `--pretrained-rgb-teacher-key rgb_teacher`):** nạp strict & kiểm tra metadata kiến trúc, khóa cứng `eval() + requires_grad=False`, **chỉ** thay `teacher_slow` trên `saga` (S2–S5) & `ir_gan` (S2–S5) cho cả **Privileged RGB KD** và **Feature Consistency** (**0 thêm lượt forward teacher/step**, tối đa 2 KD loss/step); `teacher_slow` giữ nguyên trên `ir_real` & `rgb` và không bao giờ chạy `teacher_rgb_clean` trên `ir_real` hay EMA nó.
  - **`1×1 Conv Projector` (`--fc-use-projector` / `--no-fc-use-projector`):** khởi tạo đơn vị `nn.init.dirac_` cho từng tầng `P3–P5` (`bias=False`) áp trên `student_rois` trong `color_consistency`, học cùng `base_lr`, lưu/khôi phục strict trong checkpoint khi resume và tự bỏ khi inference (`student.state_dict()` sạch 100%).
  - Đã đồng bộ hoàn toàn sang [notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb](../notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb) và xác minh bằng **`391 passed, 0 failed`** (`tests/test_clean_rgb_oracle_kd.py` + full test suite).
- [x] **TODO 3 — Chạy 3 bản đối chứng `R1–R3` (`feat/clean-rgb-oracle-kd`, Kaggle T4, `seed=42`) (`HOÀN TẤT` — 2026-12-30):**
  - **`R1` (`NoFC`):** **`39.16 / 73.96 / 35.32`** (`ir_t`), **`39.22 / 74.24 / 35.48`** (`teacher_slow` — **KỶ LỤC `AP50` TOÀN DỰ ÁN**, lần đầu vượt 74%!), `student 38.77 / 73.43`, sập S5 `-2.44%`.
  - **`R2` (`CleanFC-NoProj`):** `38.63 / 73.45 / 34.00` (`best_ir`), `38.81 / 73.20 / 34.92` (`best_m`, `slow 39.09 / 73.71`), sập S5 `-3.67%`.
  - **`R3` (`CleanFC-Proj`, v2):** `38.26 / 73.21 / 33.57` (`best_ir`), `38.63 / 73.11 / 34.71` (`best_m`, `slow 38.68 / 73.48`, `student 37.97 / 73.21`).
  - **Kết luận dứt khoát:** `R1 > R2 > R3` → **bỏ hẳn Feature Consistency & Projector**, giữ Output-level Privileged RGB KD từ Frozen `teacher_rgb_clean` + `D1`.
- [x] **TODO 4a — Hợp nhất mã nguồn 2 nhánh vào `feat/unified-srd-clean-rgb-oracle` & chạy thử `U1_Proj`, `U1_NoFC`, `E5_v2` (`HOÀN TẤT`):**
  - Hợp nhất sạch code (thêm `--seed` vào `example_flir.py` & `notebook_support.py` để đồng bộ server = Kaggle `seed=42`).
  - Kết quả thực nghiệm `E5_v2` (`38.57 / 73.31`), `U1_Proj` (`ir_t 38.89 / 73.40`, **`student 39.03 / 73.78` kỷ lục toàn dự án**, sập S5 **`-1.53%`**), `U1_NoFC` (`38.84 / 73.33`, sập S5 `-1.84%`, server không seed).
- [ ] **TODO 4b — Bộ 3 đối chứng đồng `seed=42` chốt ngôi vương (`D1` + Frozen `teacher_rgb_clean` + `FC=0` + `min_lr=0.25` + `erasing=False`):**
  - **`U2` (`SRD-Full + R1`, Kaggle T4):** giữ `RandomMono-SRD` đủ 5 stage (`5:3:2:0 → 3:3:3:1 → 2:2:4:2 → 2:1:3:4`), so 1-1 với `R1` (`CLAHE+Bézier`).
  - **`U3` (`E3 + R1`, Kaggle T4):** lịch `IR_GAN Only` (`5:0:5:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4`), ghép 2 bản top đầu `E3` (`39.43 AP`) + `R1` (`74.24 AP50`).
  - **`U1_NoFC` (`seed=42`, Server GPU):** chạy lại đúng `E5_v2` với `--seed 42` cố định để chốt so sánh hoàn toàn công bằng.

---

## 2. Các Mốc Kỷ Lục Tốt Nhất Hiện Tại & Settings Chi Tiết

Toàn bộ kết quả đo bằng **COCO chính thức trên FLIR Aligned `ir_val` (1,013 ảnh)**, backbone **FCOS ResNet50-FPN (`weights="DEFAULT"`, `trainable_backbone_layers=3`)**:

| Mốc kỷ lục | Branch / Commit | Checkpoint (`step`) | **`ir_teacher`** (`AP / AP50 / AP75`) | **`teacher_slow`** (`AP / AP50 / AP75`) | **`student`** (`AP / AP50 / AP75`) | `AP_small / AP_large` (`ir_t`) | `P / C / B` (`AP50`) & `RGB Val` | Độ sập S4→S5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Kỷ lục `AP` & `AP75` toàn dự án** *(`E3` `IR_GAN Only`)* | `feat/spectral-intermediate-domain` (`a71c762`, [Kaggle `E3`](https://www.kaggle.com/code/phamduccuong05/flir-ablation-e3-flsesim-ir-gan-only-12k)) | `best_ir` (`8.5k`)<br>`best_model` (`9.0k`) | **`39.43 / 73.79 / 36.04`**<br>`39.42 / 73.52 /` **`36.29`** | `39.30 / 73.68`<br>**`39.46 / 73.80`** | `38.57 / 72.42`<br>`38.72 / 72.77` | `25.79 / 56.53`<br>**`25.97`** `/ 56.33` | `8.5k`: `74.4 / 85.0 / 62.0`<br>`GT_Cov @12k = 91.1%` | `-3.28%` (`0.7192 → 0.6864`) |
| **2. Kỷ lục `AP50` toàn dự án** *(`R1` `Clean-Priv + NoFC`)* | `feat/clean-rgb-oracle-kd` (`7c59297`, [Kaggle `R1`](https://www.kaggle.com/code/phamduccuong05/flir-r1-clean-priv-nofc-12k)) | `best_ir` = `best_model` (`9.0k`) | **`39.16 / 73.96 / 35.32`** | **`39.22 / 74.24 / 35.48`** | `38.77 / 73.43 / 34.95` | `25.67 / 57.69` | `slow`: **`75.5` / `85.7` / `61.5`** (`AP75/B 17.4`) | **`-2.44%`** (`0.7204 → 0.6960`) |
| **3. Kỷ lục `student`, `car` & độ bền S5** *(`U1_Proj` Unified)* | `feat/unified-srd-clean-rgb-oracle` (`c152641`, Server) | `best_ir` (`10k`)<br>`best_model` (`9.0k`) | `38.89 / 73.40 / 35.14`<br>`38.88 / 73.13 / 35.32` | `38.92 / 73.37 / 35.28`<br>(`12k`: `38.71 / 73.47`) | **`39.03 / 73.78 / 34.91`** | `25.56 / 55.28` | `car`: **`86.32%`** (`P 75.2 / B 60.3`)<br>`valid @12k = 24.89%` | **`-1.53%`** (`0.7167 → 0.7014`) |
| **2. Kỷ lục `AP_large`** *(11k All-Time Best cũ)* | `feat/privileged-rgb-kd` (`97dcefa`) | `best_ir` (`7.5k`) | **`39.17 / 73.71 / 35.73`** | ~`38.6 / 73.0 / 35.0` | `— / 71.78 / —` | `25.77` / **`58.20`** | RGB Val ~`63.5` | `-2.45%` (`0.7176 → 0.6931`) |
| **3. Kỷ lục `AP50`** *(12k Server `58fd5fb`)* | `feat/privileged-rgb-kd` (`58fd5fb`) | `best_ir` (`8.0k`)<br>`best_model` (`10.5k`) | `38.70 /` **`73.96`** `/ 34.18`<br>`38.81 / 72.99 / 35.52` | `38.46 / 73.35 / 34.11`<br>**`38.92 / 73.55 / 35.03`** | `37.55 / 71.37 / 32.94`<br>`38.23 / 72.69 / 34.70` | `25.43 / 52.89`<br>`25.60 / 54.21` | `8k ir_t`: `74.3 / 85.0 /` **`62.5`**<br>`10.5k slow`: `75.2 /` **`85.4`** `/ 60.1`<br>RGB Val: `63.41` (8k) / `64.39` (12k) | **`-2.07%`** (`0.7205 → 0.6998`) |
| **4. Kỷ lục `SRD + GAN` cũ** *(`E5` `1c2cee5`, nền `c8ca984`)* | `feat/spectral-intermediate-domain` (`1c2cee5`) | `best_ir` (`8.0k`)<br>`best_model` (`7.5k`) | `38.92 / 73.20 / 35.03`<br>`38.81 / 73.01 / 35.07` | `38.89 / 73.10`<br>`38.75 / 72.73` | `37.81 / 70.88`<br>`38.53 / 72.66` | `25.49 / 57.25`<br>`25.32 / 57.87` | `8k`: `74.4 / 84.8 / 60.3`<br>*(vượt `CLAHE+Bézier` cùng nền)* | `-4.20%` (`0.7143 → 0.6723`) |
| **5. Kỷ lục nền `c8ca984` không FC** *(`E2` No FC)* | `feat/privileged-rgb-kd` (`c8ca984`, `FC=0`) | `best_ir` (`8.5k`) | `38.87 / 72.97 / 35.41` | `38.96 / 72.95 / 35.49` | `38.42 / 72.75 / 35.26` | `25.94 / 57.76` | **`75.3`** `/ 84.4 / 59.2` | `-3.92%` (`0.7131 → 0.6739`) |
| **6. Kỷ lục `RGB Val` & `Zero-Shot IR`** *(Frozen `teacher_rgb_clean`)* | [Notebook `pretrain_clean_rgb_teacher_flir.ipynb`](../notebooks/pretrain_clean_rgb_teacher_flir.ipynb) ([Kaggle](https://www.kaggle.com/code/phamduccuong05/flir-pretrain-clean-rgb-teacher-6k)) | `best_rgb_teacher` (`3.5k`) | *(thuần RGB — chưa thấy IR/GAN)* | **RGB: `31.73 / 66.10 / 26.38`**<br>**IR 0-shot: `33.92 / 66.92 / 28.93`** | RGB: `30.82 / 64.87 / 25.34`<br>IR: `31.17 / 61.75 / 26.83` | RGB: `16.08 / 53.04`<br>IR: `19.51 / 54.43` | RGB: **`66.5 / 80.7 / 51.0`**<br>IR 0-shot: **`67.5 / 78.4 / 54.9`** | *(đỉnh phẳng `3k–4k`, hơi overfit sau `4k`)* |
| **7. `RGB Val` cũ** *(GT-Anchored SGD)* | `feat/gt-anchored-bridge-teacher` (`058fe43`) | `best_ir` (`7.5k`)<br>`best_model` (`10.5k`) | `37.81 / 73.15 / 32.51`<br>`37.72 / 72.70 / 32.56` | IR: `34.68 / 69.52 / 28.67`<br>IR: `33.50 / 68.09 / 27.28` | `—`<br>`37.38 / 72.22 / 32.12` | `24.16 / 56.66`<br>`24.36 / 55.36` | `10.5k ir_t`: `74.5 / 84.7 / 59.0`<br>RGB Val: `31.09 / 65.98` *(bike `51.01`)* | *(T_sup overfit nguồn sau `7.5k`)* |

### Settings chi tiết của 2 mốc kỷ lục đỉnh gốc (`11k All-Time Best` & `58fd5fb 12k`)

- **Thành phần dùng chung ở cả 2 mốc đỉnh:**
  - **Model & Optimizer:** `workflow="gan_bridge"`, `teacher_mode="two_teacher"`, `weights="DEFAULT"`, `trainable_backbone_layers=3`, `batch=4×1`, `base_lr=0.004`, `backbone_lr_mult=1.0`, `warmup_iters=1000`, `cosine_decay_start_fraction=0.6`, **`min_lr_ratio=0.25`** (sàn cuối `0.001`).
  - **Augmentation:** **`strong_aug=False`** (photometric nhẹ `blur=0.25, brightness=0.5, contrast=0.5` + Small-Patch MIC `prob=0.8, patch=32, ratio=0.35`).
  - **Bridge & Intermediate:** F-LSeSim GAN (`latest_net_G_A.pth`), ratios `(10,0,0,0) → (5,3,2,0) → (3,3,3,1) → (2,2,4,2) → (2,1,3,4)`, miền trung gian thuần `RandomMono → CLAHE(clip=2.0, grid=8, strength=0.5) → Bézier(p=0.8, inv=0.0)` (`α=0`).
  - **Dual-Teacher & KD:** Coupled EMA (`alpha=0.9996`), `ir_real_rgb_teacher_weights=(0.0, 0.0, 0.5, 0.4, 0.3)`, `inter_privileged_rgb_weights=(0.0, 0.0, 0.4, 0.3, 0.2)`, `ir_gan_privileged_rgb_weights=(0.0, 0.4, 0.3, 0.2, 0.1)`.
  - **KD Thresholds (chưa áp dụng D1):** `ir_teacher`: `phase2=(0.005, 0.45)`, `phase3=(0.015, 0.35)`, `phase4=(0.030, 0.25)`; `rgb_teacher`: `phase2=(0.020, 0.25)`, `phase3=(0.040, 0.15)`, `phase4=(0.060, 0.10)`.
  - **Small-object / Bicycle & FC:** `center_sampling_radius=1.5`, `sup_box_loss_type="giou"`, `rgb_rfs_threshold=0.25`, `class_balance_min_share=0.15`, `class_min_hm_scales=(0.9, 1.0, 0.75)`, `color_consistency_weight=0.5`, `gan_feature_consistency_weight=0.25`, `stage5_scale=0.5`, `P3–P5` `3×3` ROIAlign cosine (`s0=112`).
- **Điểm khác giữa 2 mốc đỉnh & nền mặc định `c8ca984`:**

| Tham số | `11k All-Time Best` (`97dcefa`) | `58fd5fb 12k` (`73.96 AP50`) | Nền mặc định `c8ca984 / 25c2673` |
| :--- | :---: | :---: | :---: |
| `total_iters` | `11000` | `12000` | `12000` |
| `phase_fractions` (`S1/S2/S3/S4/S5`) | `0.13636, 0.31818, 0.54545, 0.81818, 1.0`<br>(`1.5k / 2.0k / 2.5k / 3.0k / 2.0k`) | `0.16666, 0.33333, 0.625, 0.83333, 1.0`<br>(**`2.0k / 2.0k / 3.5k / 2.5k / 2.0k`**) | `0.125, 0.29166, 0.58333, 0.83333, 1.0`<br>(`1.5k / 2.0k / 3.5k / 3.0k / 2.0k`) |
| `ema.start_steps` | `750` | `1000` | `750` |
| `strong_aug` | `False` | `False` | `True` (`erasing=True, stage1_only=True`) |
| `min_lr_ratio` | **`0.25`** (sàn `0.001`) | **`0.25`** (sàn `0.001`) | `0.10` (sàn `0.0004`) |

---

## 3. Bảng Ablation 5 Bản Đối Chứng Có Kiểm Soát (Nền `c8ca984 / 25c2673` 12k)

Mỗi bản dưới đây chạy trên **cùng 1 nền `c8ca984 / 25c2673`** (`12k`, `StrongAug S1 only`, `min_lr_ratio=0.1`, `1.5k/2k/3.5k/3k/2k`) và chỉ tắt **duy nhất 1 thành phần** so với `E0`:

| Bản chạy & Nguồn / Link | Thành phần bóc tách | Đỉnh online `ir_t` (`step`) | Cuối `12k` *(sập S4→S5)* | COCO `best_ir`: **`ir_teacher`** (`AP / AP50 / AP75`) | `AP_small / med / large` | `P / C / B` (`AP50`) | COCO **`student`** (`AP / AP50 / AP75`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0_v1`** *(Server #1 — local: `D:\Downloads\output test\E0`)* | Đủ cả 3 (`Slow` + `FC` + `Priv`) | `0.7092` (`8.0k`) | `0.6418` (`-6.74%`) | `38.66 / 72.51 / 35.37` | `25.85 / 45.44 / 52.67` | `73.9 / 85.0 / 58.6` | `37.69 / 71.96 / 34.29` |
| **`E0_new`** *(Server #2 — local: `D:\Downloads\output test\E0_new\new`)* | Đủ cả 3 (`Slow` + `FC` + `Priv`) | `0.7120` (`6.0k`) | `0.6706` (`-4.14%`) | `38.74 /` **`73.09 / 35.77`** | `25.63 / 45.23 / 56.20` | `73.1 / 85.1 /` **`61.1`** | `38.31 / 72.20 /` **`35.45`** |
| **`E1`** *([Kaggle: `cngphm281205/e1-slow-teacher`](https://www.kaggle.com/code/cngphm281205/e1-slow-teacher))* | **Tắt `teacher_slow` trên `ir_real`** (`0,0,0,0,0`) | `0.7091` (`7.0k`) | **`0.6256`** (**`-8.35%`**) | `38.81 / 72.57 / 35.82` *(đỉnh sớm 7k)* | `25.38 / 45.59 / 57.72` | `74.0 / 84.4 / 59.4` | `38.18 / 72.08 / 34.76` |
| **`E2`** *([Kaggle: `phmcnghihi/e2-consistency-loss`](https://www.kaggle.com/code/phmcnghihi/e2-consistency-loss))* | **Tắt `Feature Consistency`** (`0 / 0`) | **`0.7131`** (`8.5k`) | **`0.6739`** (**`-3.92%`**) | **`38.87`** `/ 72.97 / 35.41` *(slow: **`38.96`**)* | **`25.94`** `/ 45.06 /` **`57.76`** | **`75.3`** `/ 84.4 / 59.2` | **`38.42 / 72.75`** `/ 35.26` |
| **`E0_no_priv`** *([Kaggle: `phamduccuong05/flir-exp-e0-no-priv-kd-12k`](https://www.kaggle.com/code/phamduccuong05/flir-exp-e0-no-priv-kd-12k))* | **Tắt `Privileged RGB KD`** (`0 / 0`) | **`0.7052`** (`6.5k`) | `0.6351` (`-7.01%`) | **`38.39 / 72.23 / 34.96`** | **`25.01`** `/ 45.09 / 56.33` | `74.6 / 83.7 / 58.3` | **`37.23 / 70.05 / 34.51`** |

### 3.1. Chi tiết bằng chứng định lượng `teacher_slow` chống Confirmation Bias (`tools/diagnose_slow_teacher.py`)

- **Bản chất `teacher_slow`:** Là bản sao EMA trễ nhịp của `student` (`CosineSim = 0.99994–0.99998`, `RelL2 = 0.67%–1.13%`), tại `step 12,000` chậm hơn `teacher_ir` đúng **`2,450` bước EMA** (`4,400` vs `6,850` updates) do không cập nhật trên `ir_real` và `ir_gan`.
- **Full 1,013 ảnh `IR Val` tại `step 12,000` (`teacher_ir`):**
  - `E0_new` (có `teacher_slow`): `valid = 12.51%`, `bgFP = 86.74%`, **`GT Coverage = 88.90%`**, sập S4→S5 **`-4.14%`**.
  - `E1` (tắt `teacher_slow`): `valid = 11.86%`, `bgFP = 87.53%`, **`GT Coverage = 85.74%` (`-3.16%`)**, lao dốc ngay từ Stage 4 (`10k`: `0.6624` vs `0.6965`), sập S4→S5 **`-8.35%`** (gấp đôi `E0_new`).
- **So 1-1 công bằng cùng ngưỡng `ir_real` trên 256 ảnh cố định (`teacher_slow` vs `teacher_ir`):**
  - **Mốc `10k` (`E0_new`, ngưỡng S3–S4 `top 1.5%, hm≥0.35`):** `teacher_slow` đạt `valid = 24.93%` vs `24.49%`, `GT Coverage = 86.46%` vs `85.73%`; trên tập bất đồng sạch gấp **`4.8×`** (`6.02%` vs `1.25%`); cứu ròng **`+16 GT`**.
  - **Mốc `12k` (`E0_v1` & `E0_new`, ngưỡng S5 `top 3.0%, hm≥0.25`):**
    - Nhóm anchor **chỉ `teacher_ir` chọn** có **`99.92%–99.95%` là rác nền** (`valid = 0.03%–0.06%`), chủ yếu ảo giác `bicycle` (`HM=0.51–0.56`) trên đường trống (`FLIR_10007`, `FLIR_09976`, `FLIR_09931`).
    - `teacher_slow` cứu ròng **`+52 → +69 GT`** (KD mask) và **`+58 → +73 GT`** (NMS).
    - Tại checkpoint `final` (`12k`), COCO `teacher_slow` vượt `teacher_ir` **`+2.02% AP50`** ở `E0_new` (`70.55` vs `68.53`) và **`+4.08% AP50`** ở `E0_v1` (`69.81` vs `65.73`, riêng `bicycle` **`52.67` vs `43.16`, `+9.51%`**).
- **Biểu đồ đối chiếu đã lưu ngoài local:** `D:\Downloads\output test\E0_vs_E1_confirmation_bias_curves.png` (`E0_v1` vs `E0_new` vs `E1`).
- **Lưu ý đo lường:** `evaluator.py` (trong `pseudo_label_eval.jsonl`) chấm `teacher_slow` bằng ngưỡng `rgb_teacher` (`top 4–6%`) còn `teacher_ir` bằng ngưỡng `ir_teacher` (`top 1.5–3%`), làm `valid_fraction` của `teacher_slow` trong jsonl bị thấp giả ~2×. Luôn dùng `tools/diagnose_slow_teacher.py checkpoint` để so 1-1 cùng ngưỡng `ir_real`.

### 3.2. Kết quả Pretrain `teacher_rgb_clean` (TODO 1 — Hoàn tất 2026-12-28)

- **Nguồn & Notebook:** [notebooks/pretrain_clean_rgb_teacher_flir.ipynb](../notebooks/pretrain_clean_rgb_teacher_flir.ipynb) · [Kaggle: `phamduccuong05/flir-pretrain-clean-rgb-teacher-6k`](https://www.kaggle.com/code/phamduccuong05/flir-pretrain-clean-rgb-teacher-6k) (`NvidiaTeslaT4`, tổng 257.9 phút train + full eval).
- **Cấu hình chính:** Disjoint `2,064` ảnh RGB (`stems[:N//2]`, `rgb_rfs_threshold=0.25`, `rgb_min_area=16.0`), `fcos_resnet50_fpn` (`weights="DEFAULT"`, `coco_tower`, `trainable_backbone_layers=3`, `GIoU`, `center_r=1.5`, `min_sizes=640..800`), `total_iters=6000`, `batch=4`, `SGD(lr=0.004, warmup=500, flat→2400, cosine→0.0002)`, **full `StrongAug` trừ `RandomErasing`** (`HFlip + ColorJitter(0.4,0.4,0.4,0.1,p=0.8) + RandomGrayscale(p=0.2) + Blur(k=5,σ∈[0.1,2.0],p=0.5)`, `erasing=False`), **Self-EMA 1 chiều** (`ema_start=500`, `ema_alpha=0.998`, không KD).
- **Bảng COCO đầy đủ (FLIR Aligned Val — 1,013 ảnh):**

| Checkpoint (`step`) | Domain | Model Key | **AP** | **AP50** | **AP75** | `AP_S / AP_M / AP_L` | `Per50 / Car50 / Bik50` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`best_rgb_teacher.pth`** (`3,500`) | **RGB** | `student` | `30.82` | `64.87` | `25.34` | `15.02 / 38.43 / 52.79` | `65.34 / 78.78 / 50.48` |
| **`best_rgb_teacher.pth`** (`3,500`) | **RGB** | **`rgb_teacher` (Self-EMA)** | **`31.73`** | **`66.10`** | **`26.38`** | **`16.08 / 39.31 / 53.04`** | **`66.53 / 80.73 / 51.04`** |
| **`best_rgb_teacher.pth`** (`3,500`) | **IR (0-shot)** | `student` | `31.17` | `61.75` | `26.83` | `16.18 / 38.46 / 55.41` | `61.69 / 71.82 / 51.73` |
| **`best_rgb_teacher.pth`** (`3,500`) | **IR (0-shot)** | **`rgb_teacher` (Self-EMA)** | **`33.92`** | **`66.92`** | **`28.93`** | **`19.51 / 40.85 / 54.43`** | **`67.46 / 78.37 / 54.94`** |
| `best_rgb_model.pth` (`5,000`) | RGB | `student` / `rgb_teacher` | `30.80` / `31.41` | `65.02` / `65.42` | `25.18` / `25.78` | `S: 15.56 / 15.80` | `B: 48.60 / 49.33` |
| `best_rgb_model.pth` (`5,000`) | IR (0-shot) | `student` / `rgb_teacher` | `31.01` / `31.99` | `63.49` / `64.99` | `25.13` / `26.38` | `S: 15.82 / 17.04` | `B: 52.68 / 54.34` |
| `final_model.pth` (`6,000`) | RGB | `student` / `rgb_teacher` | `30.74` / `30.96` | `64.40` / `64.68` | `24.42` / `24.80` | `S: 14.86 / 15.32` | `B: 47.69 / 47.60` |
| `final_model.pth` (`6,000`) | IR (0-shot) | `student` / `rgb_teacher` | `30.85` / `31.36` | `62.93` / `63.96` | `25.27` / `25.66` | `S: 15.61 / 16.36` | `B: 51.08 / 52.15` |

- **Đường cong VOC11 `mAP@0.5` (`step 0 → 6000`):**
  - `rgb_ema`: `0.6187 (1k) → 0.6231 (1.5k) → 0.6281 (2k) → 0.6405 (2.5k) → 0.6472 (3k) →` **`0.6509 (3.5k)`** `→ 0.6503 (4k) → 0.6455 (4.5k) → 0.6452 (5k) → 0.6426 (5.5k) → 0.6386 (6k)`.
  - `ir_ema` *(0-shot)*: `0.6478 (1k) → 0.6372 (1.5k) → 0.6487 (2k) → 0.6576 (2.5k) → 0.6497 (3k) →` **`0.6566 (3.5k)`** `→ 0.6528 (4k) → 0.6424 (4.5k) → 0.6390 (5k) → 0.6322 (5.5k) → 0.6275 (6k)`.
- **Kết luận chọn weight:** **`best_rgb_teacher.pth` (`step = 3,500`, key `"rgb_teacher"`)** thắng tuyệt đối mọi đối thủ (Self-EMA hơn `student` **`+0.91 AP / +1.23% AP50`** trên RGB và **`+2.75 AP / +5.17% AP50`** trên IR zero-shot), chứng minh đặc trưng FPN học theo **hình dáng bất biến màu sắc cực sạch**. Trọng số này chỉ chọn mốc dừng bằng `RGB Val` (không dùng `IR Val`, không backprop trên val), nằm giữa vùng phẳng đỉnh `3k–4k`.

### 3.3. Miền Trung Gian Phổ `RandomMono-SRD` & Lịch `Stage-2-Only SRD` (`origin/feat/spectral-intermediate-domain`, `84f5b78`)

> Nguồn đầy đủ nằm trong worktree nhánh **`feat/spectral-intermediate-domain`** (`commit 1c2cee5 → 04f759a → a71c762 → 84f5b78`, gồm `randommono_srd.py`, `bridge_diagnostics.py`, và 3 file báo cáo chi tiết trong `ablation_study/01..03_*.md` của worktree đó).

- **Pipeline 6 bước `RandomMono-SRD` (`04f759a`, pure PyTorch GPU, 0 tham số học, 0 rò rỉ GT, 0 overhead inference):**
  1. **Target IR Spectral Stats:** fit 1 lần trên `ir_train` rời rạc (48 bin phổ biên độ xuyên tâm 1D + `img_mean_mu/std`, `stats_max_samples=512`, `seed=42`).
  2. **Letterbox / Warp Masking (`04f759a`):** quét `cumprod` từ 4 cạnh trên pixel `≤ 2/255`, co 2px tạo `interior_mask` loại bỏ 25–30% viền đen warp ảnh FLIR RGB khỏi MAD/Gamma-DC/DDE → khôi phục đúng `MAD sigma` (`0.00097 → 0.00194`), **giảm `-30.2%` độ lệch chuẩn nhiễu trời đêm** (`0.0371 → 0.0259`) và giữ viền đen `0.0000` (0 ringing FFT).
  3. **RandomMono (`Dirichlet α=1.5`):** trộn 3 kênh xóa màu RGB→IR mà tránh dồn >90% vào kênh Blue nhiễu.
  4. **MAD Adaptive Wavelet Denoise:** 2-level zero-phase Haar SWT + BayesShrink trên `HH1, LH1, HL1, HH2` (đo `σ_n` trên `interior_mask`), khử hạt nhiễu cảm biến đêm trước FFT mà giữ nguyên `LL2, LH2, HL2`.
  5. **Pre-FFT Gamma-Anchored DC (`dc_blend=0.55`, `γ ∈ [0.65, 1.55]`) + 1D Radial PSD Matching (`48 bin, γ=0.85, g ∈ [0.35, 2.25]`):** kéo độ sáng neo `0^γ=0 / 1^γ=1`, khớp **chỉ biên độ phổ 1D**, **giữ 100% pha hình học**.
  6. **Noise-Gated DDE (`strength=0.55, gate_k=2.5, sat=0.14`):** 2-level Haar SWT khuếch đại biên ngang/dọc `LH/HL` qua cổng `a²/(a²+(2.5σ_n)²)` → sắc nét vật nhỏ (`person`, `bicycle`) không nổ nhiễu nền.

- **Bảng Ablation Miền Trung Gian (`E0–E5`, nền 12k `c8ca984`, COCO chính thức `FLIR IR Val` 1,013 ảnh):**

| Bản | Miền & Tỷ lệ (`RGB : MID : IR_GAN : IR_real`) | Đỉnh online `T_ir` (`step`) | Cuối `12k` *(trôi)* | **`ir_teacher`** (`AP / AP50 / AP75`) | **`student`** (`AP / AP50`) | `AP_small` (`ir_t`) | `P / C / B` (`AP50`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** *(S1 RGB)* | `10:0:0:0` (`0→1.5k`) | `65.07` (`@500`) | — | — *(`@1.5k`: `34.4 / 67.3`)* | `33.87 / 66.27` | `20.45` | `69.6 / 77.3 / 51.9` |
| **`E1`** *(Direct Jump)* | `10:0:0:0 → 8:0:0:2 → 6:0:0:4 → 5:0:0:5 → 4:0:0:6` | `58.49` (`@12k`) | sập `-12.07%` @2k | **`32.95 / 59.00 / 32.53`** | `32.86 / 58.38` | `20.66` | `57.7 / 71.8 / 47.5` |
| **`E2`** *(SRD Only)* | `10:0:0:0 → 5:5:0:0 → 3:6:0:1 → 2:6:0:2 → 2:4:0:4` | `69.99` (`@5k`) | `60.60` (`-9.39%`) | **`37.43 / 71.44 / 33.07`** | `37.28 / 71.01` | `22.74` | `72.2 / 82.4 / 59.7` |
| **`E3`** *(IR_GAN Only)* | `10:0:0:0 → 5:0:5:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4` | **`71.92`** (`@8.5k`) | **`68.64` (`-3.28%`)** | **`39.43 / 73.79 / 36.04`**<br>(`@9k`: `39.42 / 73.52 /` **`36.29`**) | **`38.72 / 72.77`** | **`25.79`** (`25.97`) | `74.4 /` **`85.0 / 62.0`** |
| **`E4_ref`** *(CLAHE+Bézier)* | `10:0:0:0 → 5:3:2:0 → 3:3:3:1 → 2:2:4:2 → 2:1:3:4` | `71.20` (`E0_new`) | `67.06` (`-4.14%`) | `38.74 / 73.09 / 35.77` | `38.31 / 72.20` | `25.63` | `73.1 / 85.1 / 61.1` |
| **`E5`** *(Full `SRD+GAN` cũ)* | `10:0:0:0 → 5:3:2:0 → 3:3:3:1 → 2:2:4:2 → 2:1:3:4` | `71.43` (`@8k`) | `67.23` (`-4.20%`) | `38.92 / 73.20 / 35.03` | `38.53 / 72.66` | `25.49` | `74.4 / 84.8 / 60.3` |
| **`E5_v2`** *(Stage-2-Only `SRD`, `04f759a`)* | **`10:0:0:0 → 5:3:2:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4`** | `71.52` (`@8k`) | `70.13` (**`-1.39%`**) | `38.57 / 73.31 / 33.91`<br>*(slow `@10.5k`: `38.69 / 73.37`)* | `38.41 / 72.73` | `25.42` | `73.9 / 84.9 / 61.1` |

### 3.4. Bảng Đối Chứng Đợt 2: Frozen `teacher_rgb_clean` + `D1` + `FC/Projector` (`R1–R3`) & Hợp Nhất (`U1`)

| Bản chạy | Miền & Lịch 5 stage | FC (`inter / gan`) | Proj | Đỉnh online `ir_t` (S4→S5) | `best_ir`: **`ir_teacher`** (`AP / AP50 / AP75`) | `best_ir`/`best_m`: **`teacher_slow`** | `best_model`: **`student`** (`step`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R1`** ([Kaggle](https://www.kaggle.com/code/phamduccuong05/flir-r1-clean-priv-nofc-12k), `seed=42`) 🏆 | `CLAHE+Bézier` 5-stage (`5:3:2:0→3:3:3:1→...`) | **`0 / 0`** | No | **`0.7204`** (`-2.44%`) | **`39.16 / 73.96 / 35.32`** | **`39.22 / 74.24 / 35.48`** | `38.77 / 73.43` (`9.0k`) |
| **`R2`** ([Kaggle](https://www.kaggle.com/code/phamduccuong05/flir-r2-clean-priv-fc-noproj-12k), `seed=42`) | `CLAHE+Bézier` 5-stage | `0.5 / 0.25` | No | `0.7177` (`-3.67%`) | `38.63 / 73.45 / 34.00` *(9.5k: `38.81`)* | `39.09 / 73.71 / 35.00` (`9.5k`) | `38.63 / 73.02` (`9.5k`) |
| **`R3`** ([Kaggle v2](https://www.kaggle.com/code/phamduccuong05/flir-r3-clean-priv-fc-proj-12k), `seed=42`) | `CLAHE+Bézier` 5-stage | `0.5 / 0.25` | **Yes** | — | `38.26 / 73.21 / 33.57` *(best_m: `38.63`)* | `38.68 / 73.48 / 34.10` (`best_m`) | `37.97 / 73.21` |
| **`U1_Proj`** *(Server #1, no seed)* | `RandomMono-SRD` `E5_v2` (`5:3:2:0→3:0:6:1→...`) | `0.5 / 0.25` | **Yes** | `0.7167` (**`-1.53%`**) | `38.89 / 73.40 / 35.14` | `38.92 / 73.37 / 35.28` *(12k: `38.71 / 73.47`)* | **`39.03 / 73.78`** (`9.0k`) |
| **`U1_NoFC`** *(Server #2, no seed)* | `RandomMono-SRD` `E5_v2` (`5:3:2:0→3:0:6:1→...`) | **`0 / 0`** | No | `0.7145` (`-1.84%`) | `38.84 / 73.33 / 34.64` | `38.69 / 73.18 / 34.50` | `38.25 / 73.00` (`5.5k` sớm) |

- **Bằng chứng cơ chế 4 tầng (`bridge_diagnostics.py`, 1,013 ảnh FLIR Val) & Lý do đổi Ratio (`E5_v2`):**
  - **Cầu khoảng cách & tính bổ trợ:** `FID` giảm tuyến tính **`104.5 (RGB) → 55.0 (SRD) → 32.5 (IR_GAN) → 0 (IR)`**; `SRD` vượt trội về phổ & hình học (**`1D PSD L1 = 0.093`** vs GAN `0.230`, **`Fourier Phase = 0.95`** vs `0.47`, **`Small Edge IoU = 0.82`** vs `0.60`, **`Small SSIM = 0.96`** vs `0.81`), còn `IR_GAN` gần cực tính nhiệt `Real IR` nhất (`EMD 0.040`, FPN `MMD² 0.003`).
  - **Chống sốc tức thời tại bước `1500 → 1501`:** nhảy thẳng `Real IR` (`Jump P2`) làm `cos` gradient tụt `6.5×` xuống **`+0.069`** (`23.3%` Head ngược chiều, `fg_precision = 27.2%`, bỏ sót `68.5%` vật nhỏ); **`SRD` giữ `cos = +0.450` (`0%` xung đột)**, cao hơn cả `IR_GAN (+0.330)`.
  - **Điểm cắt Stage 2 → Stage 3 (`ADR E5_v2`):**
    1. **Trong Stage 2 (`@2k → @4k`):** `E3` nhảy thẳng `100% RGB → 50% IR_GAN` làm `student` bị hẫng `-1.85%` (`66.04 → 64.19`), còn **`5:3:2:0` (`30% SRD + 20% IR_GAN`)** giúp `student` leo mượt hơn `E3` tới **`+2.16%`** (`66.35` vs `64.19` @3k) và `T_ir` thắng `E3` ở mọi mốc `@2k → @4k` (`+0.44% → +0.66%`).
    2. **Từ Stage 3–5 (`@4k → @12k`):** giữ `30% → 20% → 10%` `MID` sang S3–S5 đã cướp ~43% số bước `IR_GAN` (`5,700 → 3,250`) và kéo thêm `FC=0.50` không cần thiết → **tắt sạch `SRD` từ Stage 3 (`3:0:6:1 → 2:0:6:2 → 2:0:4:4`)**, nâng ngân sách `IR_GAN` lên `5,100` bước (tăng `+57%` so với `E5` cũ) trong khi giữ trọn đệm chống sốc `SRD` ở Stage 2 (`600` bước).
- **Các hướng miền trung gian đã bác bỏ:** `ASWB/HASWB` (làm nhòe biên vật nhỏ + halo kép), `Highlight Fold` (đốm đen đèn pha), cộng DC tuyến tính / Gamma-DC sau FFT (sương xám đêm & phá phổ RPSD), ước lượng MAD/DC không loại viền đen warp.

---

## 4. Lịch sử Các Phiên bản Thử nghiệm Khác (Base cũ, StrongAug/LR, Dynamic KD, Tách Teacher)

Bảng tổng hợp toàn bộ các phiên bản đã chạy trước và song song chuỗi `E0–E2` để không lặp lại hướng đã bác bỏ:

| Phiên bản & Nguồn / Link | Cấu hình đặc trưng | Đỉnh online / Stage 1 | COCO `ir_teacher` (`AP / AP50 / AP75`) | COCO `student` & `rgb_teacher` | Phát hiện & Kết luận rút ra |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`MFR-v2 11k`** *([Kaggle: `phamduccuong05/notebookbb6a2ac100`](https://www.kaggle.com/code/phamduccuong05/notebookbb6a2ac100))* | Baseline 11k coupled EMA, `no-StrongAug`, `min_lr=0.25`, `1.5k/2k/2.5k/3k/2k` | Đỉnh `0.7125` (`7.0k`) → `0.6719` (`11k`) | **`38.89 / 73.17 / 35.66`** | `slow`: `38.58 / 72.94 / 34.89` | Mốc đối chứng sạch 1-1 cho `DRG-KD 11k` và `Decoupled RGB 11k`. |
| **`DRG-KD 11k`** *(`feat/dynamic-reliability-kd`, `f4fc9ac` — [Kaggle: `phmcnghihi/notebookc082be3e11`](https://www.kaggle.com/code/phmcnghihi/notebookc082be3e11))* | Dynamic Reliability-Gated KD (`denom=reliability`, `ir_delta=0.15`, `art_delta=0.1`) | Đỉnh `0.7080` (`7.0k`) → `0.6714` (`11k`) | `38.27` *(tụt `-0.62 AP / -1.67% AP75`)* | `corr(T_ir, T_slow) = 0.953` | **Bác bỏ `denom=reliability`** (làm yếu `loss_kd_box/quality`); phát hiện 2 teacher coupled EMA quá giống nhau (`corr=0.953`) nên cổng dynamic chỉ rung `±0.01`, và phát hiện gốc cú rơi S5 do `top_ratio 1.5%→3.0%` & `min_hm 0.35→0.25`. |
| **`12k StrongAug 5 stage + bb_mult=0.5`** *(bản C cũ trong `DEFAULT_TRAINING_CONFIG`)* | `StrongAug` cả 5 stage, `backbone_lr_mult=0.5`, `min_lr=0.1`, `2k/2k/3.5k/2.5k/2k` | S1 **`0.6383`** (`1.5k`, `+7.32%`)<br>Đỉnh `0.7085` (`9.0k`), S5 **`-1.42%`** | `38.10 / 72.41 / 33.43`<br>(`AP_large 54.33`, `AP_small 25.72`) | `student AP50`: **`72.09`** (lệch `-0.32%`)<br>`slow`: `37.98` | `StrongAug` triệt overfit Stage 1 nhưng kéo tụt `AP_large (-3.87%)` & `AP75 (-2.30%)` nếu bật ở Stage 2–5; `bb_mult=0.5` kìm `layer3–4` thích nghi sang IR → **chốt `strong_aug_stage1_only=True` & `backbone_lr_mult=1.0`**. |
| **`accum=2 (lr=0.008, StrongAug)`** *(bản B cũ)* | `batch=4×2` (eff. 8), `lr=0.008`, `StrongAug` | S1 `0.6057` *(rớt `0.5330` @1000)* | *(dừng sớm — chậm `2.2×`)* | — | Dao động mạnh trên weight COCO pretrained và quá chậm → **chốt giữ `batch=4×1, lr=0.004`**. |
| **`Decoupled Pure-RGB 11k`** *(`feat/decoupled-rgb-teacher` — [Kaggle: `phamduccuong05/flir-f-lsesim-bridge-decoupled-rgb-teacher-11k`](https://www.kaggle.com/code/phamduccuong05/flir-f-lsesim-bridge-decoupled-rgb-teacher-11k))* | `rgb_teacher` học SGD thuần trên `rgb` only (bỏ EMA từ student), lịch 11k `no-StrongAug` | S2–S3 thắng **`+0.85% → +1.36%`** (`0.6795` @2k, đỉnh `0.7116`) | `6k`: `37.97 / 72.97 / 33.09` (`P=73.9 / C=83.2 / B=61.8`)<br>`7.5k`: `38.15 / 72.61 / 33.44` (`L=57.10, S=23.70`) | `student 7.5k`: `37.36 / 72.07 / 32.58`<br>`rgb_T` IR: `27.26–29.44 / 56.3–59.2 / 21.9–24.7`<br>`rgb_T` RGB Val: `62.6` (6k) / `64.4` (11k) | Tách riêng `rgb_teacher` giúp **`saga` & `ir_gan` hội tụ cực mạnh ở S2–S3** và nâng `AP_large=57.10`, nhưng ép thầy thuần RGB (`56%` trên IR) dạy `ir_real` (`0.5/0.4/0.3`) kéo tụt `AP75 (-2.2%)` & `AP_small (-2.0%)`. |
| **`GT-Anchored Bridge 12k`** *(`feat/gt-anchored-bridge-teacher`, `058fe43` — Server)* | `T_sup` học SGD trên `rgb + saga + ir_gan` (`lr_mult=0.5, self_ema=0.999`, 100% GT thật), `StrongAug S1`, `min_lr=0.1` | S1 ổn định `0.6059`, đỉnh `best_ir` (`7.5k`) | `7.5k`: `37.81 / 73.15 / 32.51` (`L=56.66, S=24.16`)<br>`10.5k`: `37.72 / 72.70 / 32.56` (`P=74.5 / C=84.7 / B=59.0`) | `student 10.5k`: `37.38 / 72.22 / 32.12`<br>`T_sup` IR: `34.68 / 69.52 / 28.67` (`S=19.97`, tụt `33.50` @10.5k)<br>**`T_sup` RGB Val: `31.09 / 65.98`** (`bike 51.01`) | Chứng minh **2 kết luận quyết định**: (1) Teacher RGB tách riêng đạt kỷ lục **`65.98%` RGB Val** & kéo `AP_large=56.66`; (2) Không được dùng teacher chưa thấy `ir_real` để thay `teacher_slow` trên `ir_real` (bị trần `28.7% AP75 / 20.0% AP_small` do GAN 256×256) và không chạy SGD liên tục tới 12k (overfit nguồn sau `7.5k`) → **sinh ra kiến trúc Frozen `teacher_rgb_clean` + giữ `teacher_slow`**. |

### Tóm tắt các hướng đã bác bỏ (không lặp lại)
1. Thay `teacher_slow` trên `ir_real` bằng teacher thuần RGB hoặc GT-anchored GAN-bridge SGD (`-2.5% → -3.0% AP75`, `-1.5% AP_small`, overfit nguồn sau `7.5k`).
2. Dùng `kd_denominator_mode = "reliability"` (`-0.62 AP / -1.67% AP75`) hoặc lắp Dynamic Ratio lên 2 teacher coupled EMA (`corr = 0.953`).
3. Bật `StrongAug` suốt 5 stage (`-3.87% AP_large`, `-2.30% AP75`), hạ `backbone_lr_mult = 0.5`, hoặc dùng `grad_accum_steps = 2` với `lr = 0.008` trên ResNet50 COCO.
4. Mở lỏng ngưỡng KD Stage 5 lên `(0.030, 0.25)` khi bật `class_balance_min_share = 0.15` (gây bùng phát ảo giác `bicycle`, sập `-4% → -8.35%`).
5. Tăng trọng số `Feature Consistency` trực tiếp không projector vào `teacher_slow` (`E2` chứng minh tắt FC cũ còn tốt hơn trên hầu hết chỉ số).

---

## 5. Các Quyết Định Thiết Kế Đã Chốt (`D1–D7`) cho Workflow Mới

- **D1 — Khóa chặt ngưỡng KD Stage 5:** Trong `configs/distillation.py`, giữ cố định **`ir_teacher.phase4 = (top_ratio=0.015, min_hm=0.35)`** giống hệt `phase3` (không mở lên `0.030 / 0.25`). Triệt tiêu tận gốc nguồn rác nền `87% bgFP` ở Stage 5.
- **D2 — Giữ bắt buộc `teacher_slow` trên `ir_real`:** Duy trì `ir_real_rgb_teacher_weights = (0.0, 0.0, 0.5, 0.4, 0.3)` để chống Confirmation Bias.
- **D3 — Nâng cấp `Privileged RGB KD` bằng Frozen `teacher_rgb_clean`:** Pretrain riêng theo `RGB Val`, đóng băng hoàn toàn tại `best_rgb_teacher.pth` (`key="rgb_teacher"`), thay thế `teacher_slow` trên `saga/intermediate (0, 0, 0.4, 0.3, 0.2)` & `ir_gan (0, 0.4, 0.3, 0.2, 0.1)`. Loại bỏ overfit nguồn sau `7.5k` và giữ **0 thêm lượt forward teacher/step**.
- **D4 — Kết luận chốt bỏ `Feature Consistency`:** Qua 2 vòng kiểm chứng độc lập (`E2 > E0_new` và **`R1 (39.22 / 74.24) > R2 (39.09 / 73.71) > R3 (38.68 / 73.48)`**), ép ROI Feature Consistency `P3–P5` giữa backbone IR và RGB đều làm giảm điểm kể cả khi dùng Frozen `teacher_rgb_clean` và `1×1 Conv Projector`. Chỉ giữ **Output-level Privileged RGB KD** (`--color-consistency-weight 0 --gan-feature-consistency-weight 0`).
- **D5 — Chốt `min_lr_ratio = 0.25` & `strong_aug_erasing = False`:** Cả 2 nhánh độc lập (`feat/clean-rgb-oracle-kd` & `feat/spectral-intermediate-domain`) đều hội tụ về cùng 2 quyết định này: sàn LR `0.001` giữ lực GT ở Stage 4–5 (khớp các mốc kỷ lục đỉnh), tắt `RandomErasing` trong `StrongAug` Stage 1 bảo toàn biên vật thể nhỏ.
- **D6 — Kiến trúc mục tiêu 3 vai trò độc lập (`Dual-Timescale Target EMA + Frozen Privileged RGB Oracle`):**
  1. `teacher_ir` (Fast EMA của `student`) → thích nghi đích trên `intermediate (S3–S5)`, `ir_gan`, `ir_real` *(ngưỡng Stage 5 khóa `1.5% / 0.35`)*.
  2. `teacher_slow` (Slow EMA của `student`) → mỏ neo thời gian chống Confirmation Bias trên `ir_real` (và `rgb`).
  3. `teacher_rgb_clean` (Frozen RGB Oracle) → chỉ chạy trên miền có ảnh RGB cặp đôi (`intermediate`, `ir_gan`) cho `Privileged RGB KD` & `FC (+ 1×1 Conv Projector)`, **không bao giờ suy luận trên `ir_real`**.
- **D7 — Miền trung gian phổ `RandomMono-SRD` & Đối chứng lịch ratio đồng `seed=42`:**
  - Dùng **`RandomMono-SRD` (`04f759a`)** thay `CLAHE+Bézier` (vượt `E0_new` ở `E5` và vượt `R3` ở `U1_Proj`). Tuy nhiên thực nghiệm 3/3 bản (`E5_v2 = 38.57`, `U1_NoFC = 38.84`, `U1_Proj = 38.89`) cho thấy lịch cắt đột ngột `E5_v2` (`5:3:2:0 → 3:0:6:1`) yếu hơn cả `E3` (`5:0:5:0 → 3:0:6:1`, `39.43 AP`) lẫn `R1` (`5:3:2:0 → 3:3:3:1`, `74.24 AP50`).
  - Đã bổ sung `--seed 42` vào [example_flir.py](../example_flir.py) để so sánh công bằng tuyệt đối trên 3 bản chốt: **`U2` (`SRD-Full` 5-stage + `R1`)**, **`U3` (`E3` + `R1`)**, và **`U1_NoFC` (`E5_v2` + `R1`, `seed=42`)**.

---

## 6. Cấu Hình Mặc Định Hiện Tại Trên Codebase (`feat/unified-srd-clean-rgb-oracle`) & Cách Chạy

### 6.1. Bảng tham số default cố định trong code

Mọi tham số dưới đây đang là default trên nhánh tổng **`feat/unified-srd-clean-rgb-oracle`** trong [configs/training.py](../configs/training.py), [configs/randommono_srd.py](../configs/randommono_srd.py), [configs/distillation.py](../configs/distillation.py), [configs/gan_bridge.py](../configs/gan_bridge.py), [configs/loss.py](../configs/loss.py), [configs/data.py](../configs/data.py), đồng bộ sang [example_flir.py](../example_flir.py) và [flir_flsesim_bridge_feature_consistency_10k.ipynb](../notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb):

| Nhóm | Tham số | Default (`feat/unified-srd-clean-rgb-oracle`) | Nhánh nền (`feat/privileged-rgb-kd`) | Ghi chú / Lý do chọn |
| :--- | :--- | :--- | :--- | :--- |
| **Miền trung gian (D7)** | `intermediate_domain` | **`"randommono_srd"`** (`04f759a`) | `"randommono_clahe_bezier"` | 6 bước phổ GPU thuần PyTorch (48-bin 1D RPSD + Gamma-DC + MAD SWT + Noise-Gated DDE), fix viền đen warp |
| **Lịch 12k & Tỷ lệ (D7)** | `total_iters` | `12000` | `12000` | `S1/S2/S3/S4/S5 = 1.5k / 2.0k / 3.5k / 3.0k / 2.0k` |
| | `bridge_schedule.phase_ratios` | **`10:0:0:0 → 5:3:2:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4`** | `10:0:0:0 → 5:3:2:0 → 3:3:3:1 → 2:2:4:2 → 2:1:3:4` | `E5_v2` Stage-2-Only `SRD` (`600` SRD anti-shock S2 + `5,100` IR_GAN S2–S5) |
| | `bridge_schedule.phase_fractions` | `(0.125, 0.29166, 0.58333, 0.83333, 1.0)` | `(0.125, 0.29166, 0.58333, 0.83333, 1.0)` | Mốc `1500 / 3500 / 7000 / 10000 / 12000`; `ema_start = 750` |
| **Ngưỡng KD (D1)** | `distill.ir_teacher.phase4` | **`(0.015, 0.35)`** | `(0.030, 0.25)` | Khóa cứng Stage 5 bằng `phase3` để triệt ảo giác nền `87% bgFP` |
| **Augmentation (D5)** | `aug.strong_aug` / `erasing` / `stage1_only` | `True` / **`False`** / `True` | `True` / `True` / `True` | Chống overfit RGB Stage 1, tắt `RandomErasing` để giữ sạch biên vật thể nhỏ |
| | Small-Patch MIC (`ir_real`) | `prob=0.8, patch=32, ratio=0.35` | `prob=0.8, patch=32, ratio=0.35` | Domain regularization chuẩn trên `ir_real` |
| **Batch & LR (D5)** | `batch_size` × `grad_accum_steps` | `4 × 1` | `4 × 1` | `accum=2` tốn `2.2×` thời gian và dao động mạnh trên COCO pretrained |
| | `base_lr` / `warmup_iters` / `cosine_start` | `0.004` / `1000` / `0.6` (`step 7200`) | `0.004` / `1000` / `0.6` | `backbone_lr_mult = 1.0` (`0.5` kìm `layer3–layer4` thích nghi sang IR) |
| | `min_lr_ratio` | **`0.25`** (sàn `0.001`) | `0.10` (sàn `0.0004`) | Khớp cả 2 mốc kỷ lục đỉnh (`39.17 AP` & `73.96 AP50`), giữ lực GT ở Stage 5 |
| **Clean RGB & FC (D3–D4)** | `pretrained_rgb_teacher` / `key` | `None` / `"rgb_teacher"` | *(chưa có)* | Truyền `--pretrained-rgb-teacher weights/best_rgb_teacher.pth` để kích hoạt Frozen RGB Oracle |
| | `color_consistency_use_projector` | `False` | *(chưa có)* | Bật bằng `--fc-use-projector` (`1×1 Conv2d` `dirac_` cho `P3–P5`, bỏ khi inference) |

### 6.2. Lệnh chạy thực nghiệm trên GPU server (`feat/unified-srd-clean-rgb-oracle`)

**Bước 0 — Tải Frozen `teacher_rgb_clean` (`best_rgb_teacher.pth`, `step = 3,500`) từ Kaggle:**
```bash
mkdir -p weights
kaggle kernels output phamduccuong05/flir-pretrain-clean-rgb-teacher-6k -p weights_clean_rgb
cp weights_clean_rgb/output_clean_rgb_teacher_6k/best_rgb_teacher.pth weights/best_rgb_teacher.pth
```

**Mẫu script chạy chung (thay `RUN_NAME` và `EXTRA_FLAGS` theo bảng 3 bản phía dưới):**
```bash
DATA=/home/intern/D3T/data/align
GAN="$PWD/latest_net_G_A.pth"
CLEAN_RGB="$PWD/weights/best_rgb_teacher.pth"

# Chọn chế độ chạy cho nhánh hợp nhất U1 (mặc định đã bật RandomMono-SRD + E5_v2 Stage-2-Only + D1 + min_lr=0.25 + erasing=False):
#   U1 (NoFC):           RUN_NAME="exp_U1_unified_nofc_12k"      EXTRA_FLAGS="--color-consistency-weight 0 --gan-feature-consistency-weight 0"
#   U1 (CleanFC-NoProj): RUN_NAME="exp_U1_unified_fc_noproj_12k" EXTRA_FLAGS="--no-fc-use-projector"
#   U1 (CleanFC-Proj):   RUN_NAME="exp_U1_unified_fc_proj_12k"   EXTRA_FLAGS="--fc-use-projector"
#   (Nếu muốn chạy U1 theo lịch E3 100% IR_GAN không SRD, thêm: --bridge-ratios 10:0:0:0,5:0:5:0,3:0:6:1,2:0:6:2,2:0:4:4)
RUN_NAME="exp_U1_unified_fc_proj_12k"
EXTRA_FLAGS="--fc-use-projector"
OUT="$PWD/outputs/$RUN_NAME"
mkdir -p "$OUT"

nohup bash -c '
  set -e
  python example_flir.py \
    --data_root "'"$DATA"'" \
    --output_dir "'"$OUT"'" \
    --workflow gan_bridge \
    --gan-weights "'"$GAN"'" \
    --pretrained-rgb-teacher "'"$CLEAN_RGB"'" \
    --pretrained-rgb-teacher-key rgb_teacher \
    '"$EXTRA_FLAGS"' \
    --eval-pseudo-labels

  for ckpt in best_ir_teacher.pth best_model.pth final_model.pth; do
    if [ -f "'"$OUT"'/$ckpt" ]; then
      stem="${ckpt%.pth}"
      python evaluate_coco.py \
        --checkpoint "'"$OUT"'/$ckpt" \
        --data-root "'"$DATA"'" \
        --domain ir \
        --model-key all \
        --batch-size 4 \
        --output "'"$OUT"'/coco_ir_${stem}_all.json"
    fi
  done

  python tools/diagnose_slow_teacher.py curves \
    --run "'"$RUN_NAME"'='"$OUT"'" \
    --output-dir "'"$OUT"'/diag_curves"

  python tools/diagnose_slow_teacher.py checkpoint \
    --checkpoint "'"$OUT"'/final_model.pth" \
    --data-root "'"$DATA"'" \
    --output-dir "'"$OUT"'/diag_ckpt_final" \
    --phase phase4 --max-images 256 --num-vis 12
' > "$OUT/nohup.log" 2>&1 &

echo "PID=$! | Log: $OUT/nohup.log"
tail -f "$OUT/nohup.log"
```

### 6.3. Cờ override nhanh khi chạy ablation
- Cố định random seed giống Kaggle: `--seed 42`
- Đổi miền trung gian: `--intermediate-domain randommono_clahe_bezier` (hoặc `saga`; mặc định `randommono_srd`); tắt bước khử nhiễu wavelet SRD: `--no-srd-denoise`
- Đổi tỷ lệ 5 stage về `E3` (`IR_GAN Only`): `--bridge-ratios 10:0:0:0,5:0:5:0,3:0:6:1,2:0:6:2,2:0:4:4` (hoặc về lịch cũ `5:3:2:0 / 3:3:3:1 / 2:2:4:2 / 2:1:3:4`)
- Tắt `StrongAug`: `--no-strong-aug` (hoặc bật lại `RandomErasing`: `--strong-aug-erasing`; bật cả 5 stage: `--strong-aug-all-stages`)
- Đổi ngưỡng Stage 5 `ir_teacher`: `--ir-phase4-top-ratio 0.030 --ir-phase4-min-hm 0.25` (mặc định đang khóa D1 ở `0.015 / 0.35`)
- Đổi sàn LR: `--min-lr-ratio 0.1` (mặc định đang là `0.25`)
- Bật / tắt Frozen `teacher_rgb_clean`: truyền hoặc bỏ `--pretrained-rgb-teacher <ckpt>` (`--pretrained-rgb-teacher-key rgb_teacher|student`)
- Bật / tắt `1×1 Conv Projector`: `--fc-use-projector` / `--no-fc-use-projector`
- Đổi lịch về `58fd5fb` (`2k/2k/3.5k/2.5k/2k`): `--bridge-phase-fractions 0.16666 0.33333 0.625 0.83333 1.0`
- Tắt `teacher_slow` trên `ir_real` (`E1`): `--bridge-ir-real-rgb-weights 0 0 0 0 0`
- Tắt `Feature Consistency` (`E2` / `R1`): `--color-consistency-weight 0 --gan-feature-consistency-weight 0`
- Tắt `Privileged RGB KD` (`E0_no_priv`): `--bridge-inter-privileged-rgb-weights 0 0 0 0 0 --bridge-ir-gan-privileged-rgb-weights 0 0 0 0 0`
- Chẩn đoán offline Confirmation Bias & vẽ bbox cứu GT: xem `python tools/diagnose_slow_teacher.py --help` và [docs/PSEUDO_LABEL_EVALUATION.md](../docs/PSEUDO_LABEL_EVALUATION.md).
