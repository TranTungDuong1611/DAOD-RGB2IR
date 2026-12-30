# FLIR RGB → IR DAOD: Ablation Study, Benchmarks, Settings & Roadmap

> **Single Source of Truth** cho dự án **FLIR Aligned RGB → IR Unsupervised Domain Adaptive Object Detection** (FCOS + ResNet50-FPN COCO pretrained; nhánh nền `feat/privileged-rgb-kd` và nhánh tích hợp mới nhất `feat/clean-rgb-oracle-kd`).
> Tổng hợp trọn vẹn không bỏ sót: **(1) Trạng thái chứng minh & TODO**, **(2) Các mốc kỷ lục tốt nhất & full settings**, **(3) Bảng Ablation 5 run có kiểm soát & bằng chứng định lượng**, **(4) Toàn bộ lịch sử các phiên bản thử nghiệm khác (Base cũ, StrongAug/LR, Dynamic KD, Decoupled & GT-Anchored Teacher)**, **(5) 6 Quyết định Thiết kế (`D1–D6`)**, và **(6) Cấu hình mặc định & lệnh chạy chuẩn**.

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
| **3. `Feature Consistency` (Consistency Loss)** | **CHƯA CHỨNG MINH ĐƯỢC** *(sẵn sàng test với `teacher_rgb_clean`)* | So **`E0_new` vs `E2` (tắt FC `0/0`)**:<br>• Tắt FC cũ **TĂNG điểm** trên hầu hết chỉ số: `ir_teacher` **`38.87 AP`** (`teacher_slow` **`38.96 AP`**), `student` **`38.42 AP / 72.75 AP50`** (kỷ lục 12k), `AP_small` **`25.94`** (kỷ lục!), `AP_large` **`57.76`**, `person AP50` **`75.25%`**, độ sập S5 thấp nhất 5 run (`-3.92%`).<br>• Nguyên nhân: FC cũ ép trực tiếp `1 - cos` 1-1 không projector vào `teacher_slow` (feature RGB bị pha loãng bởi IR, `RGB person` yếu `~64.5%`). | **SẴN SÀNG KIỂM CHỨNG LẠI** bằng **Frozen `teacher_rgb_clean` (`66.10%` RGB / `66.92%` Zero-Shot IR) + `1×1 Conv Projector`** ở TODO 2–3. |
| **4. Nguyên nhân sập Stage 5 (`-4% → -8.35%`)** | **ĐÃ CHỨNG MINH XONG** | Tại `step=10,000`, `ir_teacher.phase4` mở ngưỡng `(0.015, 0.35) → (0.030, 0.25)` + `class_balance_min_share=0.15` + `bicycle scale=0.75` (`0.1875`) ép ~256 anchor/batch ảo giác `bicycle` (`HM=0.51–0.56`) trên nền đường trống (`FLIR_10007`, `FLIR_09976`, `FLIR_09931`), đẩy `bgFP` từ `74% → 87%`. | **CHỐT D1**: khóa chặt `ir_teacher.phase4 = (0.015, 0.35)` bằng đúng `phase3`. |
| **5. `teacher_rgb_clean` (Frozen RGB Oracle học hình dáng)** | **ĐÃ TRAIN XONG** *(TODO 1 hoàn tất)* | Run [Kaggle `flir-pretrain-clean-rgb-teacher-6k`](https://www.kaggle.com/code/phamduccuong05/flir-pretrain-clean-rgb-teacher-6k) (`best_rgb_teacher.pth`, `step=3500`, Self-EMA `key="rgb_teacher"`):<br>• **Kỷ lục `RGB Val`:** **`31.73 AP / 66.10 AP50 / 26.38 AP75`** (`P=66.53 / C=80.73 / B=51.04`, hơn `teacher_slow` `+2.69% AP50` và `+7.10% bicycle`).<br>• **Kỷ lục Zero-Shot `IR Val` (chưa từng thấy IR/GAN):** **`33.92 AP / 66.92 AP50 / 28.93 AP75`** (`AP_S=19.51, B=54.94%`, vượt `Decoupled Pure-RGB` cũ `+4.5→+6.7 AP` / `+7.7→+10.6% AP50`).<br>• Self-EMA thắng `student` thuần **`+0.91 AP` (RGB)** & **`+2.75 AP / +5.17% AP50` (IR 0-shot)**. | **CHỐT DÙNG** `best_rgb_teacher.pth` (`key="rgb_teacher"`) làm Frozen RGB Oracle cho TODO 2–3. |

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
- [ ] **TODO 3 — Chạy 3 bản đối chứng trên GPU server (cùng nhánh `feat/clean-rgb-oracle-kd`) để chứng minh Consistency Loss & chốt workflow tốt nhất:**
  - Cả 3 bản dùng chung: **3 nâng cấp mặc định** (`D1 phase4=(0.015,0.35)`, `min_lr_ratio=0.25`, `StrongAug S1 erasing=False`) + **Frozen `teacher_rgb_clean`** (`best_rgb_teacher.pth`, `key="rgb_teacher"`).
  - **`R1` (`Clean-Priv + FC=0`):** Tắt Feature Consistency (`--color-consistency-weight 0 --gan-feature-consistency-weight 0`) → đo phần tăng thuần từ D1 + LR floor + `erasing=False` + Clean Privileged RGB KD.
  - **`R2` (`Clean-Priv + Clean-FC`, không Projector):** Bật Feature Consistency (`0.5 / 0.25`, `--no-fc-use-projector`) lấy feature từ chính Frozen `teacher_rgb_clean` → so trực tiếp 1-1 với `R1` để chứng minh tác dụng FC khi teacher RGB đã sạch.
  - **`R3` (`Clean-Priv + Clean-FC + 1×1 Conv Projector`):** Giống hệt `R2` nhưng bật `--fc-use-projector` → chứng minh có cần `1×1 Conv Projector` để nắn hệ trục kênh backbone IR hay không, đồng thời chốt cấu hình vượt kỷ lục `39.17 AP / 73.96 AP50`.

---

## 2. Các Mốc Kỷ Lục Tốt Nhất Hiện Tại & Settings Chi Tiết

Toàn bộ kết quả đo bằng **COCO chính thức trên FLIR Aligned `ir_val` (1,013 ảnh)**, backbone **FCOS ResNet50-FPN (`weights="DEFAULT"`, `trainable_backbone_layers=3`)**:

| Mốc kỷ lục | Branch / Commit | Checkpoint (`step`) | **`ir_teacher`** (`AP / AP50 / AP75`) | **`teacher_slow`** (`AP / AP50 / AP75`) | **`student`** (`AP / AP50 / AP75`) | `AP_small / AP_large` (`ir_t`) | `P / C / B` (`AP50`) & `RGB Val` | Độ sập S4→S5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Kỷ lục `AP` & `AP_large`** *(11k All-Time Best)* | `feat/privileged-rgb-kd` (`97dcefa`) | `best_ir` (`7.5k`) | **`39.17 / 73.71 / 35.73`** | ~`38.6 / 73.0 / 35.0` | `— / 71.78 / —` | `25.77` / **`58.20`** | RGB Val ~`63.5` | `-2.45%` (`0.7176 → 0.6931`) |
| **2. Kỷ lục `AP50`** *(12k Server `58fd5fb`)* | `feat/privileged-rgb-kd` (`58fd5fb`) | `best_ir` (`8.0k`)<br>`best_model` (`10.5k`) | `38.70 /` **`73.96`** `/ 34.18`<br>`38.81 / 72.99 / 35.52` | `38.46 / 73.35 / 34.11`<br>**`38.92 / 73.55 / 35.03`** | `37.55 / 71.37 / 32.94`<br>`38.23 / 72.69 / 34.70` | `25.43 / 52.89`<br>`25.60 / 54.21` | `8k ir_t`: `74.3 / 85.0 /` **`62.5`**<br>`10.5k slow`: `75.2 /` **`85.4`** `/ 60.1`<br>RGB Val: `63.41` (8k) / `64.39` (12k) | **`-2.07%`** (`0.7205 → 0.6998`) |
| **3. Kỷ lục `student`, `AP_small` & `AP` nền 12k `c8ca984`** *(`E2` No FC)* | `feat/privileged-rgb-kd` (`c8ca984`, `FC=0`) | `best_ir` (`8.5k`) | `38.87 / 72.97 / 35.41` | **`38.96`** `/ 72.95 / 35.49` | **`38.42 / 72.75`** `/ 35.26` | **`25.94`** / `57.76` | **`75.3`** `/ 84.4 / 59.2` | `-3.92%` (`0.7131 → 0.6739`) |
| **4. Kỷ lục `AP75` nền 12k `c8ca984`** *(`E0_new`)* | `feat/privileged-rgb-kd` (`25c2673`) | `best_ir` (`6.0k`) | `38.74 / 73.09 /` **`35.77`** | `38.64 / 72.92 / 35.66` | `38.31 / 72.20 /` **`35.45`** | `25.63 / 56.20` | `73.1 / 85.1 / 61.1`<br>RGB Val: `64.16` (6k) / `63.51` (12k) | `-4.14%` (`0.7120 → 0.6706`) |
| **5. Kỷ lục `RGB Val` & `Zero-Shot IR`** *(Frozen `teacher_rgb_clean`)* | [Notebook `pretrain_clean_rgb_teacher_flir.ipynb`](../notebooks/pretrain_clean_rgb_teacher_flir.ipynb) ([Kaggle](https://www.kaggle.com/code/phamduccuong05/flir-pretrain-clean-rgb-teacher-6k)) | `best_rgb_teacher` (`3.5k`) | *(thuần RGB — chưa thấy IR/GAN)* | **RGB: `31.73 / 66.10 / 26.38`**<br>**IR 0-shot: `33.92 / 66.92 / 28.93`** | RGB: `30.82 / 64.87 / 25.34`<br>IR: `31.17 / 61.75 / 26.83` | RGB: `16.08 / 53.04`<br>IR: `19.51 / 54.43` | RGB: **`66.5 / 80.7 / 51.0`**<br>IR 0-shot: **`67.5 / 78.4 / 54.9`** | *(đỉnh phẳng `3k–4k`, hơi overfit sau `4k`)* |
| **6. `RGB Val` cũ** *(GT-Anchored SGD)* | `feat/gt-anchored-bridge-teacher` (`058fe43`) | `best_ir` (`7.5k`)<br>`best_model` (`10.5k`) | `37.81 / 73.15 / 32.51`<br>`37.72 / 72.70 / 32.56` | IR: `34.68 / 69.52 / 28.67`<br>IR: `33.50 / 68.09 / 27.28` | `—`<br>`37.38 / 72.22 / 32.12` | `24.16 / 56.66`<br>`24.36 / 55.36` | `10.5k ir_t`: `74.5 / 84.7 / 59.0`<br>RGB Val: `31.09 / 65.98` *(bike `51.01`)* | *(T_sup overfit nguồn sau `7.5k`)* |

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

## 5. Các Quyết Định Thiết Kế Đã Chốt (`D1–D6`) cho Workflow Mới

- **D1 — Khóa chặt ngưỡng KD Stage 5:** Trong `configs/distillation.py`, giữ cố định **`ir_teacher.phase4 = (top_ratio=0.015, min_hm=0.35)`** giống hệt `phase3` (không mở lên `0.030 / 0.25`). Triệt tiêu tận gốc nguồn rác nền `87% bgFP` ở Stage 5.
- **D2 — Giữ bắt buộc `teacher_slow` trên `ir_real`:** Duy trì `ir_real_rgb_teacher_weights = (0.0, 0.0, 0.5, 0.4, 0.3)` để chống Confirmation Bias.
- **D3 — Nâng cấp `Privileged RGB KD` bằng Frozen `teacher_rgb_clean`:** Pretrain riêng theo `RGB Val`, đóng băng hoàn toàn tại `best_rgb_model.pth`, thay thế `teacher_slow` trên `saga (0, 0, 0.4, 0.3, 0.2)` & `ir_gan (0, 0.4, 0.3, 0.2, 0.1)`. Loại bỏ overfit nguồn sau `7.5k` và giữ **0 thêm lượt forward teacher/step**.
- **D4 — Tái thiết kế & kiểm chứng lại `Feature Consistency`:** Test Frozen `teacher_rgb_clean` với `FC = 0` trước (`E3a`), sau đó mới đối chứng trực tiếp với bản bật `FC` lấy feature từ chính Frozen `teacher_rgb_clean` qua **`1×1 Conv Projector`** phía `student` (`E3b / E4`).
- **D5 — Xem xét lại `min_lr_ratio = 0.25` & lịch `S1=2.0k / S4=2.5k`:** Đối chiếu thực nghiệm mở rộng cho thấy `min_lr_ratio = 0.25` (trên `58fd5fb` & `11k`) bền Stage 5 hơn `0.10` (`-2.07% / -2.45%` vs `-3.92% → -8.35%`) vì bước GT còn đủ LR kéo `student` khỏi drift; còn `StrongAug S1` giúp nâng `AP75` (`35.77`) & `AP_large` (`56.2–57.8`). Sẽ kiểm chứng kết hợp sau khi áp dụng `D1`.
- **D6 — Kiến trúc mục tiêu 3 vai trò độc lập (`Dual-Timescale Target EMA + Frozen Privileged RGB Oracle`):**
  1. `teacher_ir` (Fast EMA của `student`) → thích nghi đích trên `saga (S3–S5)`, `ir_gan`, `ir_real` *(ngưỡng Stage 5 khóa `1.5% / 0.35`)*.
  2. `teacher_slow` (Slow EMA của `student`) → mỏ neo thời gian chống Confirmation Bias trên `ir_real` (và `rgb`).
  3. `teacher_rgb_clean` (Frozen RGB Oracle) → chỉ chạy trên miền có ảnh RGB cặp đôi (`saga`, `ir_gan`) cho `Privileged RGB KD` & đối chứng `FC + 1×1 Conv Projector`, **không bao giờ suy luận trên `ir_real`**.

---

## 6. Cấu Hình Mặc Định Hiện Tại Trên Codebase (`feat/clean-rgb-oracle-kd`) & Cách Chạy

### 6.1. Bảng tham số default cố định trong code

Mọi tham số dưới đây đang là default trên nhánh `feat/clean-rgb-oracle-kd` trong [configs/training.py](../configs/training.py), [configs/distillation.py](../configs/distillation.py), [configs/gan_bridge.py](../configs/gan_bridge.py), [configs/loss.py](../configs/loss.py), [configs/data.py](../configs/data.py), đồng bộ sang [example_flir.py](../example_flir.py) và [flir_flsesim_bridge_feature_consistency_10k.ipynb](../notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb):

| Nhóm | Tham số | Default (`feat/clean-rgb-oracle-kd`) | Nhánh nền (`feat/privileged-rgb-kd`) | Ghi chú / Lý do chọn |
| :--- | :--- | :--- | :--- | :--- |
| **Lịch 12k** | `total_iters` | `12000` | `12000` | `S1/S2/S3/S4/S5 = 1.5k / 2.0k / 3.5k / 3.0k / 2.0k` |
| | `bridge_schedule.phase_fractions` | `(0.125, 0.29166, 0.58333, 0.83333, 1.0)` | `(0.125, 0.29166, 0.58333, 0.83333, 1.0)` | Mốc `1500 / 3500 / 7000 / 10000 / 12000`; `ema_start = 750` |
| **Ngưỡng KD (D1)** | `distill.ir_teacher.phase4` | **`(0.015, 0.35)`** | `(0.030, 0.25)` | Khóa cứng Stage 5 bằng `phase3` để triệt ảo giác nền `87% bgFP` |
| **Augmentation** | `aug.strong_aug` / `erasing` / `stage1_only` | `True` / **`False`** / `True` | `True` / `True` / `True` | Chống overfit RGB Stage 1, tắt `RandomErasing` để giữ sạch biên vật thể nhỏ |
| | Small-Patch MIC (`ir_real`) | `prob=0.8, patch=32, ratio=0.35` | `prob=0.8, patch=32, ratio=0.35` | Domain regularization chuẩn trên `ir_real` |
| **Batch & LR** | `batch_size` × `grad_accum_steps` | `4 × 1` | `4 × 1` | `accum=2` tốn `2.2×` thời gian và dao động mạnh trên COCO pretrained |
| | `base_lr` / `warmup_iters` / `cosine_start` | `0.004` / `1000` / `0.6` (`step 7200`) | `0.004` / `1000` / `0.6` | `backbone_lr_mult = 1.0` (`0.5` kìm `layer3–layer4` thích nghi sang IR) |
| | `min_lr_ratio` | **`0.25`** (sàn `0.001`) | `0.10` (sàn `0.0004`) | Khớp cả 2 mốc kỷ lục đỉnh (`39.17 AP` & `73.96 AP50`), giữ lực GT ở Stage 5 |
| **Clean RGB & FC** | `pretrained_rgb_teacher` / `key` | `None` / `"rgb_teacher"` | *(chưa có)* | Truyền `--pretrained-rgb-teacher weights/best_rgb_teacher.pth` để kích hoạt Frozen RGB Oracle |
| | `color_consistency_use_projector` | `False` | *(chưa có)* | Bật bằng `--fc-use-projector` (`1×1 Conv2d` `dirac_` cho `P3–P5`, bỏ khi inference) |

### 6.2. Lệnh chạy 3 bản thực nghiệm chuẩn trên GPU server (`feat/clean-rgb-oracle-kd`)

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

# Chọn 1 trong 3 bản:
#   R1 (NoFC):           RUN_NAME="exp_R1_clean_priv_nofc_12k"      EXTRA_FLAGS="--color-consistency-weight 0 --gan-feature-consistency-weight 0"
#   R2 (CleanFC-NoProj): RUN_NAME="exp_R2_clean_priv_fc_noproj_12k" EXTRA_FLAGS="--no-fc-use-projector"
#   R3 (CleanFC-Proj):   RUN_NAME="exp_R3_clean_priv_fc_proj_12k"   EXTRA_FLAGS="--fc-use-projector"
RUN_NAME="exp_R3_clean_priv_fc_proj_12k"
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
