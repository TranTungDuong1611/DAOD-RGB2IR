# 01. Intermediate Domain Ablation Results (`E0 – E5`) & Training Dynamics

> Chi tiết thực nghiệm đối chứng Nhóm B trên nền chuẩn 12k `c8ca984` (`FCOS ResNet50-FPN`, `weights="DEFAULT"`, `trainable_layers=3`, tập train disjoint FLIR, `seed=42`, `batch=4×1`, `lr=0.004 → 0.0004`, `StrongAug Stage-1 only`, lịch 5 stage `1.5k / 2.0k / 3.5k / 3.0k / 2.0k`).
> Quay lại tổng quan: [README.md](README.md).

---

## 1. Thiết kế 5 Cấu hình Đối chứng

| Bản | Miền sử dụng | Tỷ lệ 5 Stage (`RGB : MID : IR_GAN : IR_real`) | Tinh chỉnh công bằng (chỉ đổi trong `SETTINGS`) |
| :--- | :--- | :--- | :--- |
| **`E0`** | `RGB` only *(Stage 1)* | `10:0:0:0` *(mốc 0 → 1.5k)* | Điểm sàn chưa adapt miền IR. |
| **`E1`** | `RGB → IR_real` *(0 cầu)* | `10:0:0:0 → 8:0:0:2 → 6:0:0:4 → 5:0:0:5 → 4:0:0:6` | Tăng dần `IR_real` êm từ `20%` (không dìm `E1`) + bật `bridge_ir_real_rgb_weights=(0, 0.5, 0.5, 0.4, 0.3)` ngay từ S2; tự động tắt SRD, GAN, FC. |
| **`E2`** | `RGB → SRD → IR_real` *(0 GAN)* | `10:0:0:0 → 5:5:0:0 → 3:6:0:1 → 2:6:0:2 → 2:4:0:4` | Giữ nguyên % `RGB` & % `IR_real` của `E5`; đối xứng 100% với `E3` ở S2 (`saga_teachers=('none','ir','ir','ir','ir')`, `teacher_alphas=(1,0,0,0,0)`, `inter_priv=(0,0.4,0.4,0.3,0.2)`). |
| **`E3`** | `RGB → IR_GAN → IR_real` *(0 SRD)* | `10:0:0:0 → 5:0:5:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4` | Giữ nguyên % `RGB` & % `IR_real` của `E5`; `IR_GAN` làm nóng `T_ir` từ S2 (Priv RGB KD `0.4`, FC `0.25`). |
| **`E4_ref`** | `RGB → CLAHE/Bézier + GAN → IR` | `10:0:0:0 → 5:3:2:0 → 3:3:3:1 → 2:2:4:2 → 2:1:3:4` | 2 bản đối chứng `E0_v1` & `E0_new` chạy trên đúng cùng nền 12k `c8ca984` của nhánh `feat/privileged-rgb-kd`. |
| **`E5`** | `RGB → SRD + GAN → IR` *(Full cũ)* | `10:0:0:0 → 5:3:2:0 → 3:3:3:1 → 2:2:4:2 → 2:1:3:4` | Mặc định cũ của nhánh (run `1c2cee5` trước fix viền đen). |
| **`E5_v2`** | `RGB → SRD (S2) → IR_GAN (S3–S5) → IR` | `10:0:0:0 → 5:3:2:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4` | **Mặc định mới của nhánh (`04f759a`):** Stage-2-Only `SRD`, tắt sạch `SRD` từ S3–S5 giống `E3`; **`min_lr_ratio=0.25`** (sàn `0.001`), **`strong_aug_erasing=False`** (giữ StrongAug S1 bỏ RandomErasing), bật `eval_pseudo_labels`. |

---

## 2. Bảng Kết Quả COCO Chính Thức (`FLIR IR Val`, 1,013 ảnh)

| Bản chạy | Checkpoint tốt nhất | Đỉnh online `T_ir` (`step`) | Cuối `12k` *(độ trôi)* | **`ir_teacher`** (`AP / AP50 / AP75`) | **`rgb_teacher`** (`AP / AP50`) | **`student`** (`AP / AP50`) | `AP_S / M / L` (`ir_t`) | `person / car / bike` (`AP50`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** *(S1 RGB)* | `E1 best_model` (`@500`) | `65.07` (`@500`) | — | — | — | `33.87 / 66.27` | `20.45 / 41.04 / 52.18` | `69.60 / 77.32 / 51.88` |
| **`E1`** *(Direct Jump)* | `best_ir` (`@12k`) | **`58.49`** (`12.0k`) | `58.49` *(sập ngay @2k)* | **`32.95 / 59.00 / 32.53`** | `32.92 / 58.67` | `32.86 / 58.38` | `20.66 / 42.21 / 46.82` | `57.65 / 71.83 / 47.53` |
| **`E2`** *(SRD Only)* | `best_ir` (`@5k`) | **`69.99`** (`5.0k`) | `60.60` (`-9.39%`) | **`37.43 / 71.44 / 33.07`** | `37.36 / 71.43` | `37.28 / 71.01` | `22.74 / 44.83 / 56.64` | `72.20 / 82.44 / 59.68` |
| **`E3`** *(IR_GAN Only)* | `best_ir` (`@8.5k`)<br>`best_model` (`@9.0k`) | **`71.92`** (`8.5k`) | **`68.64`** (**`-3.28%`**) | **`39.43 / 73.79 / 36.04`**<br>`39.42 / 73.52 /` **`36.29`** | **`39.30 / 73.68`**<br>**`39.46 / 73.80`** | `38.57 / 72.42`<br>**`38.72 / 72.77`** | **`25.79 / 46.54`** `/ 56.53`<br>**`25.97`** `/ 46.32 / 56.33` | `74.38 /` **`84.97 / 62.03`**<br>**`74.63`** `/ 84.76 / 61.17` |
| **`E4_ref` (`E0_v1`)** | `best_ir` (`@8k`) | `70.92` (`8.0k`) | `64.18` (`-6.74%`) | `38.66 / 72.51 / 35.37` | — | `37.69 / 71.96` | `25.85 / 45.44 / 52.67` | `73.90 / 85.00 / 58.60` |
| **`E4_ref` (`E0_new`)** | `best_ir` (`@6k`) | `71.20` (`6.0k`) | `67.06` (`-4.14%`) | `38.74 / 73.09 /` **`35.77`** | `38.64 / 72.92` | `38.31 / 72.20` | `25.63 / 45.23 / 56.20` | `73.10 / 85.10 /` **`61.10`** |
| **`E5`** *(Full `SRD+GAN`)* | `best_ir` (`@8k`)<br>`best_model` (`@7.5k`) | **`71.43`** (`8.0k`) | `67.23` (`-4.20%`) | **`38.92 / 73.20`** `/ 35.03`<br>`38.81 / 73.01 / 35.07` | **`38.89 / 73.10`**<br>`38.75 / 72.73` | `37.81 / 70.88`<br>**`38.53 / 72.66`** | `25.49 /` **`45.66 / 57.25`**<br>`25.32 / 45.46 / 57.87` | **`74.44`** `/ 84.84 / 60.31`<br>`74.36 / 84.78 / 59.87` |

---

## 3. Đường học Online (`mAP@0.5` VOC11) & Audit Nhãn Giả (`pseudo_label_eval.jsonl`)

### 3.1. Quỹ đạo Validation từng mốc 500 bước (`T_ir / Student IR`)

| Step | Stage | `E1` (Direct Jump) | `E2` (SRD Only) | `E3` (IR_GAN Only) | `E5` (Full SRD+GAN cũ) | Nhận xét diễn biến |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `500` | S1 | `— / 65.07` | `— / 64.30` | `— / 64.99` | `— / 65.17` | Stage 1 RGB giống hệt nhau. |
| `1000` | S1 | `— / 57.37` | `— / 57.54` | `— / 51.80` | `— / 51.88` | Điểm cuối warmup LR. |
| `1500` | S1 end | `— / 61.29` | `— / 60.26` | `— / 61.24` | `— / 60.06` | Khởi điểm trước Stage 2 ngang nhau. |
| **`2000`** | **S2 mở** | **`51.17 / 49.22`** | `66.68 / 65.02` | `66.78 / 66.04` | **`67.22`** `/ 64.99` | **`E1` SẬP `-12.07%`**; **`E5` dẫn đầu ngay bước mở S2 (`+0.44%` trên `E3`)**. |
| `2500` | S2 | `52.38 / 51.67` | `66.83 / 65.30` | `68.06 / 64.26` | `67.57 / 66.38` | `E5` student êm hơn `E3` (`66.38` vs `64.26`, `+2.12%`). |
| `3000` | S2 | `53.86 / 51.43` | `67.32 / 65.29` | `67.52 / 64.19` | **`68.18 / 66.35`** | **`E5` vượt `E3` `+0.66%` (`T_ir`) và `+2.16%` (`student`)**. |
| `3500` | S2 end | `55.31 / 53.40` | `67.07 / 64.37` | `67.36 / 65.66` | **`67.90`** `/ 65.56` | Kết thúc cầu đệm S2: **`E5` vẫn dẫn `E3` `+0.54%`**. |
| `4000` | S3 mở | `55.77 / 54.87` | `68.30 / 67.55` | `68.40 / 67.79` | **`68.93`** `/ 66.85` | Mở `10% IR_real`: **`E5` vẫn dẫn `E3` `+0.53%`**. |
| `5000` | S3 | `57.58 / 53.89` | **`69.99`** `/ 69.48` | **`70.04 / 69.64`** | `69.16 / 68.91` | **Điểm ngoặt:** `E3` (60% `IR_GAN`) bắt đầu vượt `E5` (chỉ 30% `IR_GAN`, còn giữ 30% `SRD` cũ). |
| `6000` | S3 | `57.42 / 56.21` | `68.89 / 65.37` | **`70.30 / 68.93`** | `70.28 / 68.15` | `E2` bắt đầu tụt; `E3` & `E5` bám sát. |
| `7000` | S3 end | `57.55 / 53.89` | `66.55 / 60.47` | **`71.01 / 70.57`** | `70.99 / 70.18` | `E3` & `E5` gần như hòa (`71.01` vs `70.99`). |
| `8000` | S4 | `57.74 / 57.82` | `64.46 / 62.49` | **`71.62`** `/ 68.97` | **`71.43`** `/ 69.39` | `E5` đạt đỉnh `@8k` (`71.43`), `E3` tiếp tục leo. |
| `8500` | S4 | `55.97 / 54.81` | `63.32 / 61.04` | **`71.92 / 70.46`** | `71.14 / 70.02` | **`E3` lập kỷ lục đỉnh `71.92` (`39.43 AP / 73.79 AP50 / 36.04 AP75`)**. |
| `9000` | S4 | `58.14 / 54.35` | `62.56 / 60.69` | **`71.71 / 71.07`** | `70.59 / 69.05` | `E3` `student` lập kỷ lục `71.07` (`38.72 AP / 72.77 AP50`). |
| `10000` | S4 end | `58.34 / 57.32` | `61.21 / 60.48` | **`70.75 / 70.07`** | `69.52 / 68.98` | `E3` giữ vững trên `70.7%`. |
| `12000` | S5 end | `58.49 / 58.26` | `60.60 / 59.07` | **`68.64 / 67.69`** | `67.23 / 66.48` | **`E3` bền S5 nhất (`-3.28%` vs `E5 -4.20%`, `E2 -9.39%`)**. |

### 3.2. Audit Nhãn Giả (`pseudo_label_eval.jsonl` — `ir_teacher`, 256 ảnh cố định & 1,013 ảnh cuối)

| Mốc bước | `E1`: `FG_Frac / ValidFr / GTCov / Q_MAE` | `E2`: `FG_Frac / ValidFr / GTCov / Q_MAE` | **`E3`**: `FG_Frac / ValidFr / GTCov / Q_MAE` | Nhận xét |
| :---: | :---: | :---: | :---: | :--- |
| **`1501`** *(khởi điểm)* | `0.570 / 0.544 / 0.672 / 0.096` | `0.571 / 0.544 / 0.663 / 0.098` | `0.571 / 0.544 / 0.664 / 0.096` | Trùng khít 100%. |
| **`2000`** *(sau 500 bước S2)* | **`0.393 / 0.382 / 0.558`** `/ 0.088` | `0.547 / 0.520 / 0.680 / 0.090` | `0.545 / 0.522 / 0.678 /` **`0.087`** | Cả `E2` & `E3` chặn đứng cú sập của `E1` (`+15% FG_Frac`, `+12% GTCov`). |
| **`3500`** *(cuối S2)* | `0.417 / 0.408 / 0.582 / 0.148` | `0.549 / 0.523 / 0.696 / 0.088` | **`0.558 / 0.535 / 0.697 / 0.084`** | `E3` nhỉnh nhẹ `E2` ở cuối S2 (`BoxIoU 0.796` vs `0.787`). |
| **`4000`** *(mở S3)* | `0.196 / 0.190 / 0.741 / 0.160` | `0.265 / 0.248 /` **`0.875`** `/ 0.093` | `0.265 / 0.249 / 0.872 / 0.092` | `E2` & `E3` ngang ngửa đầu S3 (`87.5%` vs `87.2%` GT Cov). |
| **`8000`** *(S4)* | `0.207 / 0.200 / 0.757 / 0.173` | `0.238 / 0.228 / 0.830 / 0.082` | **`0.263 / 0.249 / 0.863 / 0.086`** | `E2` tụt `GTCov` còn `83.0%`, `E3` giữ nguyên `86.3%` & `FG_Frac 26.3%`! |
| **`12000`** *(full 1,013)* | `0.115 / 0.110 / 0.810 / 0.181` | `0.116 / 0.111 / 0.819 / 0.089` | **`0.137 / 0.129 / 0.911 / 0.086`** | **`E3` giữ `GT_Cov = 91.1%` (+9.2% trên `E2`, +10.1% trên `E1`)!** |

---

## 4. Quyết định Thiết kế: Stage-2-Only `SRD` + Tập trung `IR_GAN` Stage 3–5 (`E5_v2`)

### 4.1. Chẩn đoán vì sao `E3` (`IR_GAN Only`) đạt AP cao nhất (`39.43 / 73.79`)
1. **`IR_GAN` là miền supervised sát `Real IR` nhất:** giữ 100% nhãn GT chuẩn từ RGB trong khi khoảng cách phân bố tới `Real IR` nhỏ nhất (`FID 32.5`, `EMD 0.040`, FPN `MMD² 0.003`), đồng thời tự nó đã chặn được cú sập nặng (`cos = +0.330`, `0%` xung đột).
2. **Giữ `MID` sang Stage 3–5 tự cướp bước của `IR_GAN`:** ở cả `E4_ref` (`CLAHE+Bézier`) lẫn `E5` cũ (`SRD`), duy trì `30% → 20% → 10%` `MID` xuyên suốt S3–S5 đã cắt ~43% ngân sách `IR_GAN` (`5,700 → 3,250` bước) và cộng thêm `FC = 0.50` nặng gấp đôi `IR_GAN` (`0.25`) đúng giai đoạn hội tụ nhiệt cuối → cả hai bản đều thua `E3` (`38.74` & `38.92` vs `39.43 AP`).
3. **Bằng chứng bổ trợ nằm gọn trong Stage 2 (`@2000 → @4000`):** nhảy thẳng `100% RGB → 50% IR_GAN` ở `E3` vẫn tạo ra cú hẫng nhẹ trên `student` ở giữa Stage 2 (`66.04 → 64.26 → 64.19`, giảm `-1.85%`). Ngược lại, `5:3:2:0` (`30% SRD + 20% IR_GAN`) giúp `student` leo mượt (`64.99 → 66.38 → 66.35`, **hơn `E3` `+2.16%`** tại `@3000`) và dẫn đầu cả `E2` lẫn `E3` trên `T_ir` ở mọi mốc `@2k → @4k` (`+0.44% → +0.66%`).

### 4.2. Quyết định kiến trúc (`ADR` — Architecture Decision Record)
- **Định vị lại vai trò từng miền theo đúng bản chất cầu 2 nhịp:**
  - **`RandomMono-SRD` (`04f759a`):** **chỉ dùng ở Stage 2 (`1501 → 3500`)** với tỷ lệ `5:3:2:0` làm bước đệm chuyển miền chậm (bảo toàn hình học/phổ, tránh hẫng `student` khi rời `RGB`, đồng thời cho `20% IR_GAN` làm nóng `ir_teacher`).
  - **`F-LSeSim IR_GAN`:** **tập trung toàn bộ ngân sách supervised từ Stage 3 đến Stage 5** (`3:0:6:1 → 2:0:6:2 → 2:0:4:4`, tăng tổng số bước `IR_GAN` từ `3,250 → 5,100`; nhánh `FC=0.50` của `SRD` tự không chạy từ bước `3501`, còn `FC=0.25` trên `IR_GAN` vẫn giữ nguyên).
  - **Tinh chỉnh ổn định LR & StrongAug (đã đặt làm default trên nhánh):** `min_lr_ratio = 0.25` (sàn cosine LR = `0.001` thay vì `0.0004`) và `strong_aug_erasing = False` (giữ `ColorJitter + RandomGrayscale + Blur` ở Stage 1, bỏ `3× RandomErasing`).
- **Thí nghiệm đối chứng A/B chuẩn mực (`E5_v2` vs `E3`):**
  - Stage 1 (`10:0:0:0`) và Stage 3–5 (`3:0:6:1 → 2:0:6:2 → 2:0:4:4`) **giống hệt `E3` 100%** — **chỉ khác duy nhất Stage 2** (`5:3:2:0` vs `5:0:5:0`).
  - **2 tầng tiêu chí nghiệm thu:**
    1. **Kiểm chứng Stage 2 (`@2000, @2500, @3000, @3500`):** so trực tiếp `T_ir`, `student`, và `pseudo_label_eval.jsonl` (`FG_Frac / ValidFr / GT_Cov / Q_MAE`) giữa `E5_v2` và `E3` để chứng minh chuyển miền chậm qua `SRD` hiệu quả hơn nhảy thẳng sang `IR_GAN`.
    2. **Kiểm chứng cuối run (COCO chính thức trên 1,013 ảnh):** kiểm tra xem nền Stage 2 mượt hơn có đẩy đỉnh vượt kỷ lục **`39.43 AP / 73.79 AP50`** của `E3` không. *(Quy tắc chốt: nếu vượt → chọn `E5_v2` làm cấu hình chính; nếu không vượt → chốt `E3` làm phương pháp chính tối giản và giữ `E2`/`E5_v2` làm phân tích ablation cho paper.)*

---

## 5. Lệnh CLI Tái Lập & Link Kaggle Notebooks

```bash
# E5_v2 — Mặc định mới của nhánh (Stage-2-Only SRD 04f759a + min_lr_ratio=0.25 + no erasing)
python example_flir.py --data_root "$DATA" --output_dir "$OUT/e5_v2" \
  --workflow gan_bridge --gan-weights "$GAN" --eval-pseudo-labels

# E5 — Cấu hình cũ (1c2cee5)
python example_flir.py --data_root "$DATA" --output_dir "$OUT/e5" \
  --workflow gan_bridge --gan-weights "$GAN" \
  --bridge-ratios "10:0:0:0,5:3:2:0,3:3:3:1,2:2:4:2,2:1:3:4" \
  --min-lr-ratio 0.1 --strong-aug-erasing

# E1 — Direct Jump RGB -> IR_real (không miền trung gian)
python example_flir.py --data_root "$DATA" --output_dir "$OUT/e1" \
  --workflow gan_bridge --gan-weights "$GAN" --eval-pseudo-labels \
  --bridge-ratios "10:0:0:0,8:0:0:2,6:0:0:4,5:0:0:5,4:0:0:6" \
  --bridge-ir-real-rgb-weights 0.0 0.5 0.5 0.4 0.3

# E2 — RandomMono-SRD Only (không GAN)
python example_flir.py --data_root "$DATA" --output_dir "$OUT/e2" \
  --workflow gan_bridge --gan-weights "$GAN" --eval-pseudo-labels \
  --bridge-ratios "10:0:0:0,5:5:0:0,3:6:0:1,2:6:0:2,2:4:0:4" \
  --bridge-saga-teachers none ir ir ir ir \
  --bridge-saga-teacher-alphas 1.0 0.0 0.0 0.0 0.0 \
  --bridge-inter-privileged-rgb-weights 0.0 0.4 0.4 0.3 0.2

# E3 — F-LSeSim IR_GAN Only (không SRD)
python example_flir.py --data_root "$DATA" --output_dir "$OUT/e3" \
  --workflow gan_bridge --gan-weights "$GAN" --eval-pseudo-labels \
  --bridge-ratios "10:0:0:0,5:0:5:0,3:0:6:1,2:0:6:2,2:0:4:4"
```

- **E1 (COMPLETE):** `phamduccuong05/flir-ablation-e1-direct-jump-rgb-to-ir-12k`
- **E2 (COMPLETE):** `phamduccuong05/flir-ablation-e2-randommono-srd-only-12k`
- **E3 (COMPLETE):** `phamduccuong05/flir-ablation-e3-flsesim-ir-gan-only-12k`
- **E5 (COMPLETE, `1c2cee5`):** `phamduccuong05/flir-f-lsesim-bridge-randommono-srd-12k`
- **E5_v2 (READY / UPLOADED):** `phamduccuong05/flir-ablation-e5-v2-stage-2-only-srd-12k` *(id=`156267776`, Quick Save, GPU T4 + Internet ON, shared Editor: `giaphphm`, `phmcnghihi`, `cngphm281205`)*
