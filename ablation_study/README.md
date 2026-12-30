# Intermediate Domain Ablation Study (`feat/spectral-intermediate-domain`)

> **Trang tổng quan (Index & Executive Summary)** cho toàn bộ nghiên cứu, thực nghiệm và bằng chứng về **miền trung gian (`RandomMono-SRD` & `F-LSeSim IR_GAN`)** trên FLIR Aligned (`FCOS ResNet50-FPN`, nền chuẩn 12k `c8ca984`).

---

## Mục lục tài liệu chi tiết

| File | Nội dung chính |
| :--- | :--- |
| **[01_bridge_ablation_e0_e5.md](01_bridge_ablation_e0_e5.md)** | Bảng COCO chính thức `E0–E5`, so sánh với miền cũ `CLAHE+Bézier`, đường học từng mốc `500` bước, audit `pseudo_label_eval.jsonl`, lệnh CLI & link Kaggle. |
| **[02_mechanism_and_antishock_proof.md](02_mechanism_and_antishock_proof.md)** | Bằng chứng cơ chế & chống sốc 4 tầng (Nhóm A — `bridge_diagnostics.py`): Bước 1 Nhận diện 4 miền, Bước 2 Ảnh/Phổ/Hình học bổ trợ, Bước 3 FPN `P3–P5` (Cosine/CKA/MMD²/PAD/UMAP), Bước 4 Sốc Gradient & Nhãn giả tại `1500 → 1501`. |
| **[03_randommono_srd_design_and_rejected.md](03_randommono_srd_design_and_rejected.md)** | Đặc tả pipeline 6 bước `RandomMono-SRD` (`04f759a`), kiểm chứng fix viền đen ảnh đêm (`FLIR_07748`), so sánh tính mới (`CLAHE+Bézier`, `SwitchMix`) và các hướng đã thử & bác bỏ. |

---

## 1. Tóm tắt Trạng thái Chứng minh

| Giả thuyết / Mục tiêu | Trạng thái | Kết luận cốt lõi | Chi tiết |
| :--- | :---: | :--- | :---: |
| **1. Nhảy thẳng `RGB → IR` gây cú sốc miền** | **ĐÃ CHỨNG MINH** | `E1` sập ngay `-12.07%` tại `@2k` (`FG_Frac 57%→39%`), COCO rơi về **`59.00 AP50`** (thua cả `E0` `66.27`); `cos` gradient tụt `6.5×` (`+0.069`), `23.3%` Head kéo ngược chiều. | [File 01](01_bridge_ablation_e0_e5.md) · [File 02](02_mechanism_and_antishock_proof.md) |
| **2. `RandomMono-SRD` độc lập có tác dụng mạnh** | **ĐÃ CHỨNG MINH** | `E2` (0 GAN, 0 tham số học) xóa sổ cú sập S2, vọt lên **`71.44 AP50 / 37.43 AP`** (**`+12.44 AP50`** trên `E1`); khớp 1D PSD sát IR nhất (`0.093`), giữ `95%` pha & `0.82` Small Edge IoU, `cos` gradient `+0.450` (`0%` xung đột). | [File 01](01_bridge_ablation_e0_e5.md) · [File 02](02_mechanism_and_antishock_proof.md) |
| **3. Cầu 2 nhịp `SRD + IR_GAN` bổ trợ & cộng hưởng** | **ĐÃ CHỐT THIẾT KẾ `E5_v2`** | • **`E5` cũ > `E2` (`SRD Only`):** `38.92 / 73.20` vs `37.43 / 71.44` (`+1.49 AP / +1.76 AP50`).<br>• **`E3` (`IR_GAN Only`) vượt cả `E4_ref` & `E5` cũ:** **`39.43 AP / 73.79 AP50 / 36.04 AP75`** (`-3.28%` trôi S5, `GT_Cov @12k = 91.1%`) vì `IR_GAN` là miền supervised sát `Real IR` nhất (`FID 32.5`) và không bị `MID` cướp bước ở S3–S5.<br>• **Bằng chứng điểm cắt `@4k`:** `E5` (`5:3:2:0`) **thắng cả `E2` & `E3` suốt Stage 2 (`@2k→@4k`, `+0.66% T_ir`, `+2.16% student`)**, tránh cú hẫng `student -1.85%` của `E3` khi nhảy thẳng `RGB → 50% IR_GAN`. | **[Quyết định `E5_v2`](01_bridge_ablation_e0_e5.md#4-quyết-định-thiết-kế-stage-2-only-srd--tập-trung-ir_gan-stage-35-e5_v2):** chỉ dùng `SRD` (`04f759a`) làm cầu chuyển chậm ở **Stage 2 (`5:3:2:0`)**, tắt sạch `SRD` từ Stage 3–5 để dồn 100% vào `IR_GAN` giống `E3`. |
| **4. `RandomMono-SRD` vượt miền cũ `CLAHE+Bézier`** | **ĐÃ CHỨNG MINH** | Trên cùng nền 12k `c8ca984`: `E5` (`38.92 / 73.20`, `stu 38.53 / 72.66`) vượt cả `E0_v1` (`38.66 / 72.51`) và `E0_new` (`38.74 / 73.09`, `stu 38.31 / 72.20`) của `CLAHE+Bézier`. | [File 01](01_bridge_ablation_e0_e5.md) · [File 03](03_randommono_srd_design_and_rejected.md) |
| **5. Sửa lỗi viền đen warp ảnh đêm (`04f759a`)** | **ĐÃ SỬA & XÁC MINH** | Khôi phục `MAD sigma` (`0.00097→0.00194`), giảm `-30%` nhiễu trời đêm (`std 0.0371→0.0259`), viền đen `0.0000` trên toàn bộ 12 cảnh ngày/đêm kiểm chứng. | [File 03](03_randommono_srd_design_and_rejected.md) |

---

## 2. Bảng Kết Quả Chốt (`FLIR IR Val` — Official COCO, 1,013 ảnh)

| Bản | Miền sử dụng | Đỉnh `T_ir` online | **`ir_teacher`** (`AP / AP50 / AP75`) | **`student`** (`AP / AP50`) | `AP_small` (`ir_t`) | `P / C / B` (`AP50`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`E0`** *(Stage-1 RGB)* | `RGB` only | `65.07` (`@500`) | — *(`@1500`: `34.4 / 67.3`)* | `33.87 / 66.27` | `20.45` | `69.6 / 77.3 / 51.9` |
| **`E1`** *(Direct Jump)* | `RGB → IR` *(0 cầu)* | `58.49` (`@12k`) | **`32.95 / 59.00 / 32.53`** | `32.86 / 58.38` | `20.66` | `57.7 / 71.8 / 47.5` |
| **`E2`** *(SRD Only)* | `RGB → SRD → IR` | `69.99` (`@5k`) | **`37.43 / 71.44 / 33.07`** | `37.28 / 71.01` | `22.74` | `72.2 / 82.4 / 59.7` |
| **`E3`** *(IR_GAN Only)* | `RGB → GAN → IR` | **`71.92`** (`@8.5k`) | **`39.43 / 73.79 / 36.04`** | **`38.72 / 72.77`** | **`25.79`** | `74.4 /` **`85.0 / 62.0`** |
| **`E4_ref`** *(Miền cũ)* | `RGB → CLAHE/Bézier + GAN → IR` | `71.20` (`E0_new`) | `38.74 / 73.09 /` **`35.77`** | `38.31 / 72.20` | `25.63` | `73.1 / 85.1 /` **`61.1`** |
| **`E5`** *(Full `SRD+GAN`)* | **`RGB → SRD + GAN → IR`** | **`71.43`** (`@8k`) | **`38.92 / 73.20`** `/ 35.03` | **`38.53 / 72.66`** | **`25.49`** | **`74.4`** `/ 84.8 / 60.3` |

---

## 3. Quyết định Kiến trúc Hiện tại & TODO

> **Quyết định chốt (Stage-2-Only `SRD` Bridge — chi tiết tại [File 01 §4](01_bridge_ablation_e0_e5.md#4-quyết-định-thiết-kế-stage-2-only-srd--tập-trung-ir_gan-stage-35-e5_v2)):**
> Đặt mặc định nhánh `E5_v2`: chỉ dùng `RandomMono-SRD` (`04f759a`) ở **Stage 2 (`5:3:2:0`)**, tắt sạch `SRD` ở **Stage 3–5 (`3:0:6:1 → 2:0:6:2 → 2:0:4:4`)** để tập trung toàn bộ vào `IR_GAN`; kèm **`min_lr_ratio = 0.25`** (sàn LR `0.001`) và **`strong_aug_erasing = False`** (giữ StrongAug Stage 1, bỏ RandomErasing).

- [x] **Thu kết quả `E3` (`IR_GAN Only`)** trên Kaggle → hoàn tất bảng `E0 / E1 / E2 / E3 / E4_ref / E5` (`E3` đạt kỷ lục `39.43 AP / 73.79 AP50 / 36.04 AP75`).
- [ ] **Chạy `E5_v2` (`10:0:0:0 → 5:3:2:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4`, `04f759a`, `min_lr_ratio=0.25`, `strong_aug_erasing=False`):** so trực tiếp với `E3` tại Stage 2 (`@2k→@3.5k`, khả năng chuyển miền êm) và COCO cuối (kiểm chứng vượt `39.43 / 73.79`).
- [ ] *(Tùy chọn cho paper)* Chạy ablation nội bộ `--no-srd-denoise` để tách riêng đóng góp của `MAD Wavelet Denoise`.
