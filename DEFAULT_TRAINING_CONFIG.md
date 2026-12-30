# Default Training Configuration Rationale (`feat/privileged-rgb-kd`, 12k ResNet50-FPN)

Tài liệu này ghi lại cấu hình mặc định cố định trên nhánh `feat/privileged-rgb-kd` cho bài toán **FLIR RGB → IR Unsupervised Domain Adaptive Object Detection (FCOS + ResNet50-FPN COCO pretrained)**, cùng toàn bộ cơ sở thực nghiệm giải thích vì sao chọn từng tham số.

---

## 1. Bảng cấu hình mặc định cố định

Mọi tham số dưới đây đã được đặt làm **default** trong codebase ([configs/training.py](configs/training.py), [configs/gan_bridge.py](configs/gan_bridge.py), [configs/data.py](configs/data.py)) và tự động đồng bộ sang CLI ([example_flir.py](example_flir.py)) cũng như Kaggle notebook ([flir_flsesim_bridge_feature_consistency_10k.ipynb](notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb)):

| Nhóm | Tham số | Giá trị mặc định | File nguồn |
| :--- | :--- | :--- | :--- |
| **Lịch train 12k** | `total_iters` | `12000` | `configs/training.py` |
| | `bridge_schedule.phase_fractions` | `(0.125, 0.29166, 0.58333, 0.83333, 1.0)` | `configs/gan_bridge.py` |
| | Độ dài 5 stage (`S1 / S2 / S3 / S4 / S5`) | **`1.5k / 2.0k / 3.5k / 3.0k / 2.0k`** | Mốc: `1500 / 3500 / 7000 / 10000 / 12000` |
| | `ema.start_steps` (auto) | `750` (`warmup_end // 2`) | `configs/training.py` |
| **Augmentation** | `aug.strong_aug` | **`True`** | `configs/data.py` |
| | `aug.strong_aug_erasing` | **`False`** *(bỏ RandomErasing trong Stage-1 StrongAug)* | `configs/data.py` |
| | `aug.strong_aug_stage1_only` | **`True`** *(Stage 2–5 tự về photometric nhẹ)* | `configs/data.py`, `trainer.py`, `training/data_flow.py` |
| | Small-Patch MIC (`ir_real`) | `prob=0.8, patch=32, ratio=0.35` | `configs/data.py` |
| **Batch & LR** | `loader.train.batch_size` × `grad_accum_steps` | **`4 × 1`** (eff. batch = `4`) | `configs/data.py`, `configs/training.py` |
| | `optimizer.base_lr` (auto) | **`0.004`** (`0.016 × 4 / 16`) | `configs/training.py` |
| | `optimizer.warmup_iters` (auto) | `1000` | `configs/training.py` |
| | `optimizer.cosine_decay_start_fraction` | `0.6` (`step = 7200`, đầu Stage 4) | `configs/training.py` |
| | `optimizer.min_lr_ratio` | **`0.25`** (sàn cuối = `0.001`) | `configs/training.py` |
| | `optimizer.backbone_lr_mult` | **`1.0`** (full LR cho `layer2–layer4`) | `configs/training.py`, `optimization.py` |

Các thành phần cốt lõi của `feat/privileged-rgb-kd` được giữ nguyên hoàn toàn:
- **Backbone & Head:** `fcos_resnet50_fpn`, `weights="DEFAULT"` (COCO pretrained), `trainable_backbone_layers=3`, `center_sampling_radius=1.5`, supervised `GIoU` box loss, `rgb_rfs_threshold=0.25`.
- **Bridge & KD:** F-LSeSim GAN bridge Stage-2-Only `SRD` (`10:0:0:0 → 5:3:2:0 → 3:0:6:1 → 2:0:6:2 → 2:0:4:4`), miền trung gian mặc định trên nhánh `feat/spectral-intermediate-domain` là **`RandomMono-SRD`** (`intermediate_domain="randommono_srd"`: `Dirichlet α=1.5 → MAD Haar SWT Denoise → Pre-FFT Gamma-DC + 1D RPSD 48 bin → Noise-Gated DDE 0.55`, đã fix viền đen warp `04f759a`, chọn lại được bản cũ `randommono_clahe_bezier` hoặc `saga` qua `--intermediate-domain`), P3–P5 Spatial Cosine Object Feature Consistency (`3×3` ROIAlign, `s0=112`), Privileged Cross-Domain RGB KD trên `intermediate` & `ir_gan`, Dual-Teacher KD trên `ir_real`, Class-Balanced KD (`min_share=0.15`, `min_hm_scales=(0.9, 1.0, 0.75)`).

---

## 2. Cơ sở thực nghiệm cho từng quyết định thiết kế

Ba mốc thực nghiệm đối chứng trực tiếp trên tập FLIR Aligned (đo COCO chính thức trên `ir_val`):

| Thực nghiệm | Stage 1 cuối (`IR Val`) | Đỉnh `ir_teacher` online | Độ trôi Stage 5 | COCO `ir_teacher` (`AP / AP50 / AP75`) | COCO `student` `AP50` | `AP_large` / `AP_small` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Bản 11k All-Time Best cũ** (`no-strong-aug`, `bb_mult=1.0`, `min_lr=0.25`, `1.5k/2k/2.5k/3k/2k`) | `0.5651` *(tụt từ `0.6221`)* | `0.7176` (@7500) | `-2.45%` (`0.7176 → 0.6931`) | **`39.17 / 73.71 / 35.73`** | `71.78` *(lệch `-1.93%`)* | `58.20 / 25.77` |
| **B. Thử nghiệm `accum=2` (`lr=0.008`, `StrongAug`)** | `0.6057` *(rớt `0.5330` ở @1000)* | — *(tốn gấp `2.2×` thời gian)* | — | — | — | — |
| **C. Bản 12k toàn bộ 5 stage `StrongAug` + `bb_mult=0.5` + `min_lr=0.1`** (`2k/2k/3.5k/2.5k/2k`) | **`0.6383`** (@1500) / `0.6296` (@2000) | `0.7085` (@9000) | **`-1.42%`** (`0.7085 → 0.6943`) | `38.10 / 72.41 / 33.43` | **`72.09`** *(lệch `-0.32%`)* | `54.33 / 25.72` |

Từ đối chiếu giữa **(A)**, **(B)** và **(C)**, 5 quyết định cố định sau được rút ra:

### 2.1. Chỉ bật `StrongAug` ở Stage 1 (`strong_aug=True, strong_aug_stage1_only=True`)
- **Tại sao bật ở Stage 1?**
  - Ở bản **(A)** (không `StrongAug`), Stage 1 bị overfit màu sắc nguồn RGB nặng: `step=500` đạt `0.6221` nhưng tụt mạnh xuống `0.5637` (`step=1000`) và kết thúc Stage 1 ở `0.5651`.
  - Khi bật `StrongAug` (`ColorJitter + RandomGrayscale + Blur + 3× RandomErasing`) ở **(C)**, Stage 1 **hoàn toàn hết overfit** và tăng vọt lên **`0.6383`** (`+7.32%` so với bản cũ!), cung cấp `rgb_teacher` và `ir_teacher` khởi đầu Stage 2 tốt hơn hẳn.
- **Tại sao TẮT hẳn từ Stage 2 trở đi?**
  - Ở bản **(C)** (chạy `StrongAug` suốt cả 5 stage), `AP_small` gần như không đổi (`25.77 → 25.72`), nhưng **`AP_large` rớt mạnh `-3.87%` (`58.20 → 54.33`)** và **`AP75` rớt `-2.30%` (`35.73 → 33.43`, riêng `AP75/person` rớt `-4.00%`)**.
  - Nguyên nhân: `3× RandomErasing` (thả 3 mảng nhiễu ngẫu nhiên tới 20% diện tích ảnh) + `GaussianBlur 5×5 (σ ≤ 2.0)` áp đè lên `intermediate` và `ir_gan` vừa làm mất độ sắc cạnh khi hồi quy box lớn (`AP_large`, `AP75`), vừa làm nhiễu trực tiếp tín hiệu **ROIAlign `3×3` Feature Consistency** (`student` nhìn mảng nhiễu nhưng bị ép khớp đặc trưng với `T_rgb` nhìn ảnh sạch).
  - Sang Stage 2–5, pipeline đã có đủ domain regularization (`RandomMono/CLAHE/Bézier`, `F-LSeSim GAN`, `Small-Patch MIC 32×32 35%`), nên tự động quay về photometric nhẹ chuẩn (`blur 3×3 p=0.25, brightness/contrast ±20%`) cho phép giữ trọn lợi ích Stage 1 mà vẫn bảo toàn `AP_large`, `AP75` và Feature Consistency — đồng thời tăng tốc Stage 2–5 thêm ~10–15%.

### 2.2. Hạ sàn LR cuối `min_lr_ratio = 0.1` (thay cho `0.25`)
- Ở bản **(A)** (`min_lr_ratio = 0.25`), LR cuối Stage 5 vẫn dừng cao ở `0.001`. Vì Stage 5 có 40% bước là pseudo-label `ir_real` có nhiễu, bước nhảy SGD vẫn lớn nên `ir_teacher` trôi tụt `-2.45%` (`0.7176 → 0.6931`) và `student` tụt sau `ir_teacher` tới `-1.93%` (`71.78` vs `73.71`).
- Ở bản **(C)** (`min_lr_ratio = 0.1`, sàn cuối `0.0004`), độ trôi Stage 5 giảm gần một nửa (`-1.42%`), khoảng cách `student ↔ ir_teacher` thu hẹp gấp 6 lần (chỉ còn `-0.32%`), và **`student` COCO AP50 đạt `72.09%` — vượt kỷ lục cũ (`71.78%`)**.

### 2.3. Giữ `backbone_lr_mult = 1.0` (không giảm xuống `0.5`)
- Ở bản **(C)** (`backbone_lr_mult = 0.5`), thân ResNet50 (`layer2–layer4`) chỉ được cập nhật ở `0.002 → 0.0002` trong toàn bộ Stage 2–5.
- Hậu quả đo được trực tiếp: trong Stage 3 (3.5k bước) `ir_teacher` chỉ nhích chậm `+1.35%` (so với `+2.5%` của bản cũ), và kết quả cuối cho thấy **`ir_teacher` (`38.10 AP`) gần như dính sát `rgb_teacher` (`37.98 AP`, chỉ hơn `+0.12%`)** — chứng tỏ `layer3–layer4` (quyết định `AP_large`/`AP_medium`) chưa đủ LR để thích nghi hết sang miền nhiệt IR.
- Giữ `backbone_lr_mult = 1.0` khôi phục toàn bộ khả năng thích nghi miền ở Stage 2–4; phần chống sập Stage 5 đã được giải quyết độc lập bằng `min_lr_ratio = 0.1`. Tham số `--backbone-lr-mult` vẫn được giữ lại làm tùy chọn nếu sau này mở khóa thêm `layer1` / `conv1` (`--trainable_backbone_layers 4` hoặc `5`).

### 2.4. Lịch 12k với phân bổ `1.5k / 2.0k / 3.5k / 3.0k / 2.0k`
- **Stage 1 = `1.5k` (mốc `1500`, `ema_start = 750`):** Thực nghiệm **(C)** cho thấy dưới `StrongAug`, `IR Val` ở Stage 1 đạt đỉnh ngay tại **`step=1500` (`0.6383`)**, sang `step=2000` đã bắt đầu giảm nhẹ về `0.6296`. Dừng Stage 1 ở `1500` vừa khớp đúng đỉnh, vừa không lãng phí 500 bước thuần RGB.
- **Stage 3 = `3.5k` (`+1.0k` so với 11k):** Mở rộng giai đoạn thích nghi hỗn hợp mạnh nhất (`3:3:3:1`), tăng thêm 1.000 bước xây dựng cầu đặc trưng giữa 4 miền.
- **Stage 4 = `3.0k` (giữ trọn độ dài của bản 11k):** Stage 4 (`2:2:4:2`) kết hợp Cosine LR Decay (bắt đầu tại `step = 7200`, ngay đầu Stage 4) là nơi `ir_teacher` tạo đỉnh cao nhất — không nên cắt xuống `2.5k`.
- **Stage 2 = `2.0k`, Stage 5 = `2.0k`:** Giữ nguyên nhịp chuyển tiếp và tinh chỉnh IR cuối đã kiểm chứng ổn định.

### 2.5. Giữ `grad_accum_steps = 1` (`batch_size = 4`, `base_lr = 0.004`)
- Với ResNet50-FPN COCO pretrained (`FrozenBatchNorm2d`), `grad_accum_steps = 2` làm tổng thời gian chạy tăng gấp `~2.2×` (mỗi step xử lý 2 micro-batch đầy đủ qua GAN + 2 Teacher + Feature Consistency) và khi tự scale tuyến tính lên `lr = 0.008` gây dao động mạnh trên weight COCO ở `step=1000` (`0.6335 → 0.5330`).
- Giữ mặc định `grad_accum_steps = 1` đảm bảo tốc độ huấn luyện gọn (phù hợp cả GPU server lẫn giới hạn 12h của Kaggle) trong khi vẫn giữ sẵn cờ `--grad-accum-steps` cho các backbone khởi tạo từ ImageNet (như VGG16-BN) hoặc các bài toán cần batch hiệu dụng lớn.

---

## 3. Cách chạy chuẩn với cấu hình mặc định

### 3.1. Chạy trên server GPU (không cần truyền thêm cờ nâng cấp nào)

```bash
DATA=/home/intern/D3T/data/align
GAN="$PWD/latest_net_G_A.pth"
OUT="$PWD/outputs/priv_rgb_r50_12k_default"
mkdir -p "$OUT"

nohup bash -c '
  set -e
  python example_flir.py \
    --data_root "'"$DATA"'" \
    --output_dir "'"$OUT"'" \
    --workflow gan_bridge \
    --gan-weights "'"$GAN"'"

  for ckpt in best_ir_teacher.pth best_model.pth; do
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
' > "$OUT/nohup.log" 2>&1 &

echo "PID=$! | Log: $OUT/nohup.log"
tail -f "$OUT/nohup.log"
```

Dòng log khởi tạo chuẩn sẽ in:
```text
total_iters=12000 batch=4x1 lr=0.004 backbone_lr_mult=1 trainable_layers=3 strong_aug=True(erasing=False,stage1_only=True)
```

### 3.2. Chạy trên Kaggle Notebook
Upload trực tiếp [notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb](notebooks/flir_flsesim_bridge_feature_consistency_10k.ipynb), gắn 2 dataset FLIR & F-LSeSim, bật GPU + Internet và nhấn **Run All** — toàn bộ `SETTINGS` đã khớp 100% cấu hình mặc định trên.

### 3.3. Cách tắt/ghi đè từng tham số khi cần ablation
- Chọn lại miền trung gian cũ `RandomMono + CLAHE + Bézier`: `--intermediate-domain randommono_clahe_bezier`
- Ablation tắt riêng bước lọc nhiễu `MAD Wavelet` trong `RandomMono-SRD`: `--no-srd-denoise`
- Tắt `StrongAug` hoàn toàn: `--no-strong-aug`
- Bật `StrongAug` cả 5 stage: `--strong-aug-all-stages`
- Tắt riêng `RandomErasing` trong `StrongAug`: `--no-strong-aug-erasing`
- Đổi sàn cosine LR về cũ: `--min-lr-ratio 0.25`
- Bật differential LR cho backbone (ví dụ khi mở khóa `layer1`): `--trainable_backbone_layers 4 --backbone-lr-mult 0.25`
- Bật gradient accumulation: `--grad-accum-steps 2` (kèm `--lr 0.004` nếu muốn giữ nguyên trần LR cho ResNet50 COCO).
