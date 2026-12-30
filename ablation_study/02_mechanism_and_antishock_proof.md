# 02. 4-Step Mechanism & Anti-Shock Proof (Group A — `bridge_diagnostics.py`)

> Thực nghiệm cơ chế trọn bộ 4 bước trên toàn bộ **1,013 cảnh `FLIR align_validation`** (cặp `RGB–IR` căn chỉnh), dùng **`RandomMono-SRD` bản đã fix viền đen (`04f759a`)**, so sánh trực tiếp **TRƯỚC (`stage1_rgb_1500.pth`)** và **SAU (`best_ir_teacher.pth` từ `E5`)**.
> Code nguồn: [bridge_diagnostics.py](../bridge_diagnostics.py) · Notebook Kaggle (70 file output): `phamduccuong05/flir-intermediate-bridge-proof-anti-shock-suite` · Quay lại tổng quan: [README.md](README.md).

---

## 1. Bước 1 — Nhận diện 4 Miền & Kiểm định Không Quên Miền Nguồn

- **Trước cầu (`stage1_rgb_1500.pth`):**
  - `RGB`: **`62.2 AP50`** (`29.6 AP`) → `RandomMono-SRD`: **`58.9 AP50`** *(giữ ~95% hiệu năng RGB để kế thừa GT chuẩn)* → `F-LSeSim IR_GAN`: **`57.7 AP50`** → `Real IR`: **`67.3 AP50`** (`34.4 AP`).
  - *Lưu ý đặc thù dữ liệu FLIR Aligned:* GT gốc vẽ trên `IR` và ảnh đêm `RGB` bị tối/warp mất ~25–30% viền đen nên điểm thô trên `Real IR` nhỉnh hơn `RGB`; tuy nhiên trên các cảnh ban ngày đông người/xe (`FLIR_09084`, `09085`, `09086`, `09071`, `09095`, `09924`), `@1500` trên `Real IR` bỏ sót tới `4–6` vật thể/ảnh trong khi `SRD` và `IR_GAN` bắt gần hết (`MISS = 0–2`).
- **Sau khi học qua cầu (`best_ir_teacher.pth` 12k):**
  - **`Real IR` tăng `+5.9 AP50 / +4.5 AP` (`67.3 → 73.2` / `34.4 → 38.9`)**.
  - Đồng thời **`RGB` (`62.2 → 63.9`), `SRD` (`58.9 → 61.4`), `IR_GAN` (`57.7 → 60.8`) đều tăng theo** → chứng minh không hề bị *catastrophic forgetting*.

---

## 2. Bước 2 — Bằng chứng Không gian Ảnh, Phổ Tần Số & Tính Bổ Trợ (`n = 1,013`)

### 2.1. Ma trận khoảng cách phân bố `4×4` (`↓` càng nhỏ càng gần)

| Thước đo | `RGB ↔ IR` (Nhảy thẳng) | `SRD ↔ IR` | `IR_GAN ↔ IR` | Nhịp 1 (`RGB↔SRD`) | Nhịp 2 (`SRD↔GAN`) | Nhịp 3 (`GAN↔IR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50 FID** | **`104.5`** | **`55.0`** | **`32.5`** | `48.2` | `43.9` | `32.5` |
| **Intensity EMD (Full)** | **`0.127`** | **`0.074`** | **`0.040`** | `0.054` | `0.097` | `0.040` |
| **1D Radial PSD L1** | `0.330` | **`0.093`** | `0.230` | `0.369` | `0.280` | `0.230` |

- **Cầu đơn điệu hoàn hảo:** `FID` giảm tuyến tính **`104.5 → 55.0 → 32.5 → 0`**; `EMD` giảm đều **`0.127 → 0.074 → 0.040 → 0`**.
- **Ưu thế miền tần số của `SRD`:** `1D Radial PSD L1` tới `Real IR` giảm **`3.5×`** xuống **`0.093`** và đường phổ mượt xuyên suốt; trong khi `IR_GAN` vẫn cách `0.230` và xuất hiện spike tần số cao giả (checkerboard artifact) tại `r ≈ 1.0`.

### 2.2. Độ trung thực hình học so với `RGB` gốc tại GT box (`↑` càng cao càng tốt)

| Chỉ số hình học | `RandomMono-SRD` | `F-LSeSim IR_GAN` | `Real IR` | Ý nghĩa chứng minh tính bổ trợ |
| :--- | :---: | :---: | :---: | :--- |
| **Fourier Phase Preservation** | **`0.95`** | `0.47` | `0.00` | `SRD` gần như bảo toàn tuyệt đối hình học (`95%` pha), GAN làm lệch >50% pha. |
| **Edge Orientation (All GT)** | **`0.93`** | `0.87` | `0.68` | Biên vật thể trên `SRD` trung thực nhất với GT gốc. |
| **Edge Orientation (Small `< 32²`)** | **`0.93`** | `0.88` | `0.67` | Bảo vệ tốt các vật thể nhỏ (`person`, `bicycle`). |
| **Edge IoU (Small `< 32²`)** | **`0.82`** | `0.60` | `0.16` | Vượt GAN **`+0.22`** trên cạnh vật nhỏ. |
| **Structural SSIM (Small `< 32²`)** | **`0.96`** | `0.81` | `0.06` | **`SRD` = cầu hình học + phổ siêu sạch; `IR_GAN` = cầu cực tính nhiệt ngữ nghĩa.** |

---

## 3. Bước 3 — Không gian Đặc trưng FCOS FPN `P3–P5` (`ROIAlign 3×3`, Trước vs Sau)

### 3.1. Ma trận tương đồng & khoảng cách đặc trưng Canonical `P3–P5`

| Thước đo | Trạng thái | `RGB ↔ IR` (Nhảy thẳng) | `RGB ↔ SRD` | `SRD ↔ GAN` | `GAN ↔ IR` | `SRD ↔ IR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paired ROI Cosine (`↑`)** | Trước (`@1500`) | `0.745` | `0.932` | `0.911` | `0.788` | `0.753` |
| | **Sau (`best_ir`)** | **`0.879`** *(`+0.134`)* | `0.979` | `0.972` | `0.882` | `0.878` |
| **Linear CKA (`↑`)** | Trước (`@1500`) | `0.792` | `0.944` | `0.910` | `0.787` | `0.761` |
| | **Sau (`best_ir`)** | **`0.871`** *(`+0.079`)* | `0.980` | `0.969` | `0.870` | `0.863` |
| **Multi-Kernel MMD² (`↓`)** | Trước (`@1500`) | `0.023` | `0.007` | `0.006` | `0.003` | `0.013` |
| | **Sau (`best_ir`)** | **`0.006`** *(giảm **`3.8×`**)* | `0.002` | `0.000` | `0.003` | `0.004` |
| **Proxy A-Distance PAD (`↓`)** | Trước (`@1500`) | `1.760` | `1.545` | `1.168` | `1.089` | `1.459` |
| | **Sau (`best_ir`)** | **`1.425`** *(`-0.335`)* | `1.067` | **`0.648`** | `0.937` | `1.125` |

- **Theo từng lớp (Paired ROI Cosine `RGB ↔ Real IR`):** `car` tăng mạnh nhất **`0.69 → 0.87` (`+0.18`)**, `person` **`0.79 → 0.89` (`+0.10`)**, `bicycle` **`0.82 → 0.87` (`+0.05`)**.
- **Trực quan UMAP (`step3_umap_or_pca_domain_and_class.png`):** Sau khi học qua cầu, 3 cụm `person / car / bicycle` tách sắc nét và 4 màu miền (`RGB, SRD, IR_GAN, Real IR`) trộn hòa khít vào nhau trong từng cụm lớp.

---

## 4. Bước 4 — Đo Sốc Tức Thời Ngay Tại Vạch Chuyển Miền `1500 → 1501`

Đo trên **30 batch (120 ảnh căn chỉnh)** ngay trên trọng số `stage1_rgb_1500.pth` (không cập nhật trọng số), so sánh hướng và độ lớn gradient với vector chuẩn $g_{\text{RGB}} = \nabla_\theta \mathcal{L}_{\text{sup}}(\text{RGB}, \text{GT})$:

| Ứng viên bước `1501` | `cos` Toàn mạng (`↑`) | `cos` Backbone | `cos` FPN | `cos` Head | `‖∇L‖₂ / ‖∇L_RGB‖₂` | `%` Batch `cos < 0` (All / Head) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SRD` (Stage 2 thực tế)** | **`+0.450`** | `+0.374` | **`+0.732`** | **`+0.676`** | `2.04×` | **`0% / 0%`** |
| **`IR_GAN` (Stage 2 thực tế)** | **`+0.330`** | `+0.250` | **`+0.641`** | **`+0.569`** | `2.34×` | **`0% / 0%`** |
| `SRD` (chỉ GT) | `+0.451` | `+0.357` | `+0.784` | `+0.758` | `1.15×` | `0% / 0%` |
| `IR_GAN` (chỉ GT) | `+0.339` | `+0.238` | `+0.705` | `+0.676` | `1.18×` | `0% / 0%` |
| `Real IR` *(Oracle GT giả định)* | `+0.241` | `+0.150` | `+0.606` | `+0.573` | `1.34×` | `0% / 0%` |
| **Nhảy thẳng `Real IR` (Jump P2)** | **`+0.069`** | **`+0.053`** | **`+0.125`** | **`+0.132`** | **`2.69×`** | **`6.7% / 23.3%`** |
| **Nhảy thẳng `Real IR` (Jump P3)** | **`+0.085`** | **`+0.060`** | **`+0.172`** | **`+0.167`** | **`2.92×`** | **`3.3% / 13.3%`** |

### Giải thích cơ chế “Cú sốc kép”
1. **Tầng 1 — Sốc ngoại hình thuần:** kể cả khi `Real IR` có được GT chuẩn (`Oracle GT`), độ đồng pha gradient vẫn giảm theo đúng bậc thang **`RGB (1.000) → SRD (+0.451) → IR_GAN (+0.339) → Real IR (+0.241)`**.
2. **Tầng 2 — Sốc nhãn giả cộng dồn:** ở thực tế không có GT, bộ lọc Dense HM của `teacher @1500` trên `Real IR` chỉ có **`fg_precision = 27.2%`** (**`72.8%`** anchor dạy KD rơi vào nền/nhiễu), và ở ngưỡng box `0.50` bỏ sót **`42.2%`** vật thể (riêng vật nhỏ bỏ sót **`68.5%`**) → đánh sập `cos` gradient xuống **`+0.069`**, gây xung đột ngược chiều trên **`23.3%`** batch Head và giật lực cập nhật lên **`2.69×–2.92×`**. Đây là giải thích cơ học khớp 100% với cú sập `-12.07%` quan sát thấy tại `step 2000` của `E1` ([01_bridge_ablation_e0_e5.md](01_bridge_ablation_e0_e5.md)).
