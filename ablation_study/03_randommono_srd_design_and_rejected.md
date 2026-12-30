# 03. `RandomMono-SRD` Design, Letterbox Fix, Novelty & Rejected Directions

> Đặc tả kỹ thuật của miền trung gian đề xuất **`RandomMono-SRD`** (`commit 04f759a`), kiểm chứng lỗi viền đen ảnh đêm FLIR, đối chiếu tính mới so với `CLAHE + Bézier` & `SwitchMix`, và các hướng đã bác bỏ.
> Code nguồn: [randommono_srd.py](../randommono_srd.py) · [configs/randommono_srd.py](../configs/randommono_srd.py) · [test_randommono_srd.py](../tests/test_randommono_srd.py) · Quay lại tổng quan: [README.md](README.md).

---

## 1. Pipeline 6 Bước của `RandomMono-SRD` (`04f759a`)

**Luồng biến đổi (pure PyTorch GPU · 0 tham số học · 0 rò rỉ GT box · 0 overhead lúc inference):**
`RGB` → `Letterbox Mask` → `RandomMono (Dirichlet 1.5)` → `MAD Wavelet Denoise` → `Pre-FFT Gamma-DC` → `1D RPSD (Amplitude-only)` → `Noise-Gated DDE` → `α·RGB + (1−α)·SRD`.

| Bước | Thành phần | Cơ chế / Phép toán chính | Tham số mặc định | Vai trò & Tác dụng |
| :---: | :--- | :--- | :--- | :--- |
| **0** | **Target IR Spectral Stats** | Fit 1 lần trên tập `ir_train` rời rạc (không nhãn): mean & std của phổ biên độ xuyên tâm 1D (48 vòng tần số) và độ sáng ảnh `img_mean_mu/std`. | `rpsd_num_bins=48`<br>`stats_max_samples=512`<br>`stats_seed=42` | Cung cấp thống kê đích toàn cục của miền IR (0 rò rỉ nhãn / val / cặp ảnh). |
| **1** | **Letterbox / Warp Masking** | Quét `cumprod` từ 4 cạnh trên pixel `max(R,G,B) ≤ 2/255` tách `border_pad`, co 2px tạo `interior_mask` (bảo vệ ảnh đen >90%). | `black_thresh=2/255`<br>`erode_radius=2`<br>`min_valid_fraction=0.10` | Loại viền đen warp khỏi MAD/Gamma-DC/DDE (không đụng bóng tối thật trong ảnh) và khử ringing mép khi chạy FFT. |
| **2** | **RandomMono (`Dirichlet`)** | Trộn 3 kênh `I_mono = Σ w_c · I_c` với `w ~ Dirichlet(α, α, α)` chung cho toàn ảnh. | `dirichlet_alpha=1.5` | Xóa domain gap màu sắc RGB→IR nhưng tránh dồn >90% trọng số vào kênh Blue nhiễu (như `α=1.0`). |
| **3** | **MAD Adaptive Wavelet Denoise** | Phân rã **2-level zero-phase Haar SWT**, đo `σ_n1 = median(\|HH₁\|)/0.6745` trên `interior_mask` (`σ_n2 = 0.65·σ_n1`), co mềm **BayesShrink** trên `HH₁, LH₁, HL₁, HH₂` (giữ `LL₂, LH₂, HL₂`), tái tạo `ISWT`. | `denoise_enabled=True`<br>`hh1=1.5` (cap `3.0σ`)<br>`edge1=0.70` (cap `1.8σ`)<br>`hh2=0.90` (cap `2.2σ`) | Khử hạt nhiễu cảm biến đêm sẵn có trên RGB trước khi khuếch đại phổ mà không làm mờ biên vật nhỏ. |
| **4a** | **Pre-FFT Gamma-Anchored DC** | Lấy mẫu độ sáng đích `μ_IR ± jitter·σ_IR` (clamp `[0.25, 0.78]`), trộn với `src_m` trên `interior_mask`, áp `I^γ_dc` trước FFT. | `dc_blend=0.55`<br>`jitter_scale=0.55`<br>`dc_gamma ∈ [0.65, 1.55]` | Kéo độ sáng về quanh ảnh IR thật nhưng neo `0^γ=0` và `1^γ=1`, tránh tạo màn sương xám ban đêm. |
| **4b** | **1D Radial PSD Matching (RPSD)** | Điền tạm `border_pad` bằng mean vùng thật → `rfft2` → gain xuyên tâm mượt `G(r) = exp(γ·(tgt − src))` (kernel 5, giữ DC `G(0)=1`) → nhân **chỉ biên độ**, giữ **100% pha** → `irfft2` → trả `border_pad` về `0.0`. | `rpsd_num_bins=48`<br>`rpsd_gamma=0.85`<br>`g ∈ [0.35, 2.25]` | Đồng bộ năng lượng mọi dải tần số theo phổ IR mà bảo toàn 100% vị trí & hình dáng vật thể. |
| **5** | **Noise-Gated DDE** | 2-level **Haar SWT**, đo lại `σ_n1` trên `interior_mask`, khuếch đại cạnh ngang/dọc `LH₁, HL₁` (`s`) và `LH₂, HL₂` (`0.7s`) qua cổng `a²/(a²+(k·σ_n)²)` nhân nén bão hòa `1/(1+a/sat)`; giữ nguyên `HH₁, HH₂`. | `dde_strength=0.55`<br>`dde_gate_k=2.5`<br>`dde_saturation=0.14` | Khôi phục độ sắc nét biên vật thể nhỏ (người đi bộ, xe đạp) giống FLIR Tau 2 mà không phóng đại hạt nhiễu nền hay tạo halo. |

---

## 2. Kiểm chứng Bản Fix Lỗi Viền Đen Warp Ảnh Đêm (`04f759a`)

- **Nguyên nhân gốc phát hiện trên `FLIR_07748` (`bridge_preview.png` của run `1c2cee5`):**
  - Ảnh RGB căn chỉnh trên FLIR có **25–30% viền đen warp tuyệt đối `0.0000`** ở hai mép trái/phải (`FLIR_07748`: `30.1%` pixel `≤ 2/255`, trong khi nền trời đêm thật có `min=0.2078, mean=0.2923`).
  - Khi không lọc mask, 30% pixel `0.0` kéo `src_m` tụt từ `0.3495 → 0.2444` (kích hoạt `gamma_dc=0.65` đẩy sáng quá tay nền trời đêm) và làm `median(|HH₁|)` bị đánh giá thấp **2×** (làm yếu khử nhiễu MAD và mở cổng DDE vào hạt nhiễu trời đêm).
- **Kết quả định lượng sau khi thêm `detect_letterbox_masks()` (`04f759a`):**

| Chỉ số trên ảnh đêm `FLIR_07748` | Trước fix (`1c2cee5`) | Sau fix (`04f759a`) | Cải thiện |
| :--- | :---: | :---: | :--- |
| `MAD sigma` ước lượng nhiễu | `0.00097` *(thiếu 2×)* | **`0.00194`** | Phản ánh đúng nhiễu cảm biến thực |
| Nền trời đêm (`y=20..80, x=80..180`) `mean` | `0.4474` *(sáng gắt)* | **`0.4173`** | Tối tự nhiên hơn |
| Nền trời đêm `std` (độ nhiễu hạt) | `0.0371` | **`0.0259`** | **Giảm `-30.2%` độ lệch chuẩn nhiễu** |
| Giá trị max trên vùng viền đen warp | Loang xám | **`0.000000`** | Sạch tuyệt đối, 0 ringing mép |

---

## 3. So sánh Tính Mới (`RandomMono-SRD` vs `CLAHE+Bézier` & `SwitchMix`)

| Khía cạnh | `RandomMono + CLAHE + Bézier` (cũ) | `SwitchMix` (IEEE ICEIC 2026) | **`RandomMono-SRD` (đề xuất)** |
| :--- | :--- | :--- | :--- |
| **Miền tác động** | Điểm ảnh cục bộ & đường cong độ sáng toàn cục (`CLAHE + Bézier`). | Trộn khối ảnh RGB–T + **2D FDA** ghép cặp tần số cực thấp (`β = 0.01`). | **Phổ biên độ xuyên tâm 1D toàn dải (`48 bin`)** + **Haar SWT đa tỷ lệ (MAD + DDE)**. |
| **Thống kê đích IR** | **Không dùng** thống kê miền IR (biến đổi mù theo phân phối ngẫu nhiên). | Cấy trực tiếp 1% phổ tần số thấp từ **1 ảnh IR ngẫu nhiên từng mẫu** (giữ nguyên màu RGB & >99.9% tần trung/cao). | Fit **phân phối phổ 1D + độ sáng toàn cục** 1 lần trên `ir_train` rời rạc; xóa màu bằng `Dirichlet(1.5)`. |
| **Kiểm soát nhiễu đêm & vật nhỏ** | `CLAHE` khuếch đại hạt nhiễu đêm sẵn có từ `RandomMono`. | Không xử lý nhiễu cảm biến hay sắc nét vật nhỏ. | **MAD BayesShrink** khử nhiễu trước FFT + **Noise-Gated DDE** chỉ tăng biên trên ngưỡng `2.5σ_n`. |
| **Bảo toàn hình học & rò rỉ nhãn** | Giữ hình học, 0 rò rỉ GT. | Trộn khối ảnh làm đổi cấu trúc cục bộ. | **100% bảo toàn pha hình học (`0.95`)**, **0 rò rỉ GT**, 0% trùng ý tưởng SwitchMix. |

---

## 4. Các Hướng Miền Trung Gian Đã Thử & Bác Bỏ (Không Lặp Lại)

1. **`ASWB` / `HASWB` (đảo dấu băng chi tiết wavelet):** tương đương bộ lọc *inverse unsharp mask* (`2·LL − M`), làm nhòe mạnh biên vật nhỏ và tạo quầng halo kép.
2. **`Highlight Fold`:** gấp ngược vùng sáng gây đốm đen giả trên đèn pha ban đêm và làm bệt tương phản ảnh ban ngày.
3. **Cộng DC tuyến tính sau FFT hoặc áp Gamma-DC sau FFT:** cộng DC tạo lớp sương xám đục ban đêm; áp Gamma-DC sau FFT phá vỡ đường phổ biên độ vừa khớp ở RPSD và bẹp vùng tối `p05 → 0`.
4. **Ước lượng MAD / Gamma-DC không loại viền đen warp:** gây quá sáng và nổ hạt nhiễu nền trời đêm (đã xử lý dứt điểm ở `04f759a`).
