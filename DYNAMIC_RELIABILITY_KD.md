# Dynamic Reliability-Guided Dual-Teacher Distillation (`DRG-KD`)

> **Nhánh (Branch):** `feat/dynamic-reliability-kd`  
> **Nhánh gốc (Base):** `feat/privileged-rgb-kd` (`97dcefa`)  
> **Worktree:** `D:\Documents\DAOD-Duccuong-exp1-dynamic-kd`  
> **Trạng thái:** Đã hoàn thiện `DRG-KD` + Cải thiện 1 (cầu dao tổng lực `g_b` trên `ir_real`, mẫu số khớp cặp `sum(reliability)` theo Phương án B, và trọng số neo giảm chậm `-0.05/stage`), unit/integration tests và đồng bộ Kaggle notebook (lịch mặc định **11k**) — chờ chạy thực nghiệm GPU  

---

## Tổng quan & Giới hạn

**Dynamic Reliability-Guided Dual-Teacher Distillation (`DRG-KD`)** giữ nguyên kiến trúc detector và khung hai teacher (`rgb_teacher`, `ir_teacher`) của `feat/privileged-rgb-kd`, nhưng thay vì chia tỷ lệ loss KD cứng cho cả batch, phương pháp tự điều chỉnh mức độ tin cậy giữa hai teacher **theo từng ảnh** trong một biên độ giới hạn quanh trọng số nền của từng stage.

- **Chi phí:** `0` thêm forward pass, `0` thêm tham số học, `0` chi phí lúc suy luận (chỉ thêm 4 số thực EMA không có gradient lưu kèm checkpoint để resume).
- **Phạm vi tác động:** Chỉ chỉnh **trọng số truyền tri thức KD** giữa hai teacher; **giữ nguyên** nhánh Feature Consistency, luật chọn anchor cân bằng lớp, mẫu số chuẩn hóa và tọa độ box.
- **Giới hạn cần lưu ý:** Đây là thiết kế chưa chạy thực nghiệm trên FLIR. Cổng động chỉ phát huy tác dụng khi hai teacher có sự chênh lệch độ tin cậy thật giữa các ảnh; nếu cả hai teacher cùng đoán sai nhưng đều rất tự tin thì cơ chế này không tự sửa được.

---

## Phần 1 — Bài toán & Nguyên tắc điều tiết theo từng ảnh

### 1.1. Điểm nghẽn của lịch chia trọng số KD cứng
Trong `feat/privileged-rgb-kd` trước đây, mỗi khi có 2 teacher cùng dạy Student, mọi ảnh trong cùng một batch đều nhận cùng một cặp trọng số KD cố định theo stage, và trọng số neo của `rgb_teacher` giảm khá gấp (`-0.10/stage` xuống tận `0.10` ở `ir_gan` Stage 5). Trên nhánh hiện tại, trọng số neo mặc định được điều chỉnh giảm chậm hơn (`-0.05/stage`) để giữ mỏ neo RGB đủ vững ở các stage cuối:
- Trên **`ir_real` (Stages 3–5):** `w_rgb = (0.50, 0.45, 0.40)` và `w_ir = 1 - w_rgb`.
- Trên **`MID` (Stages 3–5):** `w_rgb_priv = (0.40, 0.35, 0.30)` và `w_ir = 1 - w_rgb_priv`.
- Trên **`ir_gan` (Stages 2–5):** `w_rgb_priv = (0.40, 0.35, 0.30, 0.25)` và `w_ir = 1 - w_rgb_priv`.

Trên thực tế, trong một batch có thể có ảnh chụp ban ngày đường biên sắc nét (lợi thế của `rgb_teacher`) nằm cạnh ảnh ban đêm hoặc lóa nhiệt (lợi thế của `ir_teacher`), hoặc ảnh `ir_gan` dịch đẹp nằm cạnh ảnh bị nhòe/hallucination. Chia cứng khiến Student vẫn bị kéo theo teacher đang yếu ở chính bối cảnh ảnh đó.

### 1.2. Phân biệt rõ tỷ lệ KD và Feature Consistency
- **Tỷ lệ KD:** quyết định Student nghe lời `ir_teacher` hay `rgb_teacher` nhiều hơn khi chưng cất dự đoán `(cls, box, quality, uhl)`. **Đây là phần mà `DRG-KD` điều chỉnh.**
- **Feature Consistency (giữ nguyên):**
  - Chỉ chạy trên **`MID` và `ir_gan`** (Stages 2–4 với trọng số `0.5` và `0.25`; Stage 5 giảm một nửa còn `0.25` và `0.125`). **Không** chạy trên `rgb` thuần hay `ir_real`.
  - Chỉ kéo đặc trưng FPN (`P3–P5`, ROIAlign `3×3`, canonical level `s0=112`, khoảng cách Cosine) của Student về phía **duy nhất `rgb_teacher` nhìn ảnh RGB gốc sạch**.
  - Trong cùng bước đó, Student vẫn nhận đồng thời: supervised GT loss + KD từ `ir_teacher` + Privileged KD từ `rgb_teacher(RGB)` + Feature Consistency tới `rgb_teacher(RGB)`.
  - Không ép thêm FPN theo `ir_teacher` vì: (i) `rgb_teacher(RGB)` nhìn ảnh gốc sạch nên là mỏ neo chuẩn nhất; (ii) `ir_teacher` nhìn cùng ảnh đã dịch và là bản EMA chậm của Student nên có thể dính nhiễu dịch GAN; (iii) `ir_teacher` bị đóng băng và tự hưởng đặc trưng FPN chuẩn hóa gián tiếp qua EMA cuối iteration.

### 1.3. Nguyên tắc điều tiết theo từng ảnh
Tái sử dụng đúng 2 lượt `forward_teacher(...)` đã có sẵn trên batch (chỉ chạy cả 2 teacher trước khi tính loss KD), rồi dùng trọng số nền đặt tay làm **điểm neo trung tâm** và chỉ tính **phần bù cộng/trừ theo từng ảnh** trong biên độ khóa chặt: không thêm tầng mạng mới, không thêm forward pass, không phá vỡ lộ trình 5 stage.

---

## Phần 2 — Nhánh A: Reliability-Guided Dual-Teacher Gating trên `ir_real` (Stages 3–5)

### 2.1. Chấm điểm độ tin cậy của từng teacher trên từng ảnh
Trên `ir_real`, cả hai teacher **dùng chung một bộ ngưỡng chặt của nhánh IR** trong `_select_distillation_rows` (`Top-K% + min_hm + cân bằng lớp`), nhưng do dự đoán khác nhau nên mỗi teacher $T \in \{\text{ir}, \text{rgb}\}$ vẫn có tập anchor được chọn riêng $S_{T,b}$ trên từng ảnh $b$.

Trên từng ảnh $b$, ta kết hợp 2 tín hiệu sẵn có từ đầu ra FCOS:
- **Độ tự tin Harmony Measure (HM):**
  $$\text{hm}_{T,b,i} = \left(\max_c p_{T,b,i,c}\right)^{\alpha} \cdot q_{T,b,i}^{\beta}$$
  với $p = \sigma(\text{cls\_logits})$, $q = \sigma(\text{quality\_logits})$.
- **Độ rõ ràng phân lớp (Normalized Binary Entropy — khớp đầu ra sigmoid độc lập từng lớp của FCOS):**
  $$H_b(p) = -\frac{1}{C \ln 2} \sum_{c=1}^{C} \Big[p_c \ln p_c + (1 - p_c)\ln(1 - p_c)\Big] \in [0, 1], \qquad c_{T,b,i} = 1 - H_b(p_{T,b,i})$$
  Nếu teacher phân vân giữa các lớp (ví dụ `person = 0.48, bicycle = 0.45`) thì $H_b$ cao $\Rightarrow c$ thấp; nếu rõ ràng (ví dụ `car = 0.88`, hai lớp kia gần `0`) thì $c$ cao.

Điểm tin cậy của teacher $T$ trên ảnh $b$ lấy **trung bình** (không cộng dồn theo số anchor để tránh "ăn gian" điểm bằng cách bắn nhiều false positive lên nền):
$$r_{T,b} = \frac{1}{|S_{T,b}|} \sum_{i \in S_{T,b}} \sqrt{\text{hm}_{T,b,i} \cdot c_{T,b,i}}$$

### 2.2. Khử độ lệch mặt bằng điểm giữa hai teacher bằng EMA
Do hai teacher có trải nghiệm miền dữ liệu khác nhau, mặt bằng điểm trung bình thường lệch nhau một hằng số (ví dụ `ir_teacher ≈ 0.76`, `rgb_teacher ≈ 0.68`). Trừ trực tiếp $r_{\text{rgb},b} - r_{\text{ir},b}$ sẽ khiến trọng số luôn nghiêng lệch về một teacher.

Do đó, ta duy trì 2 mặt bằng trượt EMA $\bar{r}_{\text{ir}}, \bar{r}_{\text{rgb}}$ (không có gradient, chỉ cập nhật trên các ảnh có $|S_{T,b}| > 0$) và so sánh **độ trội tương đối so với mặt bằng riêng của từng thầy**:
$$\Delta_b^{\text{rel}} = \big(r_{\text{rgb},b} - \bar{r}_{\text{rgb}}\big) - \big(r_{\text{ir},b} - \bar{r}_{\text{ir}}\big)$$

- Lưu ý học thuật: lịch nền `(0.5, 0.4, 0.3)` là **siêu tham số đặt tay đã cho kết quả tốt nhất hiện tại (`39.17 AP`)**, không phải một "lịch chuẩn" tuyệt đối. Vì kỳ vọng của mỗi độ lệch so với EMA của chính nó tiến về `0`, trọng số trung bình sẽ dao động cân bằng quanh điểm neo nền thay vì trôi hẳn về một thầy.
- Nếu cả hai thầy đều vượt mặt bằng cùng một mức thì $\Delta_b^{\text{rel}} = 0$ (không nghiêng về ai).

### 2.3. Tính trọng số phần bù có chặn biên & Cầu dao giảm tổng lực KD ($g_b$)
Bước 1 — Chia tỷ lệ tương đối giữa 2 thầy (tổng $= 1$):
$$w_{\text{rgb},b}^{\text{rel}} = \text{clip}\!\left(w_{\text{rgb}}^{\text{base}} + \delta_{\text{ir\_real}} \cdot \tanh\!\left(\frac{\Delta_b^{\text{rel}}}{\tau}\right),\; w_{\min},\; w_{\max}\right), \qquad w_{\text{ir},b}^{\text{rel}} = 1 - w_{\text{rgb},b}^{\text{rel}}$$

Với mặc định đề xuất $\delta_{\text{ir\_real}} = 0.15,\; \tau = 0.10,\; [w_{\min}, w_{\max}] = [0.05, 0.95]$ quanh lịch neo `(0.50, 0.45, 0.40)`:
- Stage 3 (nền `0.50`): `w_rgb_rel` $\in [0.35, 0.65]$.
- Stage 4 (nền `0.45`): `w_rgb_rel` $\in [0.30, 0.60]$.
- Stage 5 (nền `0.40`): `w_rgb_rel` $\in [0.25, 0.55]$.

Bước 2 — **Cầu dao giảm tổng lực KD một chiều khi cả 2 thầy cùng tụt dưới EMA** (*Joint-Unreliability Attenuation*):
Gọi $m_b = \max\big(r_{\text{rgb},b} - \bar{r}_{\text{rgb}},\; r_{\text{ir},b} - \bar{r}_{\text{ir}}\big)$ là độ lệch của thầy tốt hơn trên ảnh $b$:
$$g_b = \begin{cases} 1.0 & \text{nếu } m_b \ge 0 \\ g_{\min} + (1 - g_{\min})\exp\!\left(\dfrac{m_b}{\tau_g}\right) & \text{nếu } m_b < 0 \end{cases}, \qquad w_{\text{rgb},b} = g_b \cdot w_{\text{rgb},b}^{\text{rel}},\quad w_{\text{ir},b} = g_b \cdot w_{\text{ir},b}^{\text{rel}}$$

Với mặc định $g_{\min} = 0.50,\; \tau_g = 0.15$: chỉ khi **cả 2 thầy cùng tụt dưới mặt bằng EMA** ($m_b < 0$) thì tổng lực KD của riêng ảnh đó mới giảm mượt (tối đa còn 50% để tránh bỏ rơi ảnh đêm khó); mọi trường hợp có ít nhất 1 thầy đạt từ mặt bằng trở lên giữ nguyên $g_b = 1.0$.

**Trường hợp biên:**
- Cả hai teacher đều không chọn được anchor nào trên ảnh $b$ $\Rightarrow$ giữ nguyên trọng số nền (và không có anchor nào sinh loss).
- Chỉ một teacher rỗng ($|S_{T,b}| = 0$) $\Rightarrow$ dịch tỷ lệ về teacher còn lại, đánh giá $m_b$ bằng chính teacher còn lại (và **không** đưa mẫu rỗng vào cập nhật EMA).

---

## Phần 3 — Nhánh B: Artifact-Aware Privileged Gating trên `ir_gan` và `MID` (Stages 2–5)

### 3.1. Vai trò của hai teacher trên `ir_gan` và `MID`
- **`ir_teacher` vẫn là thầy chính (`60% → 90%` trên `ir_gan`, `60% → 80%` trên `MID`):** vì `ir_teacher` cùng nhìn ảnh đã dịch `ir_gan`/`MID` và là bản EMA mượt của Student, nên khoảng cách phân bố nhỏ — việc cập nhật Student qua `ir_teacher` êm và dễ học hơn so với bước nhảy lớn trực tiếp từ ảnh RGB màu.
- **`rgb_teacher(RGB gốc)` là mỏ neo phụ trợ (`40% → 10%` trên `ir_gan`, `40% → 20%` trên `MID`):** nhìn ảnh sạch gốc để giữ hướng đúng và tăng nhẹ lên đỡ lỗi khi ảnh dịch bị méo/artifact.

### 3.2. Đo độ trung thực dịch ảnh tại các điểm anchor trước NMS
Do ảnh RGB gốc và ảnh dịch có cùng kích thước và phép lật, đầu ra **trước NMS** tại cùng một điểm lưới `(x, y)` thứ $i$ của `rgb_teacher(RGB)` và `ir_teacher(ảnh dịch)` khớp 1–1 với nhau.

Ta **không** so trực tiếp vector đặc trưng 256 chiều của FPN và **không** ghép cặp box sau NMS. Thay vào đó, lấy tập các điểm anchor foreground $S_{\text{rgb},b}$ mà `rgb_teacher(RGB gốc)` đã chọn làm chuẩn đối chiếu (bỏ qua nền), rồi đo ngay tại đúng các điểm $i \in S_{\text{rgb},b}$:
- **Khớp xác suất lớp:**
  $$a_b^{\text{cls}} = \frac{1}{|S_{\text{rgb},b}|} \sum_{i \in S_{\text{rgb},b}} \left(1 - \frac{1}{C} \sum_{c=1}^{C} \big|p_{\text{ir},b,i,c} - p_{\text{rgb},b,i,c}\big|\right) \in [0, 1]$$
- **Khớp hình học khung hộp (so thẳng hai hộp tại cùng điểm anchor):**
  $$a_b^{\text{box}} = \frac{1}{|S_{\text{rgb},b}|} \sum_{i \in S_{\text{rgb},b}} \text{IoU}\!\left(\text{box}_{\text{ir},b,i},\; \text{box}_{\text{rgb},b,i}\right) \in [0, 1]$$
- **Điểm trung thực dịch ảnh:**
  $$f_b = \frac{1}{2}\big(a_b^{\text{cls}} + a_b^{\text{box}}\big) \in [0, 1]$$

Nếu F-LSeSim dịch một ảnh bị nhòe biên, mất xe đạp hoặc sinh hallucination, `ir_teacher` tại các điểm vật thể đó sẽ lệch lớp hoặc lệch hộp so với `rgb_teacher(RGB)`, làm $f_b$ tụt xuống rõ rệt.

### 3.3. Dịch trọng số về `rgb_teacher(RGB)` quanh mặt bằng EMA từng miền
Giữ 2 mặt bằng trượt EMA riêng ($\bar{f}_{\text{ir\_gan}}$ và $\bar{f}_{\text{MID}}$) do hai phép biến đổi có mức khớp khác nhau:
$$w_{\text{rgb\_priv},b} = \text{clip}\!\left(w_{\text{rgb\_priv}}^{\text{base}} + \delta_{\text{art}} \cdot \tanh\!\left(\frac{\bar{f}_{\text{domain}} - f_b}{\tau}\right),\; w_{\min},\; w_{\max}\right), \qquad w_{\text{ir},b} = 1 - w_{\text{rgb\_priv},b}$$

Với mặc định đề xuất $\delta_{\text{art}} = 0.10$:
- **Ảnh dịch kém hơn mặt bằng ($f_b < \bar{f}_{\text{domain}}$):** tăng nhẹ $w_{\text{rgb\_priv},b}$ (bám ảnh gốc sạch hơn) và giảm $w_{\text{ir},b}$ (giảm ảnh hưởng lỗi dịch).
- **Ảnh dịch tốt hơn mặt bằng ($f_b > \bar{f}_{\text{domain}}$):** tăng nhẹ $w_{\text{ir},b}$ để Student học sâu hơn đặc trưng miền nhiệt.

*(Stage 2 của `MID` chỉ có 1 teacher `rgb` và không có `rgb_priv`, nên cổng tự động bỏ qua; nếu $|S_{\text{rgb},b}| = 0$ trên một ảnh thì giữ nguyên trọng số nền và không cập nhật EMA.)*

---

## Phần 4 — Tích hợp an toàn vào hàm Loss KD & Đối chứng (Ablation)

### 4.1. Gắn `image_weights` vào tử số & Sửa mẫu số khớp cặp (`kd_denominator_mode = "reliability"`)
Thay vì tách thành `B` lần tính loss rời, tham số tùy chọn `image_weights` (chiều dài $B$) chỉ nhân vào **tử số** của `loss_kd_cls`, `loss_kd_box`, `loss_kd_quality` (và `loss_kd_uhl`), còn **mẫu số** mặc định được chuẩn hóa khớp cặp với trọng số anchor $\text{rel}_{T,b,i} = \exp(-(1-\text{hm}_{T,b,i})/\alpha)$ (có công tắc `--kd-denominator-mode hm` để quay về mẫu số cũ $\sum \text{hm}$ khi đối chứng baseline):
$$L_{\text{KD}}^{(T)} = \frac{\sum_{b=0}^{B-1} w_{T,b} \sum_{i \in S_{T,b}} \text{rel}_{T,b,i} \cdot \ell_{T,b,i}}{\max\!\left(1,\;\sum_{b=0}^{B-1} \sum_{i \in S_{T,b}} \text{rel}_{T,b,i}\right)}$$

Nhờ mẫu số khớp cặp `sum(reliability)` (Phương án B), các batch tối/nhiễu không còn bị phóng đại ngược `~1.49×` như khi chia cho `sum(hm)`, giúp hệ số giảm lực $g_b$ ở Nhánh A phát huy đúng mức giảm thiết kế.

### 4.2. Vì sao tránh trọn vẹn các lỗi thực nghiệm cũ
- **Không lặp lại lỗi teo mẫu số của `consensus-v2`:** không lọc bỏ bất kỳ anchor nào, mẫu số `selected_hm.sum()` giữ nguyên 100%, tránh khuếch đại dương tính giả ở Stage 5.
- **Không làm mờ cạnh hộp như `consensus-v1`:** không trộn trung bình tọa độ box giữa hai teacher.
- **Bảo vệ nguyên vẹn lớp hiếm `bicycle`:** luật chọn anchor cân bằng lớp (`class_balance_min_share=0.15`, `min_hm_scales=(0.9, 1.0, 0.75)`) không bị thay đổi.

### 4.3. Tắt sạch & Tách Ablation độc lập
Khi tắt cổng động hoặc đặt $\delta = 0$, $w_{T,b} \equiv w_T^{\text{base}}$ rút thẳng ra ngoài phép tổng, cho **đẳng thức toán học 100%** với `feat/privileged-rgb-kd` gốc. Thiết kế nên cung cấp công tắc độc lập cho từng nhánh:
- Chỉ bật **Nhánh A (`ir_real`)** (`delta_art = 0`).
- Chỉ bật **Nhánh B (`ir_gan` / `MID`)** (`delta_ir_real = 0`).
- Bật **cả hai nhánh**.

### 4.4. Log chẩn đoán & Trạng thái checkpoint dự kiến
- **4 số thực EMA lưu trong checkpoint (không ảnh hưởng inference):** `r_ir`, `r_rgb`, `f_ir_gan`, `f_mid`.
- **Metrics ghi log (phục vụ kiểm tra và vẽ biểu đồ paper):** `dyn_kd_rgb_w_mean/min/max`, `dyn_kd_total_w_mean/min/max`, `dyn_kd_rel_ir`, `dyn_kd_rel_rgb`, `dyn_kd_fidelity_mean`.

---

## Cấu hình mặc định đã chốt & Lệnh chạy thực nghiệm

- **Lịch 5 giai đoạn mặc định (11k):** `total_iters = 11000`, `bridge_phase_fractions = (0.13636, 0.31818, 0.54545, 0.81818, 1.0)` → kết thúc tại `1500 / 3500 / 6000 / 9000 / 11000`.
- **Trọng số neo mặc định (giảm `-0.05/stage`, `ir_gan` bắt đầu `6:4`):** `ir_real = (0.0, 0.0, 0.50, 0.45, 0.40)`, `MID priv = (0.0, 0.0, 0.40, 0.35, 0.30)`, `ir_gan priv = (0.0, 0.40, 0.35, 0.30, 0.25)`.
- **Siêu tham số `DRG-KD` + Cải thiện 1 mặc định:** `dynamic_kd_enabled = True`, `kd_denominator_mode = "reliability"`, `ir_real_max_delta = 0.15`, `ir_real_min_total_weight = 0.50`, `ir_real_attenuation_temperature = 0.15`, `artifact_max_delta = 0.10`, `temperature = 0.10`, `ema_momentum = 0.98`, `[min_weight, max_weight] = [0.05, 0.95]`.

### 1. Chạy đầy đủ (`DRG-KD` + Cải thiện 1, lịch 11k)
```bash
nohup python -u example_flir.py \
  --workflow gan_bridge \
  --data_root "$DATA" \
  --gan-weights "$GAN" \
  --output_dir "$OUT_DRG_FULL_11K" \
  --batch_size 4 \
  --workers 4 \
  > "$OUT_DRG_FULL_11K/nohup.log" 2>&1 &
```

### 2. Ablation đối chứng
- **Baseline 11k tắt `DRG-KD` & giữ mẫu số cũ `hm` (cùng trọng số neo mới):**
  ```bash
  python -u example_flir.py --workflow gan_bridge --data_root "$DATA" --gan-weights "$GAN" --output_dir "$OUT_STATIC_11K" --no-dynamic-kd --kd-denominator-mode hm --batch_size 4 --workers 4
  ```
- **Chỉ bật mẫu số Phương án B (`reliability`), tắt `DRG-KD`:**
  ```bash
  python -u example_flir.py --workflow gan_bridge --data_root "$DATA" --gan-weights "$GAN" --output_dir "$OUT_DENOM_ONLY_11K" --no-dynamic-kd --kd-denominator-mode reliability --batch_size 4 --workers 4
  ```
- **Tắt cầu dao tổng lực (`g_b`), chỉ giữ gating tỷ lệ v1:**
  ```bash
  python -u example_flir.py --workflow gan_bridge --data_root "$DATA" --gan-weights "$GAN" --output_dir "$OUT_DRG_NO_ATTEN_11K" --dynamic-kd-ir-real-min-total-weight 1.0 --batch_size 4 --workers 4
  ```
- **Chỉ bật Nhánh A (`ir_real`, tắt artifact gate trên `ir_gan`/`MID`):**
  ```bash
  python -u example_flir.py --workflow gan_bridge --data_root "$DATA" --gan-weights "$GAN" --output_dir "$OUT_DRG_A_11K" --dynamic-kd-artifact-max-delta 0.0 --batch_size 4 --workers 4
  ```
- **Chỉ bật Nhánh B (`ir_gan`/`MID`, tắt gating & cầu dao trên `ir_real`):**
  ```bash
  python -u example_flir.py --workflow gan_bridge --data_root "$DATA" --gan-weights "$GAN" --output_dir "$OUT_DRG_B_11K" --dynamic-kd-ir-real-max-delta 0.0 --dynamic-kd-ir-real-min-total-weight 1.0 --batch_size 4 --workers 4
  ```

### 3. Đánh giá COCO sau huấn luyện (`--model-key all`)
```bash
python -u evaluate_coco.py \
  --checkpoint "$OUT_DRG_FULL_11K/best_ir_teacher.pth" \
  --data-root "$DATA" \
  --domain ir \
  --model-key all \
  --output "$OUT_DRG_FULL_11K/coco_ir_best_ir_teacher_all.json"
```
