# Vương Toàn Minh Hiếu (2A202603853) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & metric:** Phát hiện vật thể 2D cho nhận thức xe tự hành / robot di động ngoài trời (2D Object Detection, 10 lớp chuẩn nuScenes/nuImages: `pedestrian`, `bicycle`, `motorcycle`, `car`, `bus`, `truck`, `construction_vehicle`, `trailer`, `traffic_cone`, `barrier`). Metric chính là `mAP50-95` (đo chất lượng định vị và phân loại đa ngưỡng IoU); metric phụ là `Recall` và `mAP50`.
- **Dữ liệu & nguồn:** Trích xuất subset **1,000 ảnh** từ `mviola/nuImages-cam-front` (camera trước `CAM_FRONT`, độ phân giải gốc `1600×900`, downscale cạnh dài `max_side=960` thành `960×540`, nguồn gốc từ Motional nuImages — license **CC BY-NC-SA 4.0**) bằng script [`tools/fetch_nuimages.py`](tools/fetch_nuimages.py).
- **Chia dữ liệu không rò rỉ:**
  - `train`: **600 ảnh** (7,191 boxes) lấy từ 6 cụm tách biệt trên split `train` chính thức của HuggingFace.
  - `val`: **200 ảnh** (2,166 boxes) lấy từ nửa đầu split `validation` chính thức (`offset=0, 700`).
  - `test`: **200 ảnh** (2,381 boxes) lấy từ nửa sau split `validation` chính thức (`offset=1900, 2600`), cách `val` một khoảng đệm ≥ 1,100 khung hình để tránh rò rỉ theo chuỗi thời gian/địa điểm.
  - Cả 10 lớp đều xuất hiện trong cả 3 tập (`pedestrian`: 1692/288/643, `car`: 2573/1242/541, `traffic_cone`: 1093/159/379, `barrier`: 992/118/557, `truck`: 458/198/101, cùng các lớp hiếm như `bicycle`, `motorcycle`, `bus`, `construction_vehicle`, `trailer`).
- **Người dùng & chi phí lỗi:** Hệ thống nhận thức của xe tự hành / robot giao hàng ngoài trời. **Lỗi bỏ sót (False Negative)** đắt hơn báo nhầm (False Positive) rất nhiều vì bỏ sót người đi bộ (`pedestrian`), xe máy (`motorcycle`) hoặc cọc tiêu/rào chắn công trường (`traffic_cone`, `barrier`) dẫn trực tiếp đến nguy cơ va chạm; trong khi báo nhầm có thể được lọc qua tracking đa khung hình hoặc LiDAR/radar fusion.

## 2. Baseline

- **Cấu hình (`base_s0`):** Model `yolo26n.pt` (2.39M params, 5.4 GFLOPs), `epochs=20`, `imgsz=640`, `batch=16`, `seed=0`, `optimizer=AdamW`, `lr0=0.002` (lịch mặc định `linear`, warmup 3 epochs).
- **LR thật sự trong log:** `optimizer: AdamW(lr=0.002, momentum=0.937)` — đỉnh thực tế trong `results.csv` ở epoch 3 là `0.001786` và giảm tuyến tính về `0.000119` ở epoch 20.
- **Thiết bị & thời gian:** Apple M1 Pro (`MPS`), `11.49 phút`.
- **Kết quả trên `val`:** `mAP50-95 = 0.1597`, `mAP50 = 0.2909`, `Precision = 0.3937`, `Recall = 0.2762`.
- **Lệnh chạy lại:**
  ```bash
  .venv/bin/python tools/train.py --name base_s0 data=data/nuimages/data.yaml epochs=20 imgsz=640 batch=16 seed=0 optimizer=AdamW lr0=0.002 device=mps
  .venv/bin/python tools/evaluate.py runs/base_s0 --data data/nuimages/data.yaml --preview --device mps
  ```

## 3. Chẩn đoán

![Đường cong huấn luyện base_s0](figures/base_s0_curves.png)

- **Đọc đường cong (`results.csv`):**
  - Không có dấu hiệu overfit: `train/box_loss` (`2.54 → 2.03`) và `val/box_loss` (`3.20 → 1.97`) giảm song song; `val/cls_loss` (`7.40 → 1.72`) vẫn đang giảm ở epoch 18–20.
  - Tuy nhiên, lịch `linear` kéo LR xuống quá sớm (`0.00179 → 0.00012`) trước khi model kịp hội tụ sâu; `mAP50-95` chỉ bật tăng từ `0.130` (epoch 12) lên `0.159` (epoch 16) sau khi `close_mosaic=10` tắt mosaic.
- **Soi ảnh lỗi trên `val` (`runs/_val/base_s0_val/`):**

| Nhãn chuẩn (`val_batch0_labels.jpg`) | Dự đoán `base_s0` (`val_batch0_pred.jpg`) |
|---|---|
| ![Nhãn chuẩn val_batch0](figures/base_s0_val_labels.jpg) | ![Dự đoán base_s0 val_batch0](figures/base_s0_val_pred.jpg) |

  1. **`nuimg_val_00731` & `00730` (mưa + giọt nước kính lái):** Model bắt được `car` gần, nhưng **bỏ sót toàn bộ dãy `barrier` (5 khối)** bên phải do mờ nước mưa và vật thể xếp nối đuôi nhau.
  2. **`nuimg_val_00739` & `00729` (nhầm lẫn lớp xe lớn):** Khối `trailer` lớn bên phải ở `00739` bị nhận nhầm thành `truck (0.9)`; xe `truck` ở `00729` bị nhận nhầm thành `car (0.7)`.
  3. **`nuimg_val_00727` & `00738` (vật thể nhỏ ở xa):** Các `traffic_cone` nhỏ bên lề đường và `pedestrian`/`bicycle` ở xa bị bỏ sót nhiều (`pedestrian` mAP50=0.266, R=0.306; `traffic_cone` mAP50=0.289, R=0.296; `bicycle` R=0.000).
- **Các giả thuyết kiểm được:**
  1. *(H1 – Lịch LR)* Giữ LR ở đỉnh lâu hơn bằng **WSD** (`--schedule wsd --decay 0.2`) sẽ giúp model giảm loss sâu hơn và cải thiện mAP trong cùng 20 epochs.
  2. *(H2 – Độ phân giải)* Tăng `imgsz` từ `640` lên `800` sẽ giữ lại chi tiết pixel cho các vật thể nhỏ (`pedestrian`, `traffic_cone`, `bicycle`) ở xa, qua đó tăng mạnh Recall và `mAP50-95`.
  3. *(H3 – LP-FT)* Đóng băng 10 lớp đầu trong 6 epochs đầu rồi fine-tune toàn bộ với `0.1 × lr0` (`--lpft 6 --freeze-layers 10`) sẽ bảo vệ đặc trưng pretrained COCO khỏi bị phá vỡ khi học trên 600 ảnh.

## 4. Thí nghiệm

Mỗi run chỉ thay đổi **một** yếu tố so với baseline ở cùng `seed=0` (`epochs=20`, `batch=16`, `optimizer=AdamW`, `lr0=0.002`, `device=mps`). Metric chính: `mAP50-95 (val)`, metric phụ: `Recall (val)`.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 (val) | Recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (`imgsz=640`, `linear`) | — | 0.1597 | 0.2762 | 11.49 | Baseline seed 0 |
| `wsd_s0` | `--schedule wsd --decay 0.2` | H1: giữ LR cao lâu hơn giúp hội tụ sâu | 0.1580 | 0.2757 | 11.31 | **Không cải thiện** (−0.0017 mAP50-95; P tăng 0.394→0.513 nhưng R đứng yên, lớp nhỏ dao động) |
| `imgsz800_s0` | `imgsz=800` | H2: tăng phân giải giữ chi tiết vật nhỏ | **0.1820** | **0.3122** | 64.25 | **Cải thiện rõ** (+0.0224 mAP50-95, +0.0359 Recall; `pedestrian` mAP50 0.266→0.341), tốn 5.6× thời gian |
| `lpft_s0` | `--lpft 6 --freeze-layers 10` | H3: tránh làm hỏng đặc trưng pretrained | 0.1497 | 0.2484 | 10.70 | **Thất bại** (−0.0100 mAP50-95, −0.0278 Recall; backbone COCO vốn hợp RGB nên stage 2 LR `0.0002` quá nhỏ cho 14 epochs) |
| `base_s1` | `seed=1` (cấu hình baseline) | Kiểm định ghép cặp | 0.1523 | 0.2720 | 11.76 | Baseline seed 1 |
| `imgsz800_s1` | `imgsz=800`, `seed=1` | Kiểm định ghép cặp | **0.1738** | **0.3322** | 22.82 | **Cải thiện nhất quán** (+0.0215 mAP50-95, +0.0602 Recall) |

![So sánh val mAP50-95 giữa các run](figures/val_bars.png)

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: imgsz800

So sánh ghép cặp trên 2 seed (`seed 0`, `seed 1`) bằng `tools/compare.py`:

```text
$ .venv/bin/python tools/compare.py --a "runs/base_s*" --b "runs/imgsz800_s*" --metric map50_95
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.1597  B 0.1820  B-A +0.0224
  seed 1:  A 0.1523  B 0.1738  B-A +0.0215
mean B-A +0.0219   [min, max] of 2 paired differences [+0.0215, +0.0224] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ .venv/bin/python tools/compare.py --a "runs/base_s*" --b "runs/imgsz800_s*" --metric recall
metric: recall (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.2762  B 0.3122  B-A +0.0359
  seed 1:  A 0.2720  B 0.3322  B-A +0.0602
mean B-A +0.0481   [min, max] of 2 paired differences [+0.0359, +0.0602] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

- **Khoảng min–max:** Cả `mAP50-95` (`[+0.0215, +0.0224]`) và `Recall` (`[+0.0359, +0.0602]`) đều **không cắt 0** và cùng chiều dương trên cả hai seed. Không có sự đánh đổi giữa precision/mAP và recall.
- **Mức độ tin cậy:** Với `n = 2` seed, `sign-flip p = 0.500` nên kết quả cho thấy xu hướng cải thiện rõ rệt và nhất quán theo hướng tăng phân giải cho vật thể nhỏ, nhưng chưa đủ số seed để kết luận ý nghĩa thống kê chặt chẽ (cần ≥ 5 seed để tính CI bootstrap).

## 6. Ngưỡng

![Đường cong P/R/F1 theo ngưỡng của imgsz800_s0](figures/imgsz800_s0_threshold.png)

- Chạy `tools/calibrate.py runs/imgsz800_s0` theo quy tắc tối ưu **F1 trên `val`**:
  - **Ngưỡng chọn trên `val`:** `0.1201` → `Precision = 0.4973` (~0.50), `Recall = 0.3477` (~0.35).
  - **Mặc định thư viện (`0.2503`):** `Precision = 0.6004` (~0.60), `Recall = 0.2464` (~0.25).
- **Lý do cho người dùng ở mục 1:** Với perception xe tự hành, ngưỡng mặc định `0.25` làm tụt Recall xuống chỉ còn `0.25` (bỏ sót 75% vật thể, đặc biệt là người đi bộ và cọc tiêu ở xa). Dùng ngưỡng `0.1201` giúp tăng Recall thêm `+10.1%` tuyệt đối (từ `0.246` lên `0.348`) mà Precision vẫn giữ ở mức `~0.50` — phù hợp để đưa vào tầng tracking/fusion phía sau.

## 7. Test (một lần)

- **Model & ngưỡng đã chốt:** `runs/imgsz800_s0/weights/best.pt` với `threshold = 0.1201` (khóa từ `val`).
- **Số lượt đo trên test:** **1 lần** (theo [`runs/TEST_LOG.txt`](runs/TEST_LOG.txt): `2026-12-04 17:07:26  imgsz800_s0  threshold=0.1201`).
- **Kết quả trên `test` (200 ảnh, 2,381 boxes):**
  - `mAP50-95 = 0.2069` (cao hơn `val`: `0.1820`)
  - `mAP50 = 0.3527` (cao hơn `val`: `0.3325`)
  - `Precision = 0.4402` (thấp hơn `val` tại ngưỡng 0.1201: `0.4973`)
  - `Recall = 0.3830` (cao hơn `val` tại ngưỡng 0.1201: `0.3477`)
- **Giải thích chênh lệch val vs test:** Tập `test` có phân bố số lượng đối tượng khác nhẹ so với `val` (`pedestrian` 643 vs 288, `car` 541 vs 1,242, `barrier` 557 vs 118) và ít cảnh mưa nặng hơn đoạn đầu `validation`, nên `mAP50-95` và `Recall` cao hơn khoảng `+0.025` / `+0.035`, hoàn toàn nằm trong biến động tự nhiên giữa các đoạn đường khác nhau.

## 8. Hạn chế và bước tiếp

- **Hạn chế:** Mới thử trên 2 seed (`n=2`), 20 epochs, `batch=16` và subset 600 ảnh train (`CAM_FRONT`). Một số lớp hiếm như `bicycle` (19 boxes trên val) hoặc `construction_vehicle` (7 boxes trên val) có phương sai rất lớn. Ngoài ra, `imgsz=800` tiêu tốn `9.31 GB` bộ nhớ hợp nhất trên M1 Pro nên thời gian train tăng mạnh (22.8–64.3 phút/run).
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn:**
  1. Bổ sung thêm dữ liệu có nhãn cho các lớp hiếm (`bicycle`, `construction_vehicle`, `trailer`) và các cảnh thời tiết xấu (mưa, ban đêm).
  2. Tăng số epochs lên `40–50` (do loss ở epoch 20 vẫn còn giảm) kết hợp `imgsz=800` hoặc model lớn hơn một chút (`yolo26s.pt`), và chạy **≥ 5 seed ghép cặp** để tính CI bootstrap.
  3. Export sang CoreML/ONNX INT8 và đo latency (ms/ảnh) + độ tụt Recall trên thiết bị biên.

## 9. Cách chạy lại

Môi trường thực nghiệm: macOS (Apple M1 Pro, MPS), Python 3.14.3, PyTorch 2.15.0, Ultralytics 8.4.226.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Tải và chuyển đổi 1,000 ảnh nuImages CAM_FRONT (600/200/200)
python tools/fetch_nuimages.py

# 2. Baseline (seed 0) + chẩn đoán
python tools/train.py --name base_s0 data=data/nuimages/data.yaml epochs=20 imgsz=640 batch=16 seed=0 optimizer=AdamW lr0=0.002 device=mps
python tools/evaluate.py runs/base_s0 --data data/nuimages/data.yaml --preview --device mps
python tools/plots.py runs/base_s0

# 3. Ba kỹ thuật (seed 0)
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/nuimages/data.yaml epochs=20 imgsz=640 batch=16 seed=0 optimizer=AdamW lr0=0.002 device=mps
python tools/evaluate.py runs/wsd_s0 --data data/nuimages/data.yaml --device mps

python tools/train.py --name imgsz800_s0 data=data/nuimages/data.yaml epochs=20 imgsz=800 batch=16 seed=0 optimizer=AdamW lr0=0.002 device=mps
python tools/evaluate.py runs/imgsz800_s0 --data data/nuimages/data.yaml --device mps

python tools/train.py --name lpft_s0 --lpft 6 --freeze-layers 10 data=data/nuimages/data.yaml epochs=20 imgsz=640 batch=16 seed=0 optimizer=AdamW lr0=0.002 device=mps
python tools/evaluate.py runs/lpft_s0 --data data/nuimages/data.yaml --device mps

# 4. Seed 1 cho baseline và cấu hình chốt + so sánh ghép cặp + ngưỡng + test 1 lần
python tools/train.py --name base_s1 data=data/nuimages/data.yaml epochs=20 imgsz=640 batch=16 seed=1 optimizer=AdamW lr0=0.002 device=mps
python tools/evaluate.py runs/base_s1 --data data/nuimages/data.yaml --device mps

python tools/train.py --name imgsz800_s1 data=data/nuimages/data.yaml epochs=20 imgsz=800 batch=16 seed=1 optimizer=AdamW lr0=0.002 device=mps
python tools/evaluate.py runs/imgsz800_s1 --data data/nuimages/data.yaml --device mps

python tools/compare.py --a "runs/base_s*" --b "runs/imgsz800_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/imgsz800_s*" --metric recall
python tools/plots.py runs/base_s0 runs/base_s1 runs/wsd_s0 runs/lpft_s0 runs/imgsz800_s0 runs/imgsz800_s1 --bars --out runs/val_bars.png
python tools/calibrate.py runs/imgsz800_s0
python tools/evaluate.py runs/imgsz800_s0 --data data/nuimages/data.yaml --split test --final --device mps
python verify.py
```
