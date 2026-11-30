# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

PoC so sánh hai cách chọn **K = 20** ảnh từ cùng một kho ứng viên 150 ảnh COCO val2017, nhằm tìm ảnh có người nhỏ mà detector `yolo26n` bỏ sót:

- **Baseline:** chọn ngẫu nhiên, seed 16.
- **Proposed:** xếp hạng không dùng nhãn, dựa trên bất đồng giữa hai mô hình và các box tin cậy thấp.

| Cách | Ảnh có lỗi mục tiêu / K | Tỷ lệ |
|---|---|---|
| Baseline (ngẫu nhiên, seed 16) | **4/20** | 20% |
| Proposed | **17/20** | 85% |
| **Chênh lệch** | | **+65 điểm phần trăm** |

Tỷ lệ nền của kho là 49/150 (32,7%). Chạy baseline với 5 seed (16–20) cho trung bình **35,0% ± 17,0%**. So với trung bình này, proposed vẫn cao hơn **+50 điểm %**. Chi tiết ở `outputs/results.md`.

## Cấu trúc bài nộp

| Đường dẫn | Nội dung |
|---|---|
| `submission.json` | Giao thức thử nghiệm |
| `data_manifest.csv` | 200 ảnh: nguồn, giấy phép, checksum, vai trò dev/pool |
| `evidence/selected.csv` | 20 ảnh baseline + 20 ảnh proposed, kèm kết quả xác minh |
| `evidence/figures/` | 6 ảnh minh họa (đúng và sai), chỉ dùng ảnh có `share_allowed=yes` |
| `outputs/locked_selection.json` | Danh sách đã khóa **trước** khi mở nhãn pool, kèm tham số và kết quả chỉnh trên dev |
| `outputs/results.json`, `outputs/results.md` | Kết quả, ablation, nhiều seed |
| `outputs/per_image.csv` | Tín hiệu xếp hạng và kết quả xác minh của từng ảnh pool |
| `outputs/predictions/` | Box person của yolo26n và yolo26s (conf ≥ 0,01) |
| `scripts/01..04_*.py` | Mã chạy lại; `scripts/common.py` chứa mọi tham số đã chốt |

Không đính kèm ảnh gốc (`data/images/`), file nhãn COCO và weights YOLO. Người chấm tải lại theo hướng dẫn ở mục "Cài đặt và chạy lại".

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

**Phạm vi.** Nhóm mô hình báo rằng detector thường bỏ sót người ở xa hoặc người nhỏ. Detector được đánh giá là Ultralytics `yolo26n`, mô hình đã dùng ở Day08. Nhóm muốn tìm, trong một kho chưa gán nhãn, những ảnh có khả năng chứa đúng loại lỗi này để ưu tiên gán nhãn và thu thêm.

**Giả thuyết.** Có thể phát hiện ảnh chứa người nhỏ bị bỏ sót mà không cần nhãn, dựa trên hai tín hiệu:
1. **Bất đồng mô hình** (`dis`): mô hình lớn hơn `yolo26s` phát hiện người nhỏ (box < 48×48 px, conf ≥ 0,25), nhưng `yolo26n` không có box nào trùng ở IoU ≥ 0,5. Ý tưởng này giống *query-by-committee* trong active learning: chỗ các mô hình bất đồng thường là chỗ mô hình yếu sai.
2. **Box gần ngưỡng** (`low`): số box person nhỏ mà `yolo26n` dự đoán với 0,05 ≤ conf < 0,25. Ở ngưỡng vận hành 0,25 những box này bị cắt bỏ, nên chúng gợi ý người có thật nhưng mô hình không đủ tự tin.

Điểm xếp hạng: `score = dis + w · low`. Khi bằng điểm, ưu tiên ảnh có tổng conf của các box gần ngưỡng cao hơn, rồi đến `sample_id`. Trọng số `w` được chọn trên tập dev.

**Tài liệu đã đọc**
- COCO Detection Evaluation (cocodataset.org/#detection-eval): định nghĩa vật thể *small* là diện tích < 32² px. Nhóm dùng đúng định nghĩa này cho "người nhỏ".
- B. Settles, *Active Learning Literature Survey*, Univ. Wisconsin–Madison, 2009, mục Query-by-Committee: cơ sở cho tín hiệu bất đồng giữa các mô hình.
- Ultralytics YOLO docs (Predict mode, tham số `conf`, `imgsz`, `classes`): cách lấy box tin cậy thấp để làm tín hiệu.

**Lý do chọn phương pháp.** Không cần huấn luyện, không cần GPU. Cả hai mô hình đã có sẵn từ Day08. Tín hiệu giải thích được: với mỗi ảnh có thể chỉ ra box nào gây điểm cao.

### Dữ liệu và quyền sử dụng

- **Nguồn:** COCO 2017 val (cocodataset.org), file `instances_val2017.json` và ảnh tải lẻ từ `images.cocodataset.org/val2017/`. Truy cập ngày 2026-11-30.
- **Lý do chọn:** COCO có nhãn person kèm diện tích mask, nên xác minh "người nhỏ bị bỏ sót" một cách khách quan. Mỗi ảnh có URL giấy phép riêng. Phù hợp gợi ý của slide Day16 (dùng một phần COCO 2017).
- **Lấy mẫu và chia tập:** lấy ngẫu nhiên (seed 16) 200 ảnh trong số các ảnh val2017 có ít nhất một nhãn person. 50 ảnh đầu là `dev`, dùng để chọn `w`. 150 ảnh còn lại là `pool`. Mỗi ảnh COCO là một ảnh Flickr độc lập nên `group_id = scene-<image_id>`; dev và pool không có ảnh chung. Không có tập `train` vì không huấn luyện.
- **Giả lập kho chưa gán nhãn:** `01_prepare_data.py` tách nhãn ra `data/gt_sealed/person_gt.json`. `03_rank.py` chỉ đọc nhãn của ảnh dev, rồi khóa danh sách vào `outputs/locked_selection.json`. Chỉ `04_evaluate.py` mở nhãn pool.
- **Quyền:**
  - Ảnh thuộc các giấy phép Flickr Creative Commons ghi trong COCO: BY-NC-ND 59, BY-NC-SA 54, BY 39, BY-SA 21, BY-NC 17, BY-ND 8, "No known copyright restrictions" 2.
  - Nhãn COCO theo CC BY 4.0. Mục đích dùng là lab học tập phi thương mại, nên `rights_status=allowed`.
  - 67 ảnh có điều khoản NoDerivs được đặt `share_allowed=review`: vẽ box lên ảnh có thể bị coi là tác phẩm phái sinh nên không dùng làm minh họa. 133 ảnh còn lại `share_allowed=yes`, chia sẻ kèm ghi công theo `source_url`.
  - Weights `yolo26n.pt` và `yolo26s.pt` của Ultralytics theo giấy phép AGPL-3.0, dùng cho mục đích học tập.
- **Giới hạn:** kho chỉ gồm ảnh *có người*, nên tỷ lệ nền cao hơn một kho thực tế. 150 ảnh là ít, khoảng tin cậy của tỷ lệ còn rộng. Nhãn COCO có thể thiếu người rất nhỏ ở hậu cảnh.

### Cài đặt và chạy lại

Môi trường đã chạy: Python 3.11.9, Windows 11, CPU. Phiên bản thư viện: `ultralytics 8.4.208`, `torch 2.8.0+cpu`, `torchvision 0.23.0+cpu`, `pillow 12.2.0`, `numpy 2.4.5` (xem `requirements.txt`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# 1) Tải annotations_trainval2017.zip (cocodataset.org), giải nén annotations/instances_val2017.json vào data/raw/
# 2) Đặt yolo26n.pt và yolo26s.pt (Ultralytics) vào models/
.\run_all.ps1
```

Các bước:

| Bước | Script | Việc làm | Đầu ra |
|---|---|---|---|
| 1 | `01_prepare_data.py` | Chọn 200 ảnh, chia dev/pool, tải ảnh, tính sha256, tách nhãn | `data_manifest.csv`, `data/split.csv`, `data/gt_sealed/` |
| 2 | `02_detect.py` | Chạy yolo26n và yolo26s (imgsz 640, conf 0,01, chỉ lớp person) | `outputs/predictions/*.json` |
| 3 | `03_rank.py` | Chọn `w` trên dev, xếp hạng pool, khóa danh sách | `outputs/locked_selection.json` |
| 4 | `04_evaluate.py` | Mở nhãn pool, xác minh, vẽ minh họa | `evidence/selected.csv`, `outputs/results.*`, `evidence/figures/` |

Bước 2 mất khoảng 1–2 phút trên CPU. **Bước demo chạy lại nhanh** là `python scripts/03_rank.py` rồi `python scripts/04_evaluate.py` (vài giây), cho lại đúng các số trên vì mọi bước đều tất định hoặc có seed.

Tham số đã chốt (`scripts/common.py`): seed 16, K 20, conf 0,25, IoU 0,50, người nhỏ < 32² px (theo diện tích mask), box dự đoán nhỏ < 48² px, ngưỡng tin cậy thấp 0,05.

### Đối chứng và kết quả

**Điều kiện so sánh.** Cùng kho 150 ảnh, cùng K = 20, cùng quy tắc xác minh. Đơn vị đếm là **ảnh**: ảnh được tính là có lỗi nếu có ít nhất một người nhỏ bị yolo26n bỏ sót. Ba ảnh xuất hiện trong cả hai danh sách (`203389`, `565778`, `429109`) có cùng kết quả xác minh ở cả hai.

**Chọn `w` trên dev** (K_dev = 10, tỷ lệ nền dev 13/50):

| w | 0 | 0,25 | 0,5 | 1 | 2 |
|---|---|---|---|---|---|
| Ảnh có lỗi / 10 | 9 | 9 | 10 | 10 | 10 |

Ba giá trị 0,5, 1 và 2 bằng nhau trên dev. Nhóm chọn `w = 0,5`, mức nhỏ nhất đạt tối đa, để tín hiệu bất đồng giữ vai trò chính như giả thuyết.

**Kết quả trên pool** (`outputs/results.md`):

| Cách | Ảnh có lỗi / K | Tỷ lệ | Tổng số người nhỏ bị sót trong K ảnh |
|---|---|---|---|
| Baseline ngẫu nhiên (seed 16) | 4/20 | 20% | 12 |
| **Proposed** (`dis + 0,5·low`) | **17/20** | **85%** | **76** |
| Ablation: chỉ `dis` | 17/20 | 85% | 66 |
| Ablation: chỉ `low` | 18/20 | 90% | 76 |
| Baseline seed 17 / 18 / 19 / 20 | 5/20 · 12/20 · 5/20 · 9/20 | 25% · 60% · 25% · 45% | 17 · 34 · 19 · 29 |

- Chênh lệch proposed − baseline (seed 16): **+65 điểm %**. So với trung bình 5 seed baseline (35,0%): **+50 điểm %**.
- Seed 16 cho baseline thấp hơn trung bình. Vì vậy nhóm báo cả kết quả nhiều seed để tránh phóng đại mức cải thiện.
- Bằng chứng: `evidence/selected.csv` (cột `verified`), `outputs/per_image.csv`, `outputs/locked_selection.json`.

**Minh họa** (`evidence/figures/`). Ảnh gốc là ảnh Flickr trong COCO. Tác giả, giấy phép và liên kết gốc của từng ảnh xem cột `source_url` và `license_ref` trong `data_manifest.csv`, theo `sample_id` ghi trong tên file. Ảnh đã được vẽ thêm box. Đỏ = người nhỏ bị bỏ sót, xanh lá = người nhỏ đã phát hiện, xanh dương = box yolo26n với conf ≥ 0,25.

| Ảnh | Cách | Kết quả |
|---|---|---|
| `proposed_DUNG_coco-000000037689.jpg` | proposed | Đúng: dãy người xem dọc đường trượt tuyết, sót 8 người nhỏ |
| `proposed_DUNG_coco-000000087038.jpg` | proposed | Đúng: sót 8 người nhỏ |
| `proposed_DUNG_coco-000000065798.jpg` | proposed | Đúng: sót 9 người nhỏ |
| `proposed_SAI_coco-000000203389.jpg` | proposed, cũng có trong baseline | Sai: cận cảnh nhóm người, không có người nhỏ |
| `proposed_SAI_coco-000000433103.jpg` | proposed | Sai: lớp học đông người, người nhỏ duy nhất đã được phát hiện |
| `baseline_SAI_coco-000000252294.jpg` | baseline | Sai: ảnh ngẫu nhiên không có lỗi mục tiêu |

### Phân tích lỗi và bước tiếp theo

*(Phần việc do Nguyễn Thị Minh Trang thực hiện dựa trên kết quả chạy script `04_evaluate.py`)*

**Ca sai 1: cảnh đông người chụp gần** (`203389`, `433103`, `054593`).
- Các box có conf thấp và các box chỉ yolo26s thấy thường là *mảnh* của người lớn bị che khuất, người bị cắt ở mép ảnh, hoặc phản chiếu. Chúng không phải người nhỏ trong nhãn ground truth COCO.
- Vì các box dự đoán nhỏ hơn 48² px nên vẫn được bộ lọc tính vào `low` và `dis`. Nói cách khác, tín hiệu đo "độ lộn xộn/phức tạp của cảnh", không chỉ đo riêng người nhỏ.
- Hướng xử lý: loại bỏ các box nằm phần lớn bên trong một box người lớn đã phát hiện (containment filter), hoặc bổ sung ràng buộc tỷ lệ khung hình (chiều cao / chiều rộng) của người đứng.

**Ca sai 2: lỗi định vị bị tính là bỏ sót** (`037689`).
- Vận động viên ở giữa ảnh có box yolo26n (xanh dương) bao quanh, nhưng box quá rộng so với nhãn nên IoU < 0,5 và vẫn bị thuật toán tính là "bỏ sót" (False Negative).
- Như vậy định nghĩa lỗi gộp chung *bỏ sót hoàn toàn* với *định vị kém*. Đối với vật thể nhỏ, chỉ cần lệch vài pixel đã làm IoU tụt xuống dưới ngưỡng 0,5.
- Hướng kiểm chứng: báo cáo thêm kết quả ở ngưỡng IoU 0,3 để tách bạch giữa lỗi phân loại bỏ sót và lỗi định vị bounding box.

**Giới hạn thực nghiệm**
- Ablation cho thấy tín hiệu `low` đứng riêng đạt 18/20, nhỉnh hơn kết hợp 17/20. Trên tập dev cũng không phân biệt được các giá trị `w`. Với kho ứng viên 150 ảnh, mức chênh lệch 1 ảnh nằm trong khoảng nhiễu thống kê, nên **chưa thể kết luận chắc chắn** tín hiệu bất đồng có giá trị độc lập. Tuy nhiên, nếu chỉ dùng `dis` thì gom được ít người bị sót hơn (66 so với 76 người).
- Phương sai của baseline ngẫu nhiên khá lớn (dao động từ 20% đến 60% qua 5 seed, trung bình 35,0% ± 17,0%), do đó cần mở rộng kho dữ liệu lớn hơn để ước lượng khoảng tin cậy của mức chênh lệch chặt chẽ hơn.
- Nhãn gốc COCO có thể bỏ sót người rất nhỏ ở hậu cảnh xa. Khi đó ảnh bị đánh nhãn `false` dù mô hình thực tế đã phát hiện đúng ca lỗi, vì vậy cần rà soát thủ công các ca `false` có điểm bất đồng cao (`dis > 0`).

**Bước tiếp theo:** mở rộng kho ứng viên lên khoảng 1.000 ảnh và bổ sung thêm ảnh không có người (negative scenes); thử nghiệm thêm tín hiệu từ ảnh phóng to (chạy lại detector trên ảnh tile crop ×2); kiểm tra thủ công các ca `false` để định lượng tỷ lệ thiếu nhãn của tập dữ liệu gốc.

### Demo và đóng góp

| Thành viên | Việc làm |
|---|---|
| Đỗ Phương Mạnh (2A202603148) | Đọc tài liệu, thiết kế giao thức (định nghĩa lỗi, ngưỡng, K, cách chia tập), viết `scripts/common.py` và `scripts/03_rank.py` (tín hiệu xếp hạng, chỉnh `w` trên dev, khóa danh sách), tổng hợp báo cáo |
| Lương Đức Mạnh (2A202603155) | Chọn nguồn dữ liệu, kiểm giấy phép từng ảnh, viết `scripts/01_prepare_data.py` (lấy mẫu, chia dev/pool, tách nhãn, `data_manifest.csv`) và `scripts/02_detect.py` (chạy yolo26n/yolo26s), viết mục Dữ liệu và quyền sử dụng |
| Nguyễn Thị Minh Trang (2A202603107) | Viết `scripts/04_evaluate.py` (xác minh sau khi mở nhãn, `evidence/selected.csv`, ảnh minh họa), chạy ablation và baseline 5 seed, phân tích ca sai, viết mục Phân tích lỗi |

**Bước demo:** chạy `python scripts/03_rank.py` và `python scripts/04_evaluate.py`, rồi mở `outputs/locked_selection.json` để chỉ ra rằng danh sách đã khóa trước khi mở nhãn. Sau đó mở `evidence/figures/proposed_SAI_coco-000000433103.jpg` để giải thích ca sai: cảnh đông người tạo nhiều box nhỏ tin cậy thấp, nhưng không có người nhỏ nào bị bỏ sót.

**Thử thách bổ sung:**
- Ablation từng tín hiệu.
- Baseline chạy 5 seed.

Cả hai có trong `outputs/results.json` và bảng kết quả ở trên.
