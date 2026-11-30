"""Cấu hình và hàm dùng chung cho Day16 · Đề A (tìm ảnh có người nhỏ bị bỏ sót).

Mọi tham số được chốt ở đây TRƯỚC khi mở nhãn kho ứng viên.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_ANN = DATA / "raw" / "annotations" / "instances_val2017.json"
IMG_DIR = DATA / "images"
SPLIT_CSV = DATA / "split.csv"
SEALED_GT = DATA / "gt_sealed" / "person_gt.json"  # chỉ 04_evaluate.py được đọc với ảnh pool
PRED_DIR = ROOT / "outputs" / "predictions"
OUT = ROOT / "outputs"
EVID = ROOT / "evidence"
MODELS = ROOT / "models"

# --- Giao thức (chốt trước khi đo) ---
SEED = 16                 # seed lấy mẫu kho + chia tập + baseline
N_DEV = 50                # ảnh dùng để phát triển phương pháp
N_POOL = 150              # kho ứng viên
K = 20                    # số ảnh mỗi cách được chọn
BASELINE_EXTRA_SEEDS = [17, 18, 19, 20]  # thử thách bổ sung: nhiều lần chạy baseline

PERSON_COCO_ID = 1
SMALL_AREA = 32 * 32      # người nhỏ = diện tích mask COCO < 32^2 px (định nghĩa 'small' của COCO)
CONF_THR = 0.25           # ngưỡng tin cậy để coi một dự đoán là "phát hiện"
IOU_THR = 0.50            # ngưỡng IoU để coi người đã được phát hiện
LOW_CONF = 0.05           # ngưỡng dưới khi đếm box tin cậy thấp (tín hiệu xếp hạng)
PRED_SMALL_BOX = 48 * 48  # box dự đoán "nhỏ" khi xếp hạng (không dùng nhãn)

TARGET_MODEL = "yolo26n"  # detector đang được đánh giá
HELPER_MODEL = "yolo26s"  # detector phụ dùng cho tín hiệu bất đồng
IMGSZ = 640


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def xywh_to_xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def missed_small_persons(gt_list, preds):
    """Trả về danh sách người nhỏ (không crowd) mà detector bỏ sót.

    Một người nhỏ được coi là đã phát hiện nếu có box dự đoán conf >= CONF_THR với IoU >= IOU_THR
    (ghép tham lam theo conf giảm dần, mỗi dự đoán chỉ ghép một nhãn).
    """
    dets = sorted([p for p in preds if p["conf"] >= CONF_THR], key=lambda p: -p["conf"])
    gts = [g for g in gt_list if not g["iscrowd"]]
    used_gt = set()
    for d in dets:  # ghép với mọi người (lớn lẫn nhỏ) để box của người lớn không bị tính cho người nhỏ
        best, best_iou = None, IOU_THR
        for j, g in enumerate(gts):
            if j in used_gt:
                continue
            v = iou_xyxy(d["xyxy"], xywh_to_xyxy(g["bbox_xywh"]))
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used_gt.add(best)
    return [g for j, g in enumerate(gts) if g["area"] < SMALL_AREA and j not in used_gt]


def has_target_failure(gt_list, preds) -> bool:
    return len(missed_small_persons(gt_list, preds)) > 0


def read_split():
    import csv
    with open(SPLIT_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))
