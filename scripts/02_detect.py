"""Bước 2: chạy 2 detector (yolo26n = mô hình đang đánh giá, yolo26s = mô hình phụ) trên 200 ảnh.

Lưu mọi box `person` có conf >= 0.01 để bước sau tự áp ngưỡng.
Chạy: python scripts/02_detect.py
"""
from __future__ import annotations

from ultralytics import YOLO

from common import (HELPER_MODEL, IMG_DIR, IMGSZ, MODELS, PRED_DIR, TARGET_MODEL,
                    read_split, save_json)


def main():
    rows = read_split()
    for name in (TARGET_MODEL, HELPER_MODEL):
        model = YOLO(str(MODELS / f"{name}.pt"))
        person_cls = [k for k, v in model.names.items() if v == "person"][0]
        out = {}
        for r in rows:
            res = model.predict(str(IMG_DIR / r["file_name"]), conf=0.01, imgsz=IMGSZ,
                                classes=[person_cls], device="cpu", verbose=False)[0]
            out[r["sample_id"]] = [
                {"xyxy": [round(float(v), 2) for v in b.xyxy[0].tolist()],
                 "conf": round(float(b.conf[0]), 4)}
                for b in res.boxes
            ]
        save_json(out, PRED_DIR / f"{name}.json")
        print(name, "xong", len(out), "ảnh")


if __name__ == "__main__":
    main()
