"""Bước 3: xếp hạng ảnh KHÔNG dùng nhãn, chọn K ảnh cho baseline và proposed, rồi khóa danh sách.

- Tín hiệu `dis` (bất đồng mô hình): số box người nhỏ yolo26s thấy (conf >= 0.25) mà yolo26n không có
  box conf >= 0.25 nào trùng (IoU >= 0.5).
- Tín hiệu `low` (gần ngưỡng): số box người nhỏ của yolo26n có 0.05 <= conf < 0.25.
- score = dis + w * low. Trọng số w được chọn trên tập DEV (được phép mở nhãn dev).
Nhãn pool KHÔNG được đọc ở bước này.
Chạy: python scripts/03_rank.py
"""
from __future__ import annotations

import random

from common import (BASELINE_EXTRA_SEEDS, CONF_THR, HELPER_MODEL, IOU_THR, K, LOW_CONF, OUT,
                    PRED_DIR, PRED_SMALL_BOX, SEALED_GT, SEED, TARGET_MODEL, box_area,
                    has_target_failure, iou_xyxy, load_json, read_split, save_json)

W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
K_DEV = 10


def features(tp, hp):
    t_det = [p for p in tp if p["conf"] >= CONF_THR]
    dis = sum(1 for h in hp
              if h["conf"] >= CONF_THR and box_area(h["xyxy"]) < PRED_SMALL_BOX
              and not any(iou_xyxy(h["xyxy"], t["xyxy"]) >= IOU_THR for t in t_det))
    low_boxes = [p for p in tp if LOW_CONF <= p["conf"] < CONF_THR and box_area(p["xyxy"]) < PRED_SMALL_BOX]
    return {"dis": dis, "low": len(low_boxes), "low_conf_sum": round(sum(p["conf"] for p in low_boxes), 4)}


def rank(ids, feats, w_dis, w_low):
    def key(s):
        f = feats[s]
        return (-(w_dis * f["dis"] + w_low * f["low"]), -f["low_conf_sum"], s)
    return sorted(ids, key=key)


def main():
    split = read_split()
    dev = [r["sample_id"] for r in split if r["role"] == "dev"]
    pool = [r["sample_id"] for r in split if r["role"] == "pool"]
    tp, hp = load_json(PRED_DIR / f"{TARGET_MODEL}.json"), load_json(PRED_DIR / f"{HELPER_MODEL}.json")
    feats = {s: features(tp[s], hp[s]) for s in dev + pool}

    # --- Chỉnh trọng số trên DEV (chỉ mở nhãn dev) ---
    gt_all = load_json(SEALED_GT)
    gt_dev = {s: gt_all[s] for s in dev}
    del gt_all  # không giữ nhãn pool trong bộ nhớ
    dev_pos = {s: has_target_failure(gt_dev[s], tp[s]) for s in dev}
    tuning = []
    for w in W_GRID:
        top = rank(dev, feats, 1.0, w)[:K_DEV]
        tuning.append({"w_low": w, "hits": sum(dev_pos[s] for s in top), "k": K_DEV})
    best_w = max(tuning, key=lambda t: (t["hits"], -abs(t["w_low"] - 0.5)))["w_low"]
    print("Dev base rate:", sum(dev_pos.values()), "/", len(dev))
    print("Tuning:", tuning, "-> w_low =", best_w)

    # --- Chọn trên POOL (không dùng nhãn) ---
    lists = {
        "baseline": random.Random(SEED).sample(pool, K),
        "proposed": rank(pool, feats, 1.0, best_w)[:K],
        # ablation (thử thách bổ sung)
        "ablation_dis_only": rank(pool, feats, 1.0, 0.0)[:K],
        "ablation_low_only": rank(pool, feats, 0.0, 1.0)[:K],
    }
    for sd in BASELINE_EXTRA_SEEDS:
        lists[f"baseline_seed{sd}"] = random.Random(sd).sample(pool, K)

    locked = {
        "protocol": {"seed": SEED, "k": K, "conf_thr": CONF_THR, "iou_thr": IOU_THR, "low_conf": LOW_CONF,
                     "pred_small_box": PRED_SMALL_BOX, "w_dis": 1.0, "w_low": best_w,
                     "target_model": TARGET_MODEL, "helper_model": HELPER_MODEL},
        "dev_base_rate": [sum(dev_pos.values()), len(dev)],
        "dev_tuning": tuning,
        "lists": lists,
        "pool_features": {s: feats[s] for s in pool},
    }
    save_json(locked, OUT / "locked_selection.json")
    print("Đã khóa danh sách ->", OUT / "locked_selection.json")


if __name__ == "__main__":
    main()
