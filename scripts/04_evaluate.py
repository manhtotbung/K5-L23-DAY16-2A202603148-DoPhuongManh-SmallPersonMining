"""Bước 4: Mở nhãn pool SAU KHI danh sách đã khóa cứng, xác minh từng ảnh, ghi bằng chứng và ảnh minh họa.

Phụ trách: Nguyễn Thị Minh Trang (MSSV: 2A202603107) - Nhóm Đề A
Nhiệm vụ:
- Xác minh tỷ lệ ảnh có lỗi mục tiêu (ít nhất 1 người nhỏ bị yolo26n bỏ sót ở conf >= 0.25, IoU >= 0.50).
- Chạy ablation study (tách riêng tín hiệu bất đồng `dis` và tin cậy thấp `low`).
- Đo phương sai đối chứng baseline trên 5 seed ngẫu nhiên (seed 16-20).
- Xuất file bằng chứng chuẩn `evidence/selected.csv` và sinh 6 ảnh minh họa trong `evidence/figures/`.

Chạy: python scripts/04_evaluate.py
"""
from __future__ import annotations

import csv
import statistics

from PIL import Image, ImageDraw

from common import (CONF_THR, EVID, IMG_DIR, OUT, PRED_DIR, ROOT, SEALED_GT, SMALL_AREA,
                    TARGET_MODEL, has_target_failure, load_json, missed_small_persons,
                    read_split, save_json, xywh_to_xyxy)

FIG_DIR = EVID / "figures"


def draw(sid, file_name, gt, preds, title, out_path):
    """Vẽ bounding box minh họa theo 3 màu quy ước:
    - Xanh dương: box dự đoán của yolo26n với conf >= CONF_THR (0.25).
    - Xanh lá: người nhỏ (diện tích < 1024 px) đã được mô hình phát hiện thành công.
    - Đỏ: người nhỏ bị mô hình bỏ sót (False Negative).
    """
    im = Image.open(IMG_DIR / file_name).convert("RGB")
    d = ImageDraw.Draw(im)
    missed = {id(g) for g in missed_small_persons(gt, preds)}
    for p in preds:
        if p["conf"] >= CONF_THR:
            d.rectangle(p["xyxy"], outline=(0, 120, 255), width=2)
    for g in gt:
        if g["iscrowd"] or g["area"] >= SMALL_AREA:
            continue
        color = (255, 0, 0) if id(g) in missed else (0, 200, 0)
        x1, y1, x2, y2 = xywh_to_xyxy(g["bbox_xywh"])
        d.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=color, width=3)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    d.text((5, 5), title, fill=(255, 255, 255))
    im.save(out_path, quality=90)


def main():
    # 1. Đọc danh sách đã khóa cứng từ bước 3 (đảm bảo không nhìn trước nhãn)
    locked = load_json(OUT / "locked_selection.json")
    split = {r["sample_id"]: r for r in read_split()}
    
    # 2. Mở nhãn ground-truth đã niêm phong và file dự đoán của detector mục tiêu
    gt_all = load_json(SEALED_GT)
    preds = load_json(PRED_DIR / f"{TARGET_MODEL}.json")
    with open(ROOT / "data_manifest.csv", encoding="utf-8") as f:
        share = {r["sample_id"]: r["share_allowed"] for r in csv.DictReader(f)}

    # 3. Đánh giá lỗi mục tiêu trên toàn bộ 150 ảnh thuộc kho pool
    pool = [s for s, r in split.items() if r["role"] == "pool"]
    pos = {s: has_target_failure(gt_all[s], preds[s]) for s in pool}
    n_missed = {s: len(missed_small_persons(gt_all[s], preds[s])) for s in pool}

    # 4. Tính toán kết quả cho từng phương pháp, bao gồm cả các nhánh ablation và 5 seed baseline
    results = {"pool_base_rate": [sum(pos.values()), len(pool)], "methods": {}}
    for name, ids in locked["lists"].items():
        hits = sum(pos[s] for s in ids)
        results["methods"][name] = {
            "hits": hits,
            "k": len(ids),
            "rate": round(hits / len(ids), 4),
            "missed_small_persons": sum(n_missed[s] for s in ids)
        }
        
    # Tính trung bình và độ lệch chuẩn của 5 seed baseline (seed 16 đến 20)
    base_runs = [v["rate"] for k, v in results["methods"].items() if k.startswith("baseline")]
    results["baseline_5_seeds"] = {
        "mean": round(statistics.mean(base_runs), 4),
        "stdev": round(statistics.stdev(base_runs), 4),
        "runs": base_runs
    }
    b, p = results["methods"]["baseline"], results["methods"]["proposed"]
    results["diff_pp"] = round(100 * (p["rate"] - b["rate"]), 1)
    save_json(results, OUT / "results.json")

    # --- Ảnh minh họa: chỉ dùng ảnh share_allowed=yes ---
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figs = {}
    prop = locked["lists"]["proposed"]
    picks = [s for s in prop if pos[s] and share[s] == "yes"][:3] + \
            [s for s in prop if not pos[s] and share[s] == "yes"][:2] + \
            [s for s in locked["lists"]["baseline"] if share[s] == "yes" and s not in prop][:1]
    for s in picks:
        tag = ("proposed" if s in prop else "baseline") + ("_DUNG" if pos[s] else "_SAI")
        out = FIG_DIR / f"{tag}_{s}.jpg"
        title = f"{s} | {tag} | sot {n_missed[s]} nguoi nho (do=sot, xanh la=da phat hien, xanh duong=yolo26n)"
        draw(s, split[s]["file_name"], gt_all[s], preds[s], title, out)
        figs[s] = out.relative_to(ROOT).as_posix()

    # --- evidence/selected.csv (chỉ baseline seed 16 và proposed) ---
    with open(EVID / "selected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "rank", "sample_id", "verified", "reference"])
        for m in ("baseline", "proposed"):
            for i, s in enumerate(locked["lists"][m], start=1):
                w.writerow([m, i, s, "true" if pos[s] else "false", figs.get(s, "outputs/per_image.csv")])

    # --- bảng chi tiết từng ảnh pool ---
    with open(OUT / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "in_baseline", "in_proposed", "dis", "low", "small_gt", "missed_small", "verified"])
        for s in pool:
            fe = locked["pool_features"][s]
            small = sum(1 for g in gt_all[s] if not g["iscrowd"] and g["area"] < SMALL_AREA)
            w.writerow([s, s in locked["lists"]["baseline"], s in prop, fe["dis"], fe["low"], small,
                        n_missed[s], str(pos[s]).lower()])

    # --- tóm tắt ---
    lines = ["| Cách | Ảnh có lỗi / K | Tỷ lệ | Số người nhỏ bị sót |", "|---|---|---|---|"]
    for name, v in results["methods"].items():
        lines.append(f"| {name} | {v['hits']}/{v['k']} | {100*v['rate']:.0f}% | {v['missed_small_persons']} |")
    bs = results["baseline_5_seeds"]
    lines += ["", f"Tỷ lệ nền của pool: {results['pool_base_rate'][0]}/{results['pool_base_rate'][1]}",
              f"Baseline 5 seed: trung bình {100*bs['mean']:.1f}% ± {100*bs['stdev']:.1f}%",
              f"Chênh lệch proposed − baseline(seed 16): {results['diff_pp']:+.1f} điểm phần trăm",
              "", "Ảnh minh họa:"] + [f"- {v}" for v in figs.values()]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
