"""Bước 1: chọn 200 ảnh COCO val2017 có người, chia dev/pool, tải ảnh, ghi manifest.

Nhãn được tách ra `data/gt_sealed/` để bước xếp hạng không đọc được.
Chạy: python scripts/01_prepare_data.py
"""
from __future__ import annotations

import csv
import hashlib
import random
import time
import urllib.request
from collections import defaultdict
from datetime import date

from common import (DATA, IMG_DIR, N_DEV, N_POOL, PERSON_COCO_ID, RAW_ANN, ROOT,
                    SEALED_GT, SEED, SPLIT_CSV, load_json, save_json)

CHECKED_BY = "Luong Duc Manh"


def main():
    coco = load_json(RAW_ANN)
    lic = {l["id"]: l for l in coco["licenses"]}
    imgs = {im["id"]: im for im in coco["images"]}
    persons = defaultdict(list)
    for a in coco["annotations"]:
        if a["category_id"] == PERSON_COCO_ID:
            persons[a["image_id"]].append(a)

    cand = sorted(persons)  # mọi ảnh có ít nhất 1 nhãn person
    rng = random.Random(SEED)
    chosen = rng.sample(cand, N_DEV + N_POOL)
    roles = ["dev"] * N_DEV + ["pool"] * N_POOL  # chia ngay theo thứ tự đã xáo

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    split_rows, manifest_rows, gt = [], [], {}
    for idx, (iid, role) in enumerate(zip(chosen, roles), start=1):
        im = imgs[iid]
        sid = f"coco-{iid:012d}"
        path = IMG_DIR / im["file_name"]
        if not path.exists():
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(im["coco_url"], path)
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", sid, e)
                    time.sleep(2)
            if not path.exists():
                raise RuntimeError(f"Không thể tải ảnh {sid} từ {im['coco_url']}")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        l = lic[im["license"]]
        # CC *-ND (id 3, 6): không cho phép tác phẩm phái sinh -> không chia sẻ ảnh vẽ box
        share = "review" if im["license"] in (3, 6) else "yes"
        split_rows.append({"sample_id": sid, "file_name": im["file_name"], "role": role,
                           "width": im["width"], "height": im["height"]})
        manifest_rows.append({
            "sample_id": sid,
            "source_name": "COCO 2017 val (Flickr)",
            "source_url": im["flickr_url"] or im["coco_url"],
            "source_version": "2017",
            "source_item_id": str(iid),
            "access_date": today,
            "license_ref": f"{l['name']} ({l['url']}); nhãn COCO CC BY 4.0",
            "rights_status": "allowed",
            "approved_use": "lab hoc tap phi thuong mai",
            "rights_checked_on": today,
            "rights_checked_by": CHECKED_BY,
            "share_allowed": share,
            "transformations": "none",
            "checksum": f"sha256:{sha}",
            "role": role,
            # Mỗi ảnh COCO là một ảnh Flickr độc lập -> coi là một cảnh riêng
            "group_id": f"scene-{iid}",
        })
        gt[sid] = [{"bbox_xywh": a["bbox"], "area": a["area"], "iscrowd": a["iscrowd"]}
                   for a in persons[iid]]
        if idx % 25 == 0:
            print(f"{idx}/{len(chosen)} ảnh")

    with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(split_rows[0]))
        w.writeheader()
        w.writerows(split_rows)
    with open(ROOT / "data_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)
    save_json(gt, SEALED_GT)
    print("Xong:", len(split_rows), "ảnh;", "dev", N_DEV, "pool", N_POOL)


if __name__ == "__main__":
    main()
