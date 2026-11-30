# Chạy lại toàn bộ Đề A (Windows PowerShell). Yêu cầu: data/raw/annotations/instances_val2017.json và models/yolo26n.pt, models/yolo26s.pt
$env:PYTHONUTF8 = "1"
python scripts/01_prepare_data.py; if (-not $?) { exit 1 }
python scripts/02_detect.py;       if (-not $?) { exit 1 }
python scripts/03_rank.py;         if (-not $?) { exit 1 }
python scripts/04_evaluate.py
