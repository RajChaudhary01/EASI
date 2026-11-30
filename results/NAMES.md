# File names: the two 320 px models

Renamed 2026-11-14: every `yolo11s-visdrone-tiles320*` file here dated before 2026-11-14 was made
with the OLD 320 model (the 640 model continued 10 epochs on 320 px tiles, sha256 e77dceee...,
now `bench_runs/assets/yolo11s-visdrone-tiles320-e10cont.pt`) and now carries `-e10cont` in its
name. Text inside older logs/JSON may still say `yolo11s-visdrone-tiles320.pt`: that means the
e10cont model. The name `yolo11s-visdrone-tiles320` now means only the pure 320 model trained from
COCO on Kaggle (finished 2026-11-14, sha256 d309592f...).
