# NEU-DET (YOLO format) v2 - split chinh thuc

- 1798 anh (da cach ly 2 anh trung patches_101/patches_105): train 1348, validation 270, test 180
- Chia phan tang da nhan, seed 42, ty le 75/15/10
- 4183 box. Lop: 0 crazing, 1 inclusion, 2 patches, 3 pitted_surface, 4 rolled-in_scale, 5 scratches
- Chi tiet: validation_report.json, split_manifest.json

Train (chay trong thu muc chua data.yaml):
  pip install ultralytics
  yolo detect train model=yolov8s.pt data=data.yaml epochs=100 imgsz=640 batch=16
Danh gia cuoi cung tren tap test:
  yolo detect val model=best.pt data=data.yaml split=test

