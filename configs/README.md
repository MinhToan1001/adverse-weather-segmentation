# Cấu hình thí nghiệm

- [Nghiên cứu DG ba kiến trúc](dg/research.yaml) đặt S0–S3 và dùng [recipe nguồn](recipes/source_20epoch.yaml) trên Cityscapes train2.975/val500.
- [DG v1](dg/paired_source.yaml) định nghĩa baseline, augmentation và consistency cho SegFormer-B2 và DeepLabV3+.
- [DG v2](dg_v2/) giữ cách chia theo thành phố, augmentation, class weights và các đối chứng B2. [Bảng kết quả cho từng đợt](../results/COMPARISON.md)

| Component | Location |
| --- | --- |
| Processing contract |preprocessing/shared_512.yaml|
| Source /adaptation policies |recipes/source_20epoch.yaml,adaptation_20epoch.yaml|
| Objectives |losses/ce.yaml,weighted_ce.yaml,focal.yaml,ce_dice.yaml|
| Model architecture /encoder pins |src/models/ registry and separate model files|
| Run-bound config |Generated train.yaml,hashed and frozen inside outputs|

src/experiments/config.py composes policies once. Do not copy data/training recipes into each model file. Both stages20epochs;CE controls first. Altering frozen config/source/data during resume is rejected.
