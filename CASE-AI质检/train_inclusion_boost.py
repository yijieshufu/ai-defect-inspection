# -*- coding: utf-8 -*-
"""
方案C: inclusion 针对性数据增强强化训练

问题定位:
  - inclusion 类 788 个样本（最多），但 mAP50 仅 0.543，定位精度弱
  - 3 个漏检全是 inclusion，特征是弱对比度、表面嵌入异物
  - 核心问题：inclusion 和背景对比度低，模型难以精确框定边界

策略:
  1. 离线增强 inclusion 图片：强 CLAHE + 对比度拉伸 + 锐化
  2. 从实验#2 best.pt 微调（不从头训练）
  3. 训练时加大 HSV/对比度增强参数
"""

import os
import sys
import yaml
import shutil
import argparse
import time
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STEEL_DATA_DIR = os.path.join(BASE_DIR, "yolo-cases", "steel_data")
IMAGES_DIR = os.path.join(STEEL_DATA_DIR, "train", "images")
LABELS_DIR = os.path.join(STEEL_DATA_DIR, "train", "labels")
AUG_DIR = os.path.join(BASE_DIR, "yolo-cases", "steel_data_inclusion_aug")
BEST_PT = os.path.join(BASE_DIR, "runs", "steel_train", "weights", "best.pt")

CLASS_NAMES = {
    0: "crazing", 1: "inclusion", 2: "pitted_surface",
    3: "scratches", 4: "patches", 5: "rolled-in_scale",
}


def find_inclusion_images():
    """找出数据集中所有包含 inclusion 的图片"""
    inclusion_images = []
    labels_dir = os.path.join(STEEL_DATA_DIR, "train", "labels")

    for label_file in os.listdir(labels_dir):
        if not label_file.endswith(".txt"):
            continue
        label_path = os.path.join(labels_dir, label_file)
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5 and int(parts[0]) == 1:  # class 1 = inclusion
                    basename = os.path.splitext(label_file)[0]
                    inclusion_images.append(basename)
                    break

    # 去重
    inclusion_images = sorted(set(inclusion_images))
    print(f"包含 inclusion 的图片: {len(inclusion_images)} 张")
    return inclusion_images


def offline_augmentation_inclusion(inclusion_list, multiply=5):
    """
    对 inclusion 图片做更强离线增强

    增强重点:
    - CLAHE: 拉伸局部对比度，让嵌入异物更明显
    - 对比度增强: 加宽黑白差异
    - 锐化: 让缺陷边缘更清晰
    - 亮度变化: 模拟不同光照下 inclusion 的外观
    """
    try:
        import albumentations as A
    except ImportError:
        print("[!] 需要安装: pip install albumentations")
        return None

    print("=" * 60)
    print(f"inclusion 离线增强: 每张图扩充 {multiply} 倍")
    print("=" * 60)

    out_images = os.path.join(AUG_DIR, "train", "images")
    out_labels = os.path.join(AUG_DIR, "train", "labels")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)

    # 针对 inclusion 的强增强管道
    transform = A.Compose([
        # 对称变换（保持缺陷特征）
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),

        # === 核心：高对比度 CLAHE ===
        # inclusion 是嵌入异物，对比度常常很低，这是定位不准的根因
        A.CLAHE(clip_limit=6.0, tile_grid_size=(4, 4), p=0.8),

        # === 强对比度拉伸 ===
        A.RandomBrightnessContrast(
            brightness_limit=0.35,   # 亮度变化 ±35%（比默认 0.2 大）
            contrast_limit=0.45,     # 对比度变化 ±45%（比默认 0.2 加倍）
            p=0.8,
        ),

        # === 随机锐化/模糊：让模型学会在清晰和模糊间泛化 ===
        A.Sharpen(alpha=(0.2, 0.6), lightness=(0.5, 1.5), p=0.6),
        A.Blur(blur_limit=5, p=0.2),

        # === ISO 噪声：模拟传感器噪声 ===
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),

        # === 轻微的几何变换 ===
        A.Affine(
            translate_percent=(-0.15, 0.15),
            scale=(0.8, 1.2),
            rotate=(-20, 20),
            fit_output=True,
            p=0.4,
        ),

        # === 随机 gamma：模拟不同光照条件 ===
        A.RandomGamma(p=0.5),

    ], bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels'],
        min_visibility=0.25,  # 允许部分遮挡
    ))

    # 先复制全量数据到增强目录
    print("复制全量数据集...")
    all_images = [f for f in os.listdir(IMAGES_DIR) if f.endswith(('.jpg', '.png'))]
    for img_file in all_images:
        shutil.copy2(
            os.path.join(IMAGES_DIR, img_file),
            os.path.join(out_images, img_file),
        )
        label_file = os.path.splitext(img_file)[0] + ".txt"
        src_label = os.path.join(LABELS_DIR, label_file)
        if os.path.exists(src_label):
            shutil.copy2(src_label, os.path.join(out_labels, label_file))

    # 对 inclusion 图片做增强
    total_generated = 0
    inclusion_set = set(inclusion_list)

    for img_basename in inclusion_list:
        # 找原始图片文件
        img_file = None
        for ext in ['.jpg', '.png']:
            candidate = img_basename + ext
            if os.path.exists(os.path.join(IMAGES_DIR, candidate)):
                img_file = candidate
                break
        if img_file is None:
            continue

        img_path = os.path.join(IMAGES_DIR, img_file)
        label_path = os.path.join(LABELS_DIR, img_basename + ".txt")

        if not os.path.exists(label_path):
            continue

        # 用 PIL 读取（避免 cv2 中文路径问题）
        try:
            from PIL import Image
            import numpy as np
            pil_img = Image.open(img_path).convert('RGB')
            image = np.array(pil_img)
        except Exception:
            continue

        # 读取标注
        bboxes = []
        class_labels = []
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_labels.append(int(parts[0]))
                    bboxes.append([float(x) for x in parts[1:5]])

        if not bboxes:
            continue

        # 生成增强副本
        for i in range(multiply):
            try:
                augmented = transform(
                    image=image,
                    bboxes=bboxes,
                    class_labels=class_labels,
                )
                aug_image = augmented['image']
                aug_bboxes = augmented['bboxes']
                aug_labels = augmented['class_labels']

                if len(aug_bboxes) == 0:
                    continue

                aug_name = f"{img_basename}_inc_aug{i}"
                from PIL import Image
                Image.fromarray(aug_image).save(os.path.join(out_images, f"{aug_name}.jpg"), quality=95)

                with open(os.path.join(out_labels, f"{aug_name}.txt"), "w") as f:
                    for cls_id, bbox in zip(aug_labels, aug_bboxes):
                        f.write(f"{cls_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

                total_generated += 1
            except Exception as e:
                continue

    print(f"全量图片: {len(all_images)} 张")
    print(f"inclusion 增强新增: {total_generated} 张")
    print(f"增强后总计: {len(all_images) + total_generated} 张")
    print(f"输出目录: {AUG_DIR}")

    return AUG_DIR


def create_aug_dataset_yaml():
    """为增强数据集生成配置"""
    # 生成 train.txt（全量 + 增强后的）
    images_dir = os.path.join(AUG_DIR, "train", "images")
    all_images = sorted([
        f for f in os.listdir(images_dir)
        if f.endswith(('.jpg', '.png'))
    ])

    # 简单切分：90% 训练 / 10% 验证
    import random
    random.seed(42)
    shuffled = all_images[:]
    random.shuffle(shuffled)
    split = int(len(shuffled) * 0.9)
    train_imgs = shuffled[:split]
    val_imgs = shuffled[split:]

    # 写入 train.txt / val.txt
    data_dir = os.path.join(AUG_DIR, "train")
    with open(os.path.join(data_dir, "train.txt"), "w") as f:
        for img in train_imgs:
            f.write(f"./images/{img}\n")

    with open(os.path.join(data_dir, "val.txt"), "w") as f:
        for img in val_imgs:
            f.write(f"./images/{img}\n")

    # 写入 dataset.yaml
    yaml_content = {
        "path": AUG_DIR,
        "train": "train/train.txt",
        "val": "train/val.txt",
        "test": "train/val.txt",
        "names": CLASS_NAMES,
    }

    yaml_path = os.path.join(BASE_DIR, "dataset_inclusion_aug.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)

    print(f"增强数据集配置: {yaml_path}")
    print(f"  训练: {len(train_imgs)} 张")
    print(f"  验证: {len(val_imgs)} 张")
    return yaml_path


def train_inclusion_finetune(dataset_yaml, epochs=100):
    """
    从实验 #2 best.pt 微调，重点增强 inclusion 检测能力
    """
    from ultralytics import YOLO

    device = "0"
    print("=" * 60)
    print("inclusion 针对性微调训练")
    print("=" * 60)
    print(f"  基座模型: {BEST_PT} (实验#2 mAP50=0.765)")
    print(f"  数据集: {dataset_yaml}")
    print(f"  轮数: {epochs}")
    print(f"  设备: GPU")
    print()

    # 🔑 从实验 #2 的 best.pt 加载（不是从头训练）
    model = YOLO(BEST_PT)

    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=16,
        imgsz=640,
        patience=30,
        device=device,
        workers=0,
        pretrained=True,
        save=True,
        verbose=True,
        project=os.path.join(BASE_DIR, "runs"),
        name="inclusion_boost",
        exist_ok=True,

        # === 几何增强：inclusion 方向不固定 ===
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.15,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        degrees=15.0,
        translate=0.15,
        perspective=0.001,
        shear=5.0,

        # === 🔥 强颜色增强：针对 inclusion 低对比度特性 ===
        hsv_h=0.03,     # 比默认 0.015 翻倍，模拟材料批次差异
        hsv_s=0.9,      # 比默认 0.7 更大，模拟光照剧烈变化
        hsv_v=0.6,      # 比默认 0.4 更大，模拟光源亮度波动

        # === 过拟合防护 ===
        erasing=0.35,   # 比默认 0.4 略低，保留更多 inclusion 特征
        cos_lr=True,
    )

    best_pt = os.path.join(BASE_DIR, "runs", "inclusion_boost", "weights", "best.pt")
    print()
    print("=" * 60)
    print("inclusion 针对性训练完成!")
    print("=" * 60)
    print(f"  最佳模型: {best_pt}")

    return best_pt


def evaluate(model_path, dataset_yaml):
    """评估模型"""
    from ultralytics import YOLO

    print()
    print("=" * 60)
    print("模型评估")
    print("=" * 60)

    model = YOLO(model_path)
    results = model.val(data=dataset_yaml, conf=0.25, verbose=False)

    print(f"{'指标':>12} | {'值':>8}")
    print("-" * 25)
    print(f"{'mAP50':>12} | {results.box.map50:>8.4f}")
    print(f"{'mAP50-95':>12} | {results.box.map:>8.4f}")
    print(f"{'Precision':>12} | {results.box.mp:>8.4f}")
    print(f"{'Recall':>12} | {results.box.mr:>8.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="inclusion 针对性增强训练")
    parser.add_argument("--multiply", type=int, default=5,
                        help="每张 inclusion 图片增强倍数 (默认5)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="微调轮数 (默认100)")
    parser.add_argument("--skip_augment", action="store_true",
                        help="跳过离线增强，直接用已有增强数据训练")
    parser.add_argument("--only_eval", action="store_true",
                        help="仅评估，不训练")
    args = parser.parse_args()

    t0 = time.time()

    # Step 1: 找出 inclusion 图片
    inclusion_list = find_inclusion_images()

    # Step 2: 离线增强
    if not args.skip_augment:
        print("\n[Step 1/3] 离线增强 inclusion 图片...")
        aug_dir = offline_augmentation_inclusion(inclusion_list, multiply=args.multiply)
    else:
        aug_dir = AUG_DIR
        if not os.path.exists(aug_dir):
            print(f"[!] 增强目录不存在: {aug_dir}")
            print("    请先不带 --skip_augment 运行一次")
            sys.exit(1)

    # Step 3: 创建数据集配置
    print("\n[Step 2/3] 创建增强数据集配置...")
    dataset_yaml = create_aug_dataset_yaml()

    # Step 4: 微调训练
    print("\n[Step 3/3] 微调训练...")
    best_pt = train_inclusion_finetune(dataset_yaml, epochs=args.epochs)

    # 评估
    evaluate(best_pt, dataset_yaml)

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed/60:.1f} 分钟")
    print(f"最终模型: {best_pt}")


if __name__ == "__main__":
    main()
