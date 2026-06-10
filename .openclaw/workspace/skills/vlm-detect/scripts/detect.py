#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 缺陷检测脚本 (OpenClaw 技能)
使用 Qwen3-VL 多模态大模型检测钢铁表面缺陷, 输出 JSON 结果(含边界框)
"""

import os
import sys
import json
import argparse
from pathlib import Path


def load_env():
    """加载 .env 配置, 获取项目路径"""
    candidates = []
    script_dir = Path(__file__).resolve().parent.parent
    candidates.append(script_dir / ".env")
    candidates.append(Path.cwd() / ".env")

    for env_path in candidates:
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, value = line.split("=", 1)
                        os.environ.setdefault(key.strip(), value.strip())
            break


def main():
    parser = argparse.ArgumentParser(description="VLM缺陷检测")
    parser.add_argument("image", help="待检测图片路径")
    parser.add_argument("--model", default=None, help="模型名称 (默认: qwen3-vl-plus)")
    parser.add_argument("--save", default=None, help="标注图保存路径")
    args = parser.parse_args()

    load_env()

    project_dir = os.environ.get(
        "AI_INSPECT_DIR",
        r"D:\推荐系统\知乎\新课程\26-项目实战：AI质检",
    )

    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

    from detection_engine import VLMDetector, CLASS_NAMES_CN

    if not os.path.exists(args.image):
        print(json.dumps({"error": f"图片不存在: {args.image}"}, ensure_ascii=False))
        sys.exit(1)

    detector = VLMDetector(model_name=args.model)
    result = detector.detect(args.image)

    from PIL import Image as PILImage
    img = PILImage.open(args.image)
    img_w, img_h = img.size

    output = {
        "image": os.path.abspath(args.image),
        "image_size": [img_w, img_h],
        "model": detector.model_name,
        "inference_time": round(result.inference_time, 3),
        "num_detections": len(result.boxes),
        "detections": [],
        "vlm_summary": result.vlm_text,
    }

    for box in result.boxes:
        output["detections"].append({
            "class_id": box.class_id,
            "class_name": box.class_name,
            "class_name_cn": CLASS_NAMES_CN.get(box.class_id, box.class_name),
            "confidence": round(box.confidence, 4),
            "bbox": [round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)],
        })

    if args.save and result.annotated_image is not None:
        PILImage.fromarray(result.annotated_image).save(args.save)
        output["save_path"] = os.path.abspath(args.save)

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
