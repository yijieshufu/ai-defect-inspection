---
name: yolo-detect
description: "YOLO钢铁表面缺陷检测。直接执行 exec，命令 python skills/yolo-detect/scripts/detect.py <图片路径> [--conf 0.25] [--save 输出路径]，workdir 为工作区根目录，返回 JSON 检测结果。示例：python skills/yolo-detect/scripts/detect.py D:/images/steel_01.jpg --conf 0.3"
metadata:
  openclaw:
    emoji: "🔍"
    os: ["win32"]
    requires:
      bins: ["python"]
      packages: ["ultralytics", "pillow", "numpy"]
    permissions:
      - "exec"
      - "file.read"
      - "file.write"
    timeout: 60
---

# YOLO 缺陷检测技能

## 功能描述

使用训练好的 YOLOv8 模型对钢铁表面图片进行缺陷检测，输出精确的边界框坐标、缺陷类别和置信度。

支持检测 6 种缺陷类型：

| 类别ID | 英文名 | 中文名 |
|--------|--------|--------|
| 0 | crazing | 龟裂 |
| 1 | inclusion | 夹杂 |
| 2 | pitted_surface | 点蚀 |
| 3 | scratches | 划痕 |
| 4 | patches | 斑块 |
| 5 | rolled-in_scale | 氧化铁皮压入 |

## 前置条件

1. 项目目录下存在训练好的 YOLO 模型文件 (best.pt)
2. `.env` 中配置了 `AI_INSPECT_DIR` 指向项目目录

## 执行流程（必须遵守）

1. 收到检测请求后，直接执行 exec，无需检查 pip、模型文件等
2. 命令：`python skills/yolo-detect/scripts/detect.py <image_path> [--conf N] [--save path]`
3. workdir 为工作区根目录
4. 将脚本输出的 JSON 直接作为结果返回给用户

禁止：安装依赖、检查环境、验证包。

## 使用方式

```bash
python skills/yolo-detect/scripts/detect.py <image_path> [--conf 0.25] [--save output.jpg]
```

### 参数说明

| 参数 | 类型 | 必选 | 描述 | 默认值 |
|------|------|------|------|--------|
| image_path | string | 是 | 待检测图片路径 | - |
| --conf | float | 否 | 置信度阈值 | 0.25 |
| --save | string | 否 | 标注图保存路径 | 不保存 |

## 输出格式

脚本输出 JSON，包含：

- `image`: 图片路径
- `image_size`: [宽, 高]
- `model`: 模型路径
- `conf_threshold`: 置信度阈值
- `inference_time`: 推理耗时(秒)
- `num_detections`: 检测到的缺陷数
- `detections`: 检测结果列表，每项含 `class_id`, `class_name`, `class_name_cn`, `confidence`, `bbox` [x1,y1,x2,y2]
- `save_path`: 标注图保存路径 (如有)

## 触发示例

- "用 YOLO 检测这张钢铁图片的缺陷"
- "对 D:/images/steel_01.jpg 进行缺陷检测"
- "YOLO 检测，置信度设 0.3"
- "检测这张图片有没有划痕或龟裂"
