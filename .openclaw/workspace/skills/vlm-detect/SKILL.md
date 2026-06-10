---
name: vlm-detect
description: "大模型/VLM/多模态 缺陷检测与图片分析。当用户提到 大模型分析、VLM检测、Qwen-VL、多模态分析 等关键词时使用此技能。禁止用 file.read 读取图片，直接执行 exec，命令 python skills/vlm-detect/scripts/detect.py <图片路径> [--model qwen3-vl-plus] [--save 输出路径]，workdir 为工作区根目录，返回 JSON 检测结果(含边界框)。示例：python skills/vlm-detect/scripts/detect.py D:/images/steel_01.jpg"
metadata:
  openclaw:
    emoji: "🤖"
    os: ["win32"]
    requires:
      bins: ["python"]
      packages: ["openai", "pillow", "numpy"]
    permissions:
      - "exec"
      - "file.write"
    timeout: 120
---

# VLM 缺陷检测技能

## 功能描述

使用 Qwen3-VL 多模态大模型对钢铁表面图片进行缺陷检测，通过视觉定位 (Visual Grounding) 返回缺陷的边界框坐标、类型和描述。

与 YOLO 检测的区别：
- **YOLO**: 速度快 (~0.1秒), 只能识别训练过的 6 种固定缺陷类型
- **VLM**: 速度慢 (~20秒), 但能理解缺陷特征并给出自然语言描述, 泛化能力更强

支持检测 6 种缺陷类型：

| 英文名 | 中文名 | 特征 |
|--------|--------|------|
| crazing | 龟裂 | 表面网状细小裂纹 |
| inclusion | 夹杂 | 异物嵌入或杂质 |
| pitted_surface | 点蚀 | 凹坑或麻点 |
| scratches | 划痕 | 线状刮痕 |
| patches | 斑块 | 不规则色斑 |
| rolled-in_scale | 氧化铁皮压入 | 氧化皮被压入 |

## 前置条件

1. 已设置环境变量 `DASHSCOPE_API_KEY` (阿里云百炼平台 API Key)
2. `.env` 中配置了 `AI_INSPECT_DIR` 指向项目目录

## 执行流程（必须遵守）

1. 收到检测请求后，直接执行 exec，无需检查 pip、API 连通性等
2. 命令：`python skills/vlm-detect/scripts/detect.py <image_path> [--model name] [--save path]`
3. workdir 为工作区根目录
4. 将脚本输出的 JSON 直接作为结果返回给用户
5. 图片路径直接作为命令行参数传给脚本，脚本内部会读取图片并调用API

禁止：安装依赖、检查环境、验证包、用 file.read 读取图片文件。

## 使用方式

```bash
python skills/vlm-detect/scripts/detect.py <image_path> [--model qwen3-vl-plus] [--save output.jpg]
```

### 参数说明

| 参数 | 类型 | 必选 | 描述 | 默认值 |
|------|------|------|------|--------|
| image_path | string | 是 | 待检测图片路径 | - |
| --model | string | 否 | VLM 模型名称 | qwen3-vl-plus |
| --save | string | 否 | 标注图保存路径 | 不保存 |

### 可用模型

| 模型名称 | 特点 |
|---------|------|
| qwen3-vl-plus | 性能最强, 定位精度最高 (推荐) |
| qwen3-vl-flash | 速度快, 成本低 |
| qwen-vl-max | Qwen2.5-VL 旗舰, 返回绝对像素坐标 |

## 输出格式

脚本输出 JSON，包含：

- `image`: 图片路径
- `image_size`: [宽, 高]
- `model`: 使用的模型名称
- `inference_time`: 推理耗时(秒)
- `num_detections`: 检测到的缺陷数
- `detections`: 检测结果列表，每项含 `class_name`, `class_name_cn`, `confidence`, `bbox` [x1,y1,x2,y2], `description`
- `vlm_summary`: VLM 分析摘要文本
- `save_path`: 标注图保存路径 (如有)

## 触发示例

- "用大模型分析一下这张图片"
- "用大模型检测这张图有什么缺陷"
- "用 VLM 分析这张钢铁图片"
- "用 Qwen-VL 大模型检测缺陷"
- "用多模态模型看看这张图有什么问题"
- "对比 VLM 和 YOLO 的检测结果"
- "AI 分析一下这张图"
