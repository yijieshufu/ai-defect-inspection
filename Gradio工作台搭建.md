# Gradio AI 质检工作台 技术文档

> [!summary] 核心定位
> 基于 Gradio 5.x 搭建的钢铁表面缺陷检测 Web 工作台，集成 YOLO 和 Qwen-VL 双引擎检测能力，覆盖"检测 → 审核 → 统计 → 导出 Bad Case → 竞赛提交"完整工作流。

---

## 1. 技术栈全景

| 层级          | 技术                   | 版本               | 作用                                  |
| ----------- | -------------------- | ---------------- | ----------------------------------- |
| **Web 框架**  | [[Gradio]]           | 5.23.1           | 构建交互式界面，5 个 Tab                     |
| **后端 ASGI** | FastAPI + Starlette  | 0.115.6 / 0.41.3 | Gradio 底层依赖，提供 HTTP/WS 路由           |
| **目标检测引擎**  | Ultralytics YOLO     | 8.4.61           | YOLOv12n 模型检测，定位 + 分类               |
| **多模态引擎**   | OpenAI Python SDK    | 2.28.0           | 调用 DashScope Qwen3-VL API           |
| **数据库**     | [[SQLite]]           | 内置 (sqlite3)     | 存储检测记录 + 审核状态（2 张表）                 |
| **图像处理**    | PIL (Pillow) + NumPy | 12.x / 2.x       | 图片读写、标注框绘制、Base64 编码                |
| **数据导出**    | csv + json + shutil  | 标准库              | Bad Case 导出、CSV 生成                  |
| **数据类**     | Python dataclasses   | 3.13 标准库         | DetectionBox / DetectionResult 数据结构 |

---

## 2. 系统架构

```text
app.py (主入口, 755 行)
├── detection_engine.py  ← YOLODetector + VLMDetector 统一封装
│   ├── YOLO (Ultralytics) → 本地 GPU/CPU 推理
│   └── Qwen-VL (OpenAI SDK) → DashScope API 调用
├── db_manager.py        ← InspectionDB (SQLite 存储/查询/统计)
│   ├── detection_log 表  ← 每次检测一条记录
│   └── detection_boxes 表 ← 每个检测框一条记录
└── data_export.py       ← Bad Case 导出 + 重训练数据包
```

### 数据流

```text
用户上传图片
    → 选择引擎 (YOLO / VLM)
    → detection_engine 执行检测
    → 返回 DetectionResult (统一数据结构)
    → db_manager 保存到 SQLite
    → Gradio 渲染标注图 + 格式化文本
    → 人工审核 (正确/误检/漏检)
    → 更新数据库审核状态
    → 导出 Bad Case → 重训练
```

---

## 3. 核心模块详解

### 3.1 检测引擎（detection_engine.py）

**设计模式**：统一接口封装两种异构检测方式。

```python
@dataclass
class DetectionBox:
    class_id: int
    class_name: str
    confidence: float
    x1, y1, x2, y2: float

@dataclass
class DetectionResult:
    model_type: str          # "yolo" 或 "vlm"
    image_path: str
    boxes: list              # YOLO 检测框
    vlm_text: str            # VLM 自然语言分析
    inference_time: float
    annotated_image: np.ndarray
```

| 检测器 | 原理 | 速度 | 输出 |
|---|---|---|---|
| `YOLODetector` | 本地 Ultralytics YOLOv12n 模型 | ~2ms (GPU) | bbox + class + confidence |
| `VLMDetector` | DashScope API → Qwen3-VL | ~2-5s (网络) | bbox + class + 自然语言描述 |

**YOLOv12 AAttn 兼容性补丁**：处理 `pip` 安装版和源码版 `AAttn` 权重格式不兼容的问题（qkv vs qk+v 两种实现）。

### 3.2 数据库管理（db_manager.py）

使用 SQLite 2 张表管理数据闭环：

```sql
-- 检测记录表 (每次检测一行)
detection_log (
    id, image_path, image_name, model_type,
    num_detections, detections_json (JSON),
    vlm_text, vlm_defect_types,
    inference_time, review_status (pending/correct/wrong/missed),
    review_note, created_at
)

-- 检测框详情表 (每个框一行)
detection_boxes (
    id, detection_id (FK), class_id, class_name,
    confidence, x1, y1, x2, y2
)
```

**核心方法**：

| 方法 | 功能 |
|---|---|
| `save_detection(result)` | 保存检测结果，返回 log_id |
| `update_review(log_id, status, note)` | 更新审核状态 |
| `get_records(model_type, status, limit)` | 多条件查询记录 |
| `get_statistics()` | 聚合统计：按模型/状态/类别 |
| `get_bad_cases(model_type)` | 查询所有 wrong/missed 记录 |
| `get_record_by_id(id)` | 单条记录详情查询 |

### 3.3 数据导出（data_export.py）

```text
export_bad_cases() 导出结构:
exports/bad_cases_20260610_120000/
├── images/              # Bad Case 图片复制
├── bad_cases.csv        # 汇总表 (image_name, model_type, review_status, note, detections)
└── export_info.json     # 导出统计

export_for_retraining() 导出结构:
exports/retrain_20260610_120000/
├── images/              # 需重新标注的图片
├── review_summary.csv   # 审核汇总
└── retrain_notes.txt    # 重训练操作指南
```

---

## 4. 五大功能 Tab

### Tab 1: 缺陷检测

```text
┌──────────────┐    ┌──────────────┐
│  上传图片     │    │  检测结果图   │
│              │    │              │
│  引擎选择:    │    │  检测详情:    │
│  ○ YOLO      │ →  │  · 类别      │
│  ○ VLM       │    │  · 置信度    │
│              │    │  · 位置      │
│  置信度滑块   │    │              │
│              │    │  [审核]       │
│  测试集快捷   │    │  正确/误检/漏检│
│  选择图片     │    │              │
└──────────────┘    └──────────────┘
```

**事件流**：
1. `检测按钮` → `run_detection()` → 调用检测引擎 → 保存数据库 → 渲染结果
2. `审核按钮` → `save_review()` → 更新数据库记录状态
3. `模型切换` → `model_type.change` → 动态显示/隐藏置信度滑块（VLM 不需要）
4. `加载测试图片` → `load_test_image()` → 从测试集 400 张中选择

### Tab 2: 检测记录

| 功能 | 说明 |
|---|---|
| **筛选查询** | 按模型类型（yolo/vlm）+ 审核状态筛选，最多 50 条 |
| **查看详情** | 输入记录 ID，展示完整信息 + 原始图片 |
| **批量审核** | 输入记录 ID + 状态，更新审核标记 |

### Tab 3: 统计分析

一键生成统计报告：
- 检测总数
- 按模型类型分布
- 按审核状态分布（正确/误检/漏检/待审核）
- 平均推理时间（YOLO vs VLM）
- 审核准确率（已审核中正确的占比）
- YOLO 缺陷类别分布

### Tab 4: 数据导出

| 操作 | 功能 | 用途 |
|---|---|---|
| **导出 Bad Case** | 筛选 wrong/missed 记录，打包图片+CSV | 人工重新标注 |
| **导出重训练包** | 额外生成 re-train 操作指南 | 下一轮训练 |

### Tab 5: 竞赛提交

| 参数 | 默认值 | 说明 |
|---|---|---|
| `conf` 置信度阈值 | 0.25 | 调低可提高召回率 |
| `iou` NMS 阈值 | 0.45 | 控制重叠框合并 |
| `TTA` 开关 | 关 | 开启后精度提升但速度慢 2-3 倍 |

- 对测试集 400 张图批量预测
- 生成 `submission.csv`（image_id, bbox, category_id, confidence）
- 实时进度条 + 类别统计 + CSV 预览

---

## 5. 关键设计决策

### 5.1 单例模式检测器

```python
yolo_detector = None  # 全局延迟加载，首次检测时初始化
vlm_detector = None   # 参数变化时自动重建
```

**原因**：YOLO 模型加载~1 秒，VLM API 连接初始化也有开销。单例复用避免每次检测都重新加载。

### 5.2 统一数据结构

YOLO 和 VLM 两种完全不同的检测方式，通过 `DetectionResult` 统一输出格式——上层界面不关心底层是本地模型还是 API 调用。

### 5.3 模型路径自动发现

```python
_MODEL_CANDIDATES = [
    "models/best.pt",           # GPU 训练导出
    "runs/steel_train/weights/best.pt",  # 本地训练产物
    "yolo-cases/.../best.pt",   # 旧版模型
]
DEFAULT_YOLO_MODEL = next((p for p in _MODEL_CANDIDATES if os.path.exists(p)), ...)
```

优先加载 `models/best.pt`（用户手动放置的最佳模型），自动回退到训练产物。

### 5.4 数据库文本字段存 JSON

`detections_json` 字段存储完整的检测框 JSON——避免大量 JOIN 查询，一条 SQL 即可读取全部检测结果。

---

## 6. 启动方式

```bash
cd "D:\md\AI实习\32-项目实战：AI质检\CASE-AI质检"
python app.py
```

**访问**：`http://localhost:7860`

```python
app.launch(
    server_name="0.0.0.0",  # 局域网可访问
    server_port=7860,        # 默认 Gradio 端口
    share=False,             # 不创建公网链接
    inbrowser=True,          # 自动打开浏览器
)
```

---

## 7. 依赖版本兼容

| 问题 | 原因 | 解决方案 |
|---|---|---|
| `Router got unexpected keyword 'on_startup'` | fastapi≥0.116 / starlette≥1.0 不兼容 Gradio 5.23 | 降级 fastapi→0.115.6, starlette→0.41.3 |
| cv2 中文路径报错 | cv2.imread 不支持中文绝对路径 | PIL 替代 cv2 读图 |

---

## 8. 工作台与 AI 质检闭环

```text
                    ┌──────────────┐
                    │  缺陷检测     │  ← YOLO/VLM 双引擎
                    │  (Tab 1)     │
                    └──────┬───────┘
                           │ 保存检测记录
                    ┌──────▼───────┐
                    │  检测记录     │
                    │  (Tab 2)     │  ← 查看/筛选/审核
                    └──────┬───────┘
                           │ 人工审核
                    ┌──────▼───────┐
          ┌─────→  │  数据导出     │
          │        │  (Tab 4)     │  ← 导出 Bad Case
          │        └──────┬───────┘
          │               │ 人工重新标注
          │        ┌──────▼───────┐
          │        │  YOLO 重训练  │  ← train_and_predict.py
          │        └──────┬───────┘
          │               │ 部署新模型
          └───────────────┘
```

> [!tip] 一句话总结
> Gradio 工作台 = **界面层**；detection_engine = **能力层**；SQLite = **数据层**；data_export = **闭环层**。四层分离，职责清晰。

---

## 9. 相关笔记

- [[AI质检]]：项目总览
- [[YOLO]]：目标检测引擎
- [[VLM]]：多模态大模型引擎
- [[Gradio]]：Web 界面框架
- [[SQLite]]：数据库选型
- [[Bad Case]]：持续迭代闭环
- [[实验记录]]：训练实验全记录
- [[OpenClaw]]：技能化部署方案
