
# 项目实战：AI质检

> [!summary] 课程主线
> 以钢铁表面缺陷检测为例，完成从数据分析、YOLO 训练、VLM 零样本检测、AI 质检工作台搭建，到 Bad Case 迭代闭环与 OpenClaw 技能化的完整项目。

## 1. 学习目标

- 项目实战：AI 质检需求定义、项目背景、技术栈。
- [[EDA]] 数据分析：类别分布、标注框尺寸、类别不均衡。
- 数据增强：几何增强、颜色增强、YOLO 内置增强、离线增强。
- [[YOLO]] 模型训练与调优：数据集配置、基线训练、训练调优策略、评估指标。
- [[VLM]] 多模态方案：VLM 缺陷检测、检测引擎封装、VLM 零样本检测。
- 搭建 AI 质检工作台：界面、人工审核、检测记录、统计分析、数据导出、竞赛提交、数据库设计。
- 持续改进闭环：工业场景痛点、Bad Case 驱动迭代、模型迭代频率。
- [[OpenClaw]] + Skills：搭建自己的 AI 检测助理。

---

## 2. 需求定义

### 2.1 传统人工目视检测痛点

- 人工检测速度慢：产线速度可能超过人眼反应速度。
- 主观判断不一致：不同质检员标准不完全一致。
- 长时间工作后疲劳：漏检率上升。
- 人力成本逐年增加。

### 2.2 AI 视觉检测优势

- 24 小时不间断运行，无疲劳。
- 标准统一，检测结果一致性高。
- 速度快：YOLO 单张图可达 10ms 级别。
- 可持续学习：通过 Bad Case 迭代提升模型能力。

> [!important] 工业质检的核心取向
> 工业场景通常更看重 [[Recall|召回率]]，因为漏检一个缺陷可能导致质量事故；误检通常只是增加一次人工复查成本。

---

## 3. CASE：钢铁缺陷检测 AI 质检系统

### 3.1 项目任务

以钢铁缺陷检测数据集为例，打造一个可运行的 AI 质检系统，覆盖：

1. 数据分析。
2. YOLO 训练。
3. VLM 零样本检测。
4. 质检工作台搭建。
5. Bad Case 迭代闭环。

最终交付一个基于 [[Gradio]] 的 Web 质检工作台，支持 [[YOLO]] 与 [[Qwen-VL]] 双引擎检测，并支持“检测 → 审核 → 导出 → 迭代”的完整工作流。

### 3.2 数据集说明

- 数据集：钢铁表面缺陷检测。
- 任务：识别钢铁表面缺陷位置，输出锚点框坐标，并对缺陷分类。
- 图片尺寸：每幅图像分辨率为 `200 * 200` 像素。
- 训练集：`1400` 个 XML 标注文件与 JPG 图片。
- 测试集：`400` 个 JPG 图片，无标注。
- 目标：对热轧钢带表面图片进行缺陷检测，输出缺陷位置 `bbox` 和类别。

### 3.3 六类缺陷

| ID | 英文名 | 中文名 | 特征描述 |
|---:|---|---|---|
| 0 | `crazing` | 龟裂 | 表面呈现网状细小裂纹 |
| 1 | `inclusion` | 夹杂 | 表面有异物嵌入或杂质 |
| 2 | `pitted_surface` | 点蚀 | 表面有凹坑或麻点 |
| 3 | `scratches` | 划痕 | 表面有线状刮痕 |
| 4 | `patches` | 斑块 | 表面有不规则色斑或区域变色 |
| 5 | `rolled-in_scale` | 氧化铁皮压入 | 表面有氧化皮被压入的痕迹 |

### 3.4 竞赛提交格式

提交文件为 `submission.csv`，每一行记录一个检测框；同一图片若检测出多个框，需要拆成多行。

| 字段 | 含义 |
|---|---|
| `image_id` | 图片 ID，整数 |
| `bbox` | 检测框坐标，格式为 `[XMin, YMin, XMax, YMax]` |
| `category_id` | 缺陷类别 ID |
| `confidence` | 置信度 |
![[Pasted image 20260608130159.png]]
类别字典：

```python
{
    "crazing": 0,
    "inclusion": 1,
    "pitted_surface": 2,
    "scratches": 3,
    "patches": 4,
    "rolled-in_scale": 5,
}
```

---

## 4. 项目架构与技术栈

### 4.1 项目文件结构

```text
├── app.py                    # Gradio 工作台主入口，5 个 Tab
├── detection_engine.py       # 检测引擎：YOLO + VLM 封装 ⭐️
├── db_manager.py             # SQLite 检测记录与审核管理
├── data_export.py            # Bad Case 导出与重训练数据导出
├── eda_analysis.py           # 数据集 EDA 分析
├── augmentation_demo.py      # 数据增强可视化示例
├── train_and_predict.py      # 训练 + 预测一体化脚本 ⭐️
├── train_yolo_enhanced.py    # 增强训练，多策略 ⭐️
├── generate_submission.py    # 竞赛提交生成
├── dataset_local.yaml        # 本地数据集配置，自动生成
├── requirements.txt          # 依赖清单
├── yolo-cases/               # 数据集合
│   ├── steel_data/
│   │   ├── dataset.yaml
│   │   ├── train/
│   │   │   ├── images/       # 训练图片
│   │   │   ├── labels/       # YOLO 格式标注
│   │   │   ├── train.txt     # 训练集路径列表
│   │   │   ├── val.txt       # 验证集路径列表
│   │   │   └── test.txt      # 测试集路径列表
│   │   └── test/
│   │       └── images/       # 竞赛测试集，400 张无标注图片
│   └── yolov12.yaml          # YOLOv12 模型结构配置
├── models/                   # 训练好的模型
├── runs/                     # 训练输出
└── exports/                  # Bad Case 导出目录
```

### 4.2 技术栈

| 模块     | 技术                          | 作用          |
| ------ | --------------------------- | ----------- |
| 目标检测   | [[YOLOv12]] / Ultralytics   | 精确缺陷定位与分类   |
| 多模态分析  | [[Qwen-VL]] / OpenAI 兼容 API | 零样本缺陷识别与分析  |
| Web 界面 | [[Gradio]]                  | 交互式质检工作台    |
| 数据库    | [[SQLite]]                  | 检测记录与审核状态管理 |
| 数据分析   | `matplotlib` + `numpy`      | EDA 可视化     |
| 标注工具   | [[labelImg]]                | 缺陷框人工标注     |

环境准备：

```bash
pip install ultralytics gradio openai pillow numpy matplotlib
```

---

## 5. 图像标注

### 5.1 labelImg 安装与运行

```bash
pip install pyqt5
pip3 install labelImg
labelImg
```
![[Pasted image 20260608125749.png]]
形成了xml格式的文件

labels 和xml 是那种不同的格式 ：效果是一样的
### 5.2 标注原则

- 标注信息需要包括 `left`、`top`、`width`、`height`、`class`。
- 标注框大小要合适：矩形框刚好包裹目标，太大或太小都会影响训练。
- 需要多角度素材：正前方、后方、左右侧、俯视等，提升泛化能力。
- 目标被遮挡也要标注。
- 小目标也要标注。
- 人眼分不清楚的不要标注，避免给模型错误监督信号。

> [!tip] 标注质量决定模型上限
> 模型训练问题很多时候不是模型本身，而是标注框不准、类别定义不清、漏标或错标导致的。

---

## 6. EDA 数据分析

### 6.1 EDA 要回答的问题
TO DO：编写 eda_analysis.py，对缺陷检测数据进行分析？
Thinking：都需要做哪些数据分析？
- 类别分布：哪些缺陷样本多，哪些少？是否严重不均衡？
- 标注框尺寸：缺陷是大目标还是小目标？长宽比如何？是否影响 anchor 或输入尺寸？（**预设框的大小**）
- 类别不均衡评估：最大类与最小类样本数比例，超过 `5:1` 时需要重点处理。

### 6.2 Anchor 是什么

目标检测模型需要预测图上哪里有目标、目标多大。如果让模型从零开始预测绝对坐标，学习难度较高。

假设图上有个 30x50 的缺陷：
- 无 anchor：直接预测 `x=120, y=80, w=30, h=50`，数值跨度大。
- 有 anchor：预设一个如 `32x48` 的参考框，模型只预测相对偏移
	- 模型只需预测 dx=-2, dy=+1, dw=+2 --> 小偏移量， 容易学 

> [!note] Anchor 思路
> 先在图像上铺一组预设参考框，模型只需要学习目标相对参考框的偏移量。

### 6.3 标注加载

YOLO 标注文件每行格式：

```text
class_id x_center y_center width height
```

示例：

```text
class_id x_center y_center width height
   5     0.192500 0.695000 0.375000 0.210000
```

含义：

- `class_id`：缺陷类别 ID。
- `x_center`：中心点 x 坐标，归一化。
- `y_center`：中心点 y 坐标，归一化。
- `width`：宽度，归一化。
- `height`：高度，归一化。

### 6.4 分析逻辑
- 标注加载(`load_all_labels`)：遍历 `labels/*.txt`，读取每个图片的所有标注框。
- 每行格式为class_idx_centery_centerwidth height（YOLO 归一化坐标）。
- split() 拆成5 段，解析后存入 annotations[basename] = [(cls_id, x, y, w, h), ...]
```python
def load_all_labels(labels_dir):
    """读取所有标注文件, 返回 {filename: [(class_id, x, y, w, h), ...]}"""
    annotations = {}
    for label_file in glob.glob(os.path.join(labels_dir, "*.txt")):
        basename = os.path.splitext(os.path.basename(label_file))[0]
        boxes = []
        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    x, y, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    boxes.append((cls_id, x, y, w, h))
        annotations[basename] = boxes
    return annotations
```


- 类别分布统计(`analyze_class_distribution`)：用 `Counter` 统计类别数量与占比。
```python
class_counts = Counter()
for basename, boxes in annotations.items():
	for cls_id, *_ in boxes:
		class_counts[cls_id] += 1
```
*_ 解包语法忽略坐标，只取cls_id累加。输出每个类别的数量和占比。

- 标注框尺寸分析：统计宽度、高度、面积、长宽比。
```python
for cls_id, x, y, w, h in boxes: 
	widths.append(w) 
	heights.append(h) 
	areas.append(w * h) 
	aspect_ratios.append(w / max(h, 1e-6)) # 避免除零
	class_areas[cls_id].append(w * h) # 按类别分组
```
这一步回答：缺陷是大目标还是小目标？长宽比集中在什么范围？ 
	=> 这直接影响模型的anchor 设置

- 类别不均衡评估：用 `max(counts) / min(counts)` 判断不均衡程度。
```python
ratio = max(counts) / min(counts) 
if ratio > 5: # 严重不均衡--> 过采样/ Focal Loss 
elif ratio > 2: # 轻度不均衡--> 关注少数类召回率 
else: # 均衡
```
类别不均衡处理建议：

| 比例 | 判断 | 策略 |
|---:|---|---|
| `> 5:1` | 严重不均衡 | 过采样、Focal Loss、少数类增强 |
| `> 2:1` | 轻度不均衡 | 关注少数类召回率 |
| `<= 2:1` | 相对均衡 | 常规训练即可 |

### 6.5 本数据集 EDA 结果
类别分布统计

| 类别                       |  数量 |    占比 |
| ------------------------ | --: | ----: |
| `crazing` 龟裂             | 537 | 16.5% |
| `inclusion` 夹杂           | 788 | 24.2% |
| `pitted_surface` 点蚀      | 339 | 10.4% |
| `scratches` 划痕           | 420 | 12.9% |
| `patches` 斑块             | 679 | 20.9% |
| `rolled-in_scale` 氧化铁皮压入 | 493 | 15.1% |
- 标注框总数：`3256`。
- 图片数量：`1400`。
- 每张图标注框数：最少 `1`，最多 `9`，平均 `2.3`。

标注框尺寸分析 (归一化坐标)：
- 宽度：最小 `0.040`，最大 `0.995`，平均 `0.357`。
- 高度：最小 `0.045`，最大 `0.995`，平均 `0.474`。
- 面积：最小 `0.0027`，最大 `0.9900`，平均 `0.1746`。
类别不均衡评估：
- 最多类别数量：`788`。
- 最少类别数量：`339`。
- 不均衡比例：`2.3:1`。

> [!warning] EDA 结论
> 数据集存在一定类别不均衡，需要关注少数类别，尤其是 `pitted_surface` 的召回率。

针对一个类别 训练的数据量的大小：
	一个类别至少100-200张，如果能有1000张会比较好=>学习充分


![[Pasted image 20260608153414.png]]


![[Pasted image 20260608153452.png]]


---

## 7. 数据增强

### 7.1 为什么数据增强重要

钢铁缺陷检测面临三类挑战：

- 类内差异大：同类缺陷外观差异很大 (划痕可以水平/垂直/斜向) => 旋转、翻转 
- 类间相似：不同类缺陷看起来相似 (龟裂 vs 点蚀) => 对比度增强、锐化 
- 数据量少：每类只有约 200 张, 深度学习远远不够 => Mosaic、MixUp、离线扩充

### 7.2 常用增强技术

#### 几何变换
- 水平翻转：缺陷可能出现在左右任意位置。
- 垂直翻转：钢铁表面缺陷方向不固定。
- 旋转 90 度：增强划痕、裂纹方向泛化。
- 随机小角度旋转：模拟相机轻微偏转。

```python
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np

img = Image.open("steel_image.jpg")

# 水平翻转: 缺陷可能出现在左右任意位置
flipped_h = img.transpose(Image.FLIP_LEFT_RIGHT)

# 垂直翻转: 钢铁表面缺陷方向不固定
flipped_v = img.transpose(Image.FLIP_TOP_BOTTOM)

# 旋转90度: 划痕可以是水平/垂直/斜向
rotated = img.rotate(90, expand=False)

# 随机小角度旋转: 模拟相机轻微偏转
import random
angle = random.uniform(-20, 20)
rotated_random = img.rotate(angle, fillcolor=128)
```
PIL
也称 **Pillow**，是 Python 经典的图像处理库：
- **`Image.open()`**：加载图像文件
- **`transpose()`**：几何翻转/转置变换
    - `FLIP_LEFT_RIGHT`：水平镜像（左右翻转）
    - `FLIP_TOP_BOTTOM`：垂直镜像（上下翻转）
- **`rotate()`**：旋转指定角度
    - `expand=True`：自动扩展画布避免裁剪
    - `fillcolor`：设置背景填充色


数据增强的本质：
	我们看到的图片 是一种可能，如果它进行旋转，实际上不会改变他的缺陷类型 
	=> 还原更多的真实情况，可以通过 模拟（旋转）的方式，出现更多的可能性，即使现在这种可能 我们还没有采集

钢铁表面缺陷（划痕、裂纹）的方向和位置具有随机性，通过**变换**可模拟真实工况，提升模型泛化能力。

#### 颜色与噪声变换

- 亮度调整：模拟工业相机光源不稳定。
- 对比度调整：增强或削弱缺陷边缘。
- 高斯噪声：模拟传感器噪声、电磁干扰。
- HSV 增强：模拟材料批次差异和光照变化。
```python
# 亮度调整: 模拟工业相机光源不稳定
bright = ImageEnhance.Brightness(img).enhance(1.3)  # 1.3 = 调亮30%

# 对比度调整: 增强缺陷可见性
contrast = ImageEnhance.Contrast(img).enhance(1.4)  # 1.4 = 增强40%

# 高斯噪声: 模拟传感器噪声
arr = np.array(img, dtype=np.float32)
noise = np.random.normal(0, 15, arr.shape)          # 均值0, 标准差15
noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
noisy_img = Image.fromarray(noisy)
```
PIL 的图像增强工具，通过 `enhance(factor)` 调节属性：
- **Brightness**：亮度调整。$factor > 1$ 变亮（模拟光源增强），$< 1$ 变暗。
- **Contrast**：对比度调整。$factor > 1$ 增强（缺陷边缘更清晰），$< 1$ 降低。
##### **NumPy 噪声合成**
将图像转为数组后，添加服从正态分布 $N(\mu, \sigma^2)$ 的随机噪声，模拟工业相机传感器热噪声和电磁干扰，最后用 `clip` 限制像素值在有效范围（0-255）。


光照不稳定和传感器噪声是产线常见问题，这些变换让模型学会在恶劣成像条件下仍准确识别缺陷。
#### YOLO 高级增强

##### 🟦 Mosaic: YOLO 最重要的增强技术
- **操作**：将 4 张图拼成 1 张训练图。
- **优点**：
    1. 一张训练图包含 4 种不同场景，大幅增加数据多样性。
    2. 增强 `BatchNorm` 效果 (相当于变相增大 `batch size`)。
    3. 小目标出现概率提高，提升小目标检测能力。
- **YOLO配置**：在 YOLO 训练中通过参数控制：`mosaic=1.0` (默认开启)。
##### 🟩 MixUp: 两张图半透明叠加
- **操作**：将两张图像按比例进行线性组合叠加。
- **核心公式**：
    `img_mixed = alpha * img1 + (1 - alpha) * img2`
    _(alpha 控制混合比例，通常取 0.1 - 0.3)_
- **YOLO配置**：在 YOLO 中：`mixup=0.15`
##### 🟨 Copy-Paste: 目标复制粘贴
- **操作**：将一张图中的缺陷目标抠出来，复制粘贴到另一张图上。
- **适用场景**：非常适合目标较少的场景（例如：一张图原本只有 1-2 个缺陷）。
- **YOLO配置**：在 YOLO 中：`copy_paste=0.15`
##### 🟥 Random Erasing: 随机擦除
- **操作**：随机遮挡图像中的部分区域。
- **目的**：迫使模型去学习更具泛化性的局部特征，而不是单纯记忆整张图。
- **优点**：有效防止模型过拟合，特别是数据量较少的时候。
- **YOLO配置**：在 YOLO 中：`erasing=0.3`
### 7.3 YOLO 内置增强 vs 离线增强

| 方式        | 原理            | 数据集大小  | 适用场景             |
| --------- | ------------- | ------ | ---------------- |
| YOLO 内置增强 | 每个 epoch 随机变换 | 不变     | 通用，训练时自动应用       |
| 离线增强      | 训练前物理扩充数据     | 增加 N 倍 | 数据量极少，或少数类别需要过采样 |

Thinking：YOLO 内置增强和离线增强可以结合使用么？ 
可以结合使用： 
• YOLO 内置增强: 通过`model.train()` 的参数控制 
• 离线增强: `train_yolo_enhanced.py` 中的策略4, 使用`albumentations` 库


> [!info] Albumentations
> Albumentations 是专为计算机视觉设计的高性能图像增强库，支持边界框、分割掩膜同步变换，比PIL 快10-100倍。提供300+种变换（模糊、畸变、天气模拟等），是工业检测离线增强的首选工具。

### 7.4 钢铁缺陷增强参数推荐

```python
model.train(
    data="dataset.yaml",
    epochs=150, batch=16, imgsz=640,
    
    # 几何变换: 钢铁缺陷方向不固定
    fliplr=0.5,       # 水平翻转
    flipud=0.5,       # 垂直翻转
    degrees=15.0,     # 随机旋转
    translate=0.15,   # 随机平移
    scale=0.5,        # 随机缩放
    
    # 颜色变换: 模拟光照和材料差异
    hsv_h=0.02,       # 色调偏移 (不同材料批次)
    hsv_s=0.7,        # 饱和度变化 (光照变化)
    hsv_v=0.5,        # 明度变化 (亮度变化)
    
    # 高级增强: YOLO核心技术
    mosaic=1.0,       # Mosaic (4张拼1张)
    mixup=0.15,       # MixUp (图像混合)
    copy_paste=0.15,  # Copy-Paste (目标复制)
    erasing=0.3,      # 随机擦除 (防止过拟合)
)
```

![[Pasted image 20260608160536.png]]

![[Pasted image 20260608160544.png]]
![[Pasted image 20260608160554.png]]
## 8. YOLO 模型训练与调优

### 8.1 数据集配置
YOLO 训练需要 `dataset.yaml` 指定数据路径和类别：
```yaml
path: /path/to/steel_data   # 数据集根目录
train: train/train.txt      # 训练集图片路径列表
val: train/val.txt          # 验证集
test: train/test.txt        # 测试集

names:
  0: crazing
  1: inclusion
  2: pitted_surface
  3: scratches
  4: patches
  5: rolled-in_scale
```

```python
def create_dataset_yaml():
    """动态生成 dataset.yaml, 自动适配当前机器的路径"""
    yaml_content = {
        "path": STEEL_DATA_DIR,
        "train": "train/train.txt",
        "val": "train/val.txt",
        "test": "train/test.txt",
        "names": CLASS_NAMES,  # {0: "crazing", 1: "inclusion", ...}
    }
    
    yaml_path = os.path.join(BASE_DIR, "dataset_local.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)
        
    return yaml_path
```

不同机器（本地 / AutoDL）路径不同，手写 yaml 容易出错。
这个函数动态生成 `dataset_local.yaml`。

### 8.2 基线训练

```python
device = detect_device(args.device)  # 自动检测，有GPU用GPU
is_cpu = (device == "cpu")
epochs = 1 if is_cpu else 100        # CPU只跑1轮验证流程
batch = 4 if is_cpu else 16

model = YOLO("yolo-cases/yolov12.yaml")  # 从配置创建 YOLOv12-nano
results = model.train(
    data=dataset_yaml,
    epochs=epochs, batch=batch, imgsz=640,
    patience=50,    # 早停：50轮无提升则停止
    mosaic=1.0,     # Mosaic 数据增强
    mixup=0.1,      # MixUp 增强
)
```

训练脚本 `train_and_predict.py` 的基本思路：
- 自动检测 CPU/GPU，有 GPU 用 GPU。
- CPU 环境只跑 1 个 epoch，用于验证流程。
- GPU 环境正式训练，默认可跑 100 个 epoch。
- 使用 `patience=50` 做早停。
- 开启 `mosaic`、`mixup` 等基础增强。

本地 CPU 快速验证：
```bash
python train_and_predict.py
# 自动检测到 CPU，只跑 1 个 epoch，用于验证流程
```

AutoDL GPU 正式训练：
```bash
python train_and_predict.py --device 0 --epochs 100 --batch 16
```

### 8.3 六种训练调优策略

| 策略             | 做法                        | 适用点             |
| -------------- | ------------------------- | --------------- |
| 1. 基线训练        | `yolo12n.pt`，默认参数         | 快速建立 baseline   |
| 2. 数据增强调优      | 翻转、旋转、Mosaic、MixUp、HSV、擦除 | 钢铁缺陷方向不固定、光照变化大 |
| 3. 更大模型 + 更大输入 | `yolo12s.pt`，`imgsz=1280` | 保留更多缺陷细节，提高精度   |
| 4. 离线数据增强      | 用 Albumentations 物理扩充数据   | 样本少或少数类不足       |
| 5. 测试时增强 TTA   | 推理时 `augment=True`        | 不重训也可提高精度，但速度变慢 |
| 6. 置信度阈值调优     | 遍历 `conf` 阈值              | 平衡误报与漏检         |

#### 策略1：基线训练（默认参数）:
```python
model = YOLO("yolo12n.pt") # 预训练模型
model.train(data=DATASET_YAML, epochs=100, batch=16, imgsz=640)
```

#### 策略2：数据增强调优:
```python
# 文件名：train_yolo_enhanced.py

model.train(
    data=DATASET_YAML,
    epochs=150, batch=16, imgsz=640,
    
    # 钢铁缺陷可能出现在任何方向 -> 增加旋转和翻转
    fliplr=0.5, flipud=0.5, degrees=15.0,
    
    # Mosaic: 4张图拼成1张, 增加小目标检测能力
    mosaic=1.0,
    
    # MixUp: 两张图混合, 增加泛化能力
    mixup=0.15,
    
    # Copy-Paste: 将目标复制粘贴到其他图, 适合目标较少的场景
    copy_paste=0.15,
    
    # 光照不均匀 -> 增加HSV增强
    hsv_h=0.02, hsv_s=0.7, hsv_v=0.5,
    
    # 擦除: 随机遮挡部分区域, 增加鲁棒性
    erasing=0.3,
)
```

#### 策略3：更大模型 + 更大输入:
```python
model = YOLO("yolo12s.pt") # small 模型, 比 nano 更强
model.train(
    data=DATASET_YAML,
    epochs=150, batch=8,
    imgsz=1280,        # 更大输入, 保留更多缺陷细节
    cos_lr=True,       # 余弦退火学习率, 训练更稳定
)
```
**特点**：精度更高，但训练/推理速度更慢、显存（VRAM）需求更大。
**硬件建议**：建议 GPU 显存 >= 12GB。

#### 策略4：离线数据增强:

```python
# 文件名：train_yolo_enhanced.py
import albumentations as A

transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    
    # CLAHE: 对比度受限自适应直方图均衡化, 增强缺陷可见性
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3),
    A.RandomBrightnessContrast(p=0.5),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, p=0.5),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))
```

##### Thinking：和 YOLO 内置增强的区别是什么？
- **YOLO 内置增强**：每个 epoch 在内存中进行随机变换，**不改变**硬盘上数据集的大小。
- **离线增强**：直接生成新的图片并保存到硬盘上，**物理扩充**数据集，从而增加总数据量。

> **结论**：两者并不冲突，在实际项目中**完全可以结合使用**，以最大化提升模型的泛化能力。
#### 策略5：测试时增强 (TTA):

```python
# 文件名：train_yolo_enhanced.py

results = model.predict(
    source=test_dir,
    conf=0.25,
    augment=True,  # 开启TTA：对同一张图做多次变换，取预测并集
)
```
- **优点**：不需要重新训练模型，属于“白嫖”精度的纯推理端技巧。
- **缺点**：推理速度变慢约 **2-3 倍**（因为同一张图在后台被复制、变换并预测了多次）。
#### 策略6：置信度阈值调优
**默认 `conf=0.25`，但最优值取决于具体数据集和业务需求：**

```python
# 文件名：train_yolo_enhanced.py

thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
for conf in thresholds:
    results = model.val(data=DATASET_YAML, conf=conf, verbose=False)
    print(f"conf={conf:.2f} mAP50={results.box.map50:.4f} "
          f"Precision={results.box.mp:.4f} Recall={results.box.mr:.4f}")
```
##### Thinking：降低或者提高阈值的作用是什么？
- **📉 降低阈值**：**召回率（Recall）提高**。模型会变得更“敏感”，放过任何一丝蛛丝马迹。
    - _适用场景_：非常适合“宁可错检（多检），绝不漏检”的工业缺陷检测场景。
- **📈 提高阈值**：**精准率（Precision）提高**。模型会变得更“谨慎”，只有极度确信时才报出缺陷。
    - _适用场景_：适合需要**严格减少误报、降低假阳性**的自动化流水线场景。
### 8.4 评估指标
模型画的框和真实缺陷框的重合度(IoU)

| 指标          | 含义                   | 工业场景关注度 |
| ----------- | -------------------- | ------- |
| `mAP50`     | IoU >= 0.5 时的平均精度    | 高，主要指标  |
| `mAP50-95`  | IoU 从 0.5 到 0.95 的平均 | 中，竞赛常用  |
| `Precision` | 检测到的缺陷中，真正有缺陷的比例     | 高，控制误报  |
| `Recall`    | 所有真实缺陷中，被检测到的比例      | 极高，控制漏检 |
Precision（精确率 / 查准率）
Recall（召回率 / 查全率）


Thinking：在工业场景中，Recall 和 Precission 哪个更重要？ 
	Recall (召回率) 通常比 Precision 更重要 
	=> 漏检一个缺陷可能导致产品质量事故, 而误检只是多复查一次


混淆矩阵：

|  | 预测有缺陷 | 预测无缺陷 |
|---|---|---|
| 实际有缺陷 | TP，检对 | FN，漏检 |
| 实际无缺陷 | FP，误报 | TN，检对 |

公式：
```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
```

### 8.5 AP、mAP 与 IoU

- AP：单个类别在不同置信度阈值下的 Precision-Recall 曲线面积。
- mAP：所有类别 AP 的平均值。
- IoU：预测框与真实框的交集面积 / 并集面积。
- `mAP50`：IoU >= 0.5 就算检测正确，更关注能不能找到缺陷。
- `mAP50-95`：从 0.5 到 0.95 多个 IoU 阈值平均，更关注定位精度。


#### IoU (交并比)
判断 **检测框画得准不准** 的标准：

$$\text{IoU} = \frac{\text{预测框 与 真实框 的交集面积}}{\text{两者的并集面积}}$$

- **IoU = 1.0** $\rightarrow$ 完全重合
- **IoU = 0.5** $\rightarrow$ 重合一半
- **IoU = 0.0** $\rightarrow$ 完全没重合

> **$\text{IoU} \ge \text{阈值}$**，算检测正确（TP）；否则算错误（FP）。阈值越高，对定位精度要求越严格。
#### mAP50 vs mAP50-95

|**指标**|**IoU 阈值**|**含义**|
|---|---|---|
|**mAP50**|固定 0.5|框大致对上就算对，工业场景主要看这个|
|**mAP50-95**|0.5, 0.55, 0.6, ..., 0.95 取平均|从宽松到严格取 10 个阈值求平均，竞赛常用|

- **mAP50**：框画得差不多就行（$\text{IoU} \ge 50\%$ 即正确） $\Rightarrow$ 关注 **能不能找到缺陷**
- **mAP50-95**：框还得画得特别准（$\text{IoU} = 0.95$ 时几乎要像素级对齐） $\Rightarrow$ 关注 **定位精不精确**

> **结论**：一般 $\text{mAP50} > \text{mAP50-95}$，因为高 IoU 阈值很难达到。
### 8.6 生成竞赛提交文件

```bash
python train_and_predict.py --predict_only --model ./runs/steel_train/weights/best.pt
python train_and_predict.py --predict_only --model ./models/best.pt --tta --conf 0.15
```

---

## 9. VLM 多模态方案

### 9.1 为什么要用 VLM

YOLO 很强，但有两个局限：

- 需要标注数据训练：新缺陷出现时，需要收集数据、标注、重训练，周期较长。
- 可解释性弱：通常只输出“是什么、在哪里”，不能解释为什么。
VLM 的价值：
- 可通过 Prompt 做零样本缺陷识别。
- 能输出自然语言分析，适合复审与解释。
- 新缺陷或新场景可以先用 Prompt 快速验证。
### 9.2 VLM 缺陷检测流程

目标脚本：`test_vlm_detect.py` 与 `detection_engine.py` 中的 `VLMDetector`。

核心流程：
```text
输入图片 → Base64 编码 → 构造 Prompt → 调用 VLM API → 解析 bbox_2d → 坐标转换 → 画框标注 → 输出结果
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--image` | `yolo-cases/steel_data/train/images/0.jpg` | 待检测图片路径 |
| `--model` | `qwen3-vl-plus` | VLM 模型名称 |
| `--save` | `vlm_result_<原文件名>.jpg` | 标注图保存路径 |

### 9.3 Prompt 设计

```python
 DEFAULT_PROMPT = """你是一个钢铁表面缺陷检测专家。请仔细分析这张钢铁表面图片,检测所有缺陷并用边界框标注位置。

可能的缺陷类型:
- crazing (龟裂): 表面呈现网状细小裂纹
- inclusion (夹杂): 表面有异物嵌入或杂质
- pitted_surface (点蚀): 表面有凹坑或麻点
- scratches (划痕): 表面有线状刮痕
- patches (斑块): 表面有不规则色斑或区域变色
- rolled-in_scale (氧化铁皮压入): 表面有氧化皮被压入的痕迹

请检测图中所有缺陷并返回其位置坐标,输出格式如下:
[{"bbox_2d": [x1, y1, x2, y2], "label": "缺陷英文名", "description": "简要描述缺陷特征"}]

如果没有检测到缺陷,返回空数组: []"""
```
### 9.4 坐标转换

| 模型版本       | 定位格式                                      | 坐标范围     | 处理方式                  |
| ---------- | ----------------------------------------- | -------- | --------------------- |
| Qwen-VL 初代 | `<ref>文字</ref><box>(x1,y1),(x2,y2)</box>` | `0-1000` | 正则提取                  |
| Qwen2.5-VL | `{"bbox_2d": [x1,y1,x2,y2]}`              | 绝对像素值    | 直接使用                  |
| Qwen3-VL   | `{"bbox_2d": [x1,y1,x2,y2]}`              | `0-1000` | `coord / 1000 * size` |

> [!warning] Qwen3-VL 坐标
> Qwen3-VL 输出通常是 `0-1000` 归一化坐标，必须转换为原图像素坐标，否则画框会漂移。

### 9.5 Qwen-VL 模型选择

#### DashScope 可用模型（Qwen3-VL 系列）

| **模型名称**                        | **类型**  | **上下文** | **特点**              |
| ------------------------------- | ------- | ------- | ------------------- |
| **qwen3-vl-plus**               | API     | 262K    | 性能最强，支持 thinking 模式 |
| **qwen3-vl-flash**              | API     | 262K    | 快速版，性能超越开源 30B      |
| **qwen3-vl-235b-a22b-thinking** | 开源(MoE) | 131K    | 235B MoE，思考模式       |
| **qwen3-vl-235b-a22b-instruct** | 开源(MoE) | 131K    | 235B MoE，指令模式       |
| **qwen3-vl-32b-thinking**       | 开源      | 131K    | 32B，思考模式            |
| **qwen3-vl-32b-instruct**       | 开源      | 131K    | 32B，指令模式            |
| **qwen3-vl-30b-a3b-thinking**   | 开源(MoE) | 131K    | 30B MoE，思考模式        |
| **qwen3-vl-30b-a3b-instruct**   | 开源(MoE) | 131K    | 30B MoE，指令模式        |
| **qwen3-vl-8b-thinking**        | 开源      | 131K    | 8B，思考模式，可本地部署       |
| **qwen3-vl-8b-instruct**        | 开源      | 131K    | 8B，指令模式，可本地部署       |


| 场景         | 推荐模型                     | 理由                   |
| ---------- | ------------------------ | -------------------- |
| 本项目钢铁缺陷检测  | `qwen3-vl-plus`          | 定位精度较高，`bbox_2d` 支持好 |
| 快速测试 / 低成本 | `qwen3-vl-flash`         | 速度快、成本低              |
| 本地私有部署     | `qwen2.5-vl-7b-instruct` | 单卡 24G 可部署           |
| 复杂视觉推理     | `qvq-max`                | 分析更深入                |
| OCR        | `qwen-vl-ocr`            | 文字识别专项优化             |



#### 物体定位注意事项：

1. **图片分辨率**：Qwen2.5-VL 在 `480x480` 到 `2560x2560` 范围内定位效果最佳，超出此范围可能出现检测框漂移。
2. **Qwen3-VL 坐标归一化**：输出 `[0, 1000]` 范围，必须乘以图像尺寸才能得到像素坐标。
3. **Prompt 工程**：明确要求 `{"bbox_2d": [x1, y1, x2, y2], "label": "..."}` 格式，避免模型输出自由文本。
4. **Markdown 包裹**：模型有时会把 JSON 放在 ` ```json ... ``` ` 代码块中，需预处理去除。
5. **Thinking 模式**：Qwen3-VL 的 thinking 系列模型会输出 `<think>...</think>` 思考过程，需要剥离后再解析。
### 9.6 检测引擎封装

统一封装 `YOLODetector` 与 `VLMDetector`，使用统一数据结构：

```python
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

@dataclass
class DetectionBox:
    """单个检测框"""
    class_id: int
    class_name: str
    confidence: float
    x1: float  # 左上角 x
    y1: float  # 左上角 y
    x2: float  # 右下角 x
    y2: float  # 右下角 y


@dataclass
class DetectionResult:
    """检测结果 (YOLO 和 VLM 共用)"""
    model_type: str                              # "yolo" 或 "vlm"
    image_path: str
    boxes: list = field(default_factory=list)     # YOLO 的检测框
    vlm_text: str = ""                            # VLM 的文本分析结果
    vlm_defect_types: list = field(default_factory=list)
    inference_time: float = 0.0
    annotated_image: Optional[np.ndarray] = None
```

封装目标：

- 上层工作台不关心底层模型差异。
- YOLO 与 VLM 都返回统一结果结构。
- 便于统一保存数据库、渲染标注图、导出 Bad Case。

### 9.7 YOLO vs VLM

| **维度**    | **YOLO (YOLOv12n)** | **VLM (Qwen-VL)** |
| --------- | ------------------- | ----------------- |
| **定位精度**  | 像素级 bbox，可精确标出缺陷位置  | 无 bbox，只能判断"有/无"  |
| **推理速度**  | ~10ms/张 (GPU)       | ~2-5s/张 (API调用)   |
| **分类准确率** | 高 (在训练过的类别上)        | 中 (零样本，有时会误判)     |
| **新缺陷适应** | 需要新数据+重训练 (天/周)     | 改 Prompt 即可 (分钟)  |
| **部署成本**  | 本地 GPU/CPU，无额外费用    | API 有调用费用         |
| **可解释性**  | 只输出框和分数             | 可解释为什么            |
| **适合场景**  | 产线实时检测              | 辅助分析、复审、新场景验证     |
#### 核心结论
- **产线实时检测用 YOLO**：速度快、精度高、可离线部署
- **辅助分析/复审用 VLM**：零样本能力、自然语言解释、快速适应新场景

工业质检中两种AI方案的协作模式:
	YOLO做主力检测, VLM做辅助分析

![[Pasted image 20260609143345.png]]

---

## 10. AI 质检工作台

### 10.1 工作台目标

基于 Gradio 搭建 5 个 Tab：

```text
[缺陷检测] | [检测记录] | [统计分析] | [数据导出] | [竞赛提交]
```

整体能力：
- Gradio Web 界面。
- YOLO / VLM 双引擎检测。
- SQLite 记录检测与审核状态。
- Bad Case 导出。
- 竞赛提交文件生成。

### 10.2 Tab1：缺陷检测

流程：
```text
上传图片 → 选择引擎（YOLO/VLM） → 检测 → 人工审核
```

核心逻辑：

- 如果选择 YOLO，则调用 `get_yolo_detector()`。
- 如果选择 VLM，则调用 `get_vlm_detector()`。
- 检测完成后保存到数据库。
- 返回标注图、格式化结果和日志 ID。
### 10.3 人工审核
每次检测后，质检人员可标记：

- 正确：检测结果正确。
- 误检：检测错误，如把正常当缺陷，或缺陷分类错误。
- 漏检：有缺陷但未检出。

审核状态映射：

| 前端显示 | 数据库存储 |
|---|---|
| 正确 | `correct` |
| 误检 | `wrong` |
| 漏检 | `missed` |
| 待审核 | `pending` |

### 10.4 Tab2：检测记录

功能：查看历史检测记录，支持按模型类型和审核状态筛选。

展示字段：

- ID。
- 模型类型。
- 缺陷数。
- 推理耗时。
- 审核状态。
- 图片名。
- 时间。

### 10.5 Tab3：统计分析

统计报告包括：

- 检测总数。
- 按模型类型统计，如 YOLO 检测次数、VLM 检测次数。
- 平均推理时间。
- 缺陷类别分布。
- 按审核状态统计：正确、误检、漏检、待审核。
- 审核准确率。

如果没有人工审核：

- 检测总数、模型统计、推理时间、缺陷类别分布正常展示。
- 审核状态全部为 `pending`。
- 审核准确率为空。

### 10.6 Tab4：数据导出

导出 Bad Case，用于下一轮模型迭代。

导出结构：
```python
exports/bad_cases_20260314_170000/
├── images/            # 原图复制过来
│   ├── 0.jpg
│   └── 5.jpg
├── bad_cases.csv      # 汇总表
│   image_name, model_type, review_status, review_note, detections, ...
│   0.jpg,  yolo,  wrong,  "左上角划痕误判为龟裂", [{"class_name":"crazing",...}]
│   5.jpg,  yolo,  missed, "右下角划痕未检出",  []
└── export_info.json   # 统计: wrong 几条, missed 几条
```

Bad Case 指审核标记为 `wrong` 或 `missed` 的记录，即模型犯错的样本。
### 10.7 Bad Case 如何用于训练

Bad Case 不能直接丢给 YOLO 训练，中间必须人工重新标注。

完整流程：

```text
模型检测 → 人工审核 → 导出 Bad Case → 人工重新标注 → 合并到训练集 → 重训练
```

示例：图片 `5.jpg` 漏检了一条划痕。

1. 导出后在 `images/` 得到 `5.jpg`。
2. 用 LabelImg 打开 `5.jpg`，标注漏掉的划痕，生成 `5.txt`。
3. 把 `5.jpg` 与 `5.txt` 加入训练集 `images/` 和 `labels/`。
4. 重新训练。

```bash
python train_and_predict.py --device 0 --epochs 100
```

### 10.8 Tab5：竞赛提交

功能：批量预测测试集并生成 `submission.csv`。

可调参数：

- `conf_threshold`：置信度阈值。
- `iou_threshold`：IoU 阈值。
- `use_tta`：是否启用测试时增强。

### 10.9 数据库设计

使用 SQLite 管理检测记录：

```sql
CREATE TABLE detection_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT NOT NULL,            -- 图片路径
    image_name TEXT NOT NULL,            -- 图片文件名
    model_type TEXT NOT NULL,            -- 'yolo' 或 'vlm'
    num_detections INTEGER DEFAULT 0,    -- 检测到的缺陷数
    detections_json TEXT,                -- YOLO检测框JSON
    vlm_text TEXT DEFAULT '',            -- VLM文本分析结果
    vlm_defect_types TEXT DEFAULT '',    -- VLM识别的缺陷类型
    inference_time REAL DEFAULT 0,       -- 推理耗时(秒)
    review_status TEXT DEFAULT 'pending',-- pending/correct/wrong/missed
    review_note TEXT DEFAULT '',         -- 审核备注
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

核心方法：

```python
class InspectionDB:
    def save_detection(self, result):  # 保存检测结果
    def update_review(self, log_id, status, note):  # 更新审核状态
    def get_records(self, model_type, review_status, limit): # 查询记录
    def get_statistics(self):          # 统计数据
    def get_bad_cases(self, model_type): # 获取所有 Bad Case
```

## 11. 持续改进闭环

### 11.1 工业场景核心痛点

模型上线后性能会逐渐衰减，原因包括：

- 产线环境变化：光照、材料批次、设备老化。
- 新缺陷类型出现。
- 边缘 Case 持续积累。

### 11.2 Bad Case 驱动迭代

核心思路：

```text
线上检测 → 人工审核 → 收集 wrong/missed → 导出重训练数据 → 人工复标 → 重新训练 → 回归验证 → 上线
```
![[Pasted image 20260609145013.png]]
重训练数据包结构：

```text
retrain_xxx/
├── images/             # 需要重新标注的图片
├── review_summary.csv  # 审核汇总：图片名、问题类型、审核备注、原始检测结果
└── retrain_notes.txt   # 重训练操作指南
```

### 11.3 模型迭代频率

| 阶段      | 迭代频率     | 触发条件                    |
| ------- | -------- | ----------------------- |
| 新产线上线初期 | 每 1-2 周  | Bad Case > 50 张         |
| 产线稳定运行  | 每 1-3 个月 | Bad Case > 200 张，或漏检率上升 |
| 发现新缺陷类型 | 立即       | 出现训练集中没有的缺陷             |

### 11.4 竞赛与工业应用差异

| 维度 | 竞赛 | 工业 |
|---|---|---|
| 目标 | mAP 分数最高 | 漏检率最低 + 满足产线节拍 |
| 置信度策略 | 调到 mAP 最优 | 偏低，宁可多检不可漏检 |
| 速度要求 | 通常不关注 | 硬约束，如 `<100ms/张` |
| 模型选择 | 可用大模型与集成 | 小模型优先，如 nano/small |
| 数据迭代 | 一次性竞赛 | 持续迭代，越用越好 |

> [!summary] 工业落地模式
> 竞赛追求指标极限；工业追求稳定可靠、实时性、可维护性与低成本部署。典型模式是云端 GPU 训练，本地端侧部署推理。

---

## 13. 项目复盘

### 13.1 AI 质检系统闭环

```text
数据集 → EDA → 标注检查 → 数据增强 → YOLO 训练 → VLM 辅助 → Gradio 工作台 → 人工审核 → Bad Case 导出 → 重训练
```

### 13.2 缺陷检测 AI 同事搭建步骤

1. 写 Python 脚本：封装 YOLO 与 VLM 检测能力，统一用 JSON 输出。
2. 写 `SKILL.md`：告诉 AI 这个脚本做什么、怎么调用、参数是什么。
3. 注册到 `openclaw.json`：把技能挂载到指定 Agent。
4. 同步到工作区：确保 `~/.openclaw/workspace/skills/` 下有最新文件。
5. 启动 Gateway 测试：通过对话验证 AI 能正确调用脚本并返回结果。

> [!quote] 关键理解
> AI 在这个体系中扮演“调度员”：理解自然语言请求，匹配合适技能，拼装命令行参数，执行脚本，再将结果翻译成用户能理解的语言。真正的缺陷检测逻辑仍在 Python 脚本里。

---

---

## 14. 面试题

### 14.1 项目理解类

#### Q1：这个 AI 质检项目解决的核心问题是什么？

解决传统人工目视检测速度慢、标准不一致、容易疲劳漏检、成本高的问题。项目用 YOLO 做实时缺陷定位与分类，用 VLM 做辅助解释和新缺陷分析，再通过 Gradio 工作台和 Bad Case 闭环实现持续迭代。

#### Q2：为什么工业质检里 Recall 往往比 Precision 更重要？

因为漏检意味着有缺陷产品可能流入后续环节，造成质量事故；误检通常只是多一次人工复查。因此工业场景常采用偏低的置信度阈值，优先保证召回率。

#### Q3：竞赛中的 AI 质检和真实工业落地有什么区别？

竞赛追求 mAP 分数，可以使用更复杂模型和后处理；工业落地更关注漏检率、稳定性、推理速度、维护成本和产线节拍，常优先选择可本地部署的小模型。

### 14.2 数据与训练类

#### Q4：为什么要先做 EDA？

EDA 用来理解数据集本身，包括类别分布、标注框尺寸、长宽比、每张图目标数和类别不均衡程度。它决定后续是否需要过采样、数据增强、调整输入尺寸或关注少数类召回。

#### Q5：类别不均衡会带来什么问题？怎么处理？

类别不均衡会让模型偏向样本多的类别，少数类召回率下降。可通过少数类过采样、离线增强、类别权重、Focal Loss、降低阈值和重点分析少数类 Bad Case 处理。

#### Q6：YOLO 标注格式是什么？

YOLO 每行标注格式为 `class_id x_center y_center width height`，其中坐标和宽高通常是相对图片尺寸归一化后的值。

#### Q7：数据增强为什么对缺陷检测重要？

缺陷数据通常样本少、类内差异大、类间相似。旋转、翻转、亮度变化、噪声、Mosaic、MixUp 等增强可以模拟真实产线变化，提高模型泛化能力。

### 14.3 模型与指标类

#### Q8：YOLO 和 VLM 在项目中如何分工？

YOLO 负责主力实时检测，速度快、定位稳定，适合产线部署；VLM 负责辅助分析、复审和新缺陷验证，能给自然语言解释，但速度慢、成本高。

#### Q9：mAP50 和 mAP50-95 有什么区别？

`mAP50` 只要求 IoU 大于 0.5，关注是否大致找到目标；`mAP50-95` 会在 0.5 到 0.95 多个 IoU 阈值上取平均，更关注定位精度，通常更严格。

#### Q10：如何解释 Precision 和 Recall？

Precision 表示“模型检出的缺陷里有多少是真的”，公式是 `TP / (TP + FP)`；Recall 表示“真实缺陷里有多少被检出”，公式是 `TP / (TP + FN)`。

#### Q11：置信度阈值调高或调低分别会怎样？

调低阈值会提高召回率，但误检可能增加；调高阈值会提高精度，但漏检可能增加。工业质检通常宁可多检，也要减少漏检。

### 14.4 系统设计类

#### Q12：为什么要设计人工审核和 Bad Case 闭环？

模型上线后会遇到光照变化、材料批次变化、新缺陷和边缘样本。人工审核能沉淀误检、漏检样本，Bad Case 经过复标后重新加入训练集，让模型持续变好。

#### Q13：Bad Case 能不能直接拿去训练？

不能直接训练。Bad Case 只是模型犯错的图片和检测结果，还需要人工重新标注，生成正确的 YOLO 标签，再合并到训练集进行重训练。

#### Q14：SQLite 在这个项目中存什么？

SQLite 保存检测记录、图片路径、模型类型、检测框 JSON、VLM 文本、推理耗时、审核状态、审核备注和创建时间，用于追踪检测历史和导出 Bad Case。

#### Q15：Gradio 工作台的 5 个 Tab 分别是什么？

分别是缺陷检测、检测记录、统计分析、数据导出和竞赛提交。它们对应从模型推理到人工审核、结果沉淀、Bad Case 导出和提交文件生成的完整流程。

#### Q16：OpenClaw 在项目中的价值是什么？

OpenClaw 把 YOLO 和 VLM 检测脚本封装成可被 Agent 调用的 Skill，让用户通过自然语言触发检测任务。它解决的是工具调度问题，不替代模型本身。

## 15. Obsidian 概念索引

- [[AI质检]]：工业视觉检测项目总览。
- [[YOLO]]：目标检测主力模型，适合实时产线检测。
- [[VLM]]：视觉语言模型，适合零样本分析、复审与解释。
- [[Qwen-VL]]：本项目 VLM 方案使用的多模态模型。
- [[EDA]]：探索性数据分析，用于理解类别、框尺寸与不均衡。
- [[数据增强]]：提升小样本检测泛化能力。
- [[labelImg]]：人工标注工具。
- [[Gradio]]：AI 质检工作台前端。
- [[SQLite]]：检测记录与审核状态数据库。
- [[Bad Case]]：误检、漏检等模型错误样本，是持续迭代的燃料。
- [[OpenClaw]]：将检测脚本技能化，搭建 AI 检测助理。
- [[Skills]]：OpenClaw 中可被 LLM 调用的工具能力。

## 16. 待办清单

- [ ] 用 3 分钟讲清项目背景、技术路线和工业价值。
- [ ] 准备 YOLO、VLM、Bad Case 闭环三类高频面试回答。
- [ ] 用一张图梳理“检测 → 审核 → 导出 → 复标 → 重训练”流程。
- [ ] 对比说明 `yolo-detect` 与 `vlm-detect` 的适用场景。
- [ ] 把 [[OpenClaw]] 作为单独专题复习。
