# 基于神经网络的货车车型识别系统

基于 MIO-TCD 数据集，使用 ResNet-18 (+ CBAM 注意力机制) 实现货车车型三分类的深度学习系统，包含完整的数据处理、模型训练、ONNX 推理和 PyQt5 图形界面。

## 项目结构

```
TXJ/
├── checkpoints/                # 模型权重
│   ├── best.pt                 # PyTorch 训练好的最佳模型 (42.7 MB)
│   ├── best.onnx               # ONNX 导出模型
│   ├── best.onnx.data          # ONNX 外部数据
│   ├── best.onnx.meta.json     # ONNX 元数据 (类别名、图像尺寸)
│   └── metrics_val.json        # 验证集指标
├── data/
│   ├── splits/                 # 数据集划分文件
│   │   ├── train.csv / val.csv / test.csv
│   │   └── split_manifest.json
│   └── image_dataset/          # ImageFolder 格式数据集 (已生成)
├── MIO-TCD_trucks/             # 原始数据
│   ├── gt_train_trucks_only.csv
│   └── train/                  # 原始图像目录
├── scripts/
│   ├── md_to_word.py           # Markdown → Word 论文转换
│   └── inspect_docx.py         # Word 模板检查工具
├── truck_cls/                  # 核心代码包
│   ├── config.py               # 全局配置 (路径、超参数)
│   ├── model.py                # ResNet-18 + CBAM 模型定义
│   ├── dataset.py              # 数据增强与数据集工具
│   ├── train.py                # 训练脚本
│   ├── eval_test.py            # 测试集评估
│   ├── inference.py            # PyTorch 推理
│   ├── inference_onnx.py       # ONNX Runtime 推理
│   ├── export_onnx.py          # ONNX 模型导出
│   ├── split_logic.py          # 分层划分逻辑
│   ├── split_data.py           # 数据划分 CLI
│   ├── materialize_image_dataset.py  # CSV → ImageFolder 物化
│   └── gui_app.py              # PyQt5 图形界面
├── requirements.txt            # 完整依赖
├── requirements_gui.txt        # 轻量 GUI 依赖 (仅 ONNX 推理)
└── .gitignore
```

## 环境配置

### 完整环境 (训练 + 推理 + GUI)

```bash
pip install -r requirements.txt
```

### 轻量环境 (仅 ONNX 推理 + GUI，无需 PyTorch)

```bash
pip install -r requirements_gui.txt
```

## 使用方法

### 1. 数据准备

项目已包含划分好的数据集，如需重新处理：

```bash
# 分层划分数据集 (70% 训练 / 15% 验证 / 15% 测试)
python -m truck_cls.split_data

# 将图像物化为 ImageFolder 目录结构
python -m truck_cls.materialize_image_dataset
```

### 2. 模型训练

```bash
# 从头训练
python -m truck_cls.train

# 断点续训 (自动使用较小学习率 3e-5)
python -m truck_cls.train --resume
```

训练使用以下策略：
- **优化器**: AdamW
- **学习率调度**: CosineAnnealingLR
- **损失函数**: 带类别权重的 CrossEntropyLoss
- **采样器**: WeightedRandomSampler (解决类别不平衡)
- **早停**: 基于 macro F1，patience=8

### 3. 模型评估

```bash
python -m truck_cls.eval_test
```

### 4. ONNX 导出

```bash
python -m truck_cls.export_onnx
```

### 5. 图形界面

```bash
# 使用 PyTorch 推理后端 (需安装 PyTorch)
python -m truck_cls.gui_app

# 使用 ONNX 推理后端 (轻量，无需 PyTorch)
python -m truck_cls.gui_app --onnx

# 优先 ONNX，回退到 PyTorch
python -m truck_cls.gui_app --onnx-fallback
```

GUI 功能：
- **单图识别**: 选择图片，显示类别和置信度
- **识别历史**: SQLite 存储的查询记录，支持删除、清空、导出 CSV
- **批量识别**: 选择文件夹批量处理

## 模型性能

| 指标 | 值 |
|------|------|
| 验证集准确率 | 97.33% |
| Macro F1 | 0.924 |

| 类别 | Precision | Recall | F1 | 样本数 |
|------|-----------|--------|------|--------|
| 铰接式货车 (articulated_truck) | 0.935 | 0.944 | 0.939 | 1,552 |
| 皮卡 (pickup_truck) | 0.991 | 0.996 | 0.993 | 7,636 |
| 单体式货车 (single_unit_truck) | 0.870 | 0.810 | 0.839 | 768 |

## 数据集

基于 [MIO-TCD](https://www.kaggle.com/c/nexar-light-classification) 数据集，筛选货车相关类别共 66,372 张图像：

| 类别 | 总数 | 训练 | 验证 | 测试 |
|------|------|------|------|------|
| articulated_truck | 10,346 | 7,242 | 1,552 | 1,552 |
| pickup_truck | 50,906 | 35,634 | 7,636 | 7,636 |
| single_unit_truck | 5,120 | 3,584 | 768 | 768 |

## 技术栈

- **PyTorch** — Meta 开源的深度学习框架，提供动态计算图与自动微分机制，支持 GPU 加速训练与灵活的模型定义
- **torchvision** — PyTorch 官方计算机视觉工具库，提供 ImageNet 预训练模型（本项目使用 ResNet-18）、图像变换与数据加载管线
- **ResNet-18** — 2015 年 He 等人提出的残差网络，通过跳跃连接（Skip Connection）解决深层网络梯度退化问题，18 层结构在精度与效率间取得良好平衡
- **CBAM (Convolutional Block Attention Module)** — 2018 年 Woo 等人提出的轻量注意力模块，串联通道注意力（Channel Attention）与空间注意力（Spatial Attention），使模型聚焦于关键特征区域，提升分类性能
- **ONNX (Open Neural Network Exchange)** — 微软与 Facebook 联合推出的开放神经网络交换格式，实现模型跨框架互操作，将训练好的 PyTorch 模型导出为统一中间表示
- **ONNX Runtime** — 微软开源的高性能推理引擎，对 ONNX 模型进行图优化与算子融合，相比原生 PyTorch 推理可提升 2-5 倍吞吐量，且部署时无需安装完整的 PyTorch 依赖
- **PyQt5** — Qt 公司 Qt5 框架的 Python 绑定，提供信号-槽（Signal-Slot）事件驱动机制与丰富的 GUI 组件，用于构建跨平台桌面应用界面
- **pandas** — Python 数据分析核心库，提供 DataFrame 结构与高效的 CSV 读写、数据筛选、分组统计等功能，用于数据集划分与标签管理
- **scikit-learn** — Python 机器学习工具库，本项目使用其 `train_test_split` 实现分层抽样（Stratified Split），确保训练/验证/测试集中类别比例一致
- **Pillow (PIL)** — Python 图像处理标准库，支持 JPEG/PNG 等格式的读取、缩放与色彩空间转换，作为图像解码与预处理的底层引擎
- **OpenCV (cv2)** — Intel 开源的计算机视觉库，提供高效的图像 I/O、仿射变换与像素级操作，在本项目中用于图像的读取与预处理
- **python-docx** — Python 操作 Word 文档 (.docx) 的库，支持段落、表格、样式与交叉引用的编程生成，用于将 Markdown 论文源稿转换为符合学校模板要求的 Word 文档
- **AdamW** — 2017 年 Loshchilov 等人提出的解耦权重衰减优化器，将正则化项从梯度更新中分离，相比标准 Adam 具有更好的泛化性能
- **CosineAnnealingLR** — 余弦退火学习率调度策略，学习率按余弦函数从初始值平滑衰减至最低值，有助于模型收敛到更优解
- **WeightedRandomSampler** — PyTorch 提供的加权随机采样器，通过为少数类样本赋予更高采样概率来缓解类别不平衡问题
- **CrossEntropyLoss (带类别权重)** — 交叉熵损失函数，通过为不同类别设置差异化的损失权重，使模型在训练时更加关注难分类的少数类别
