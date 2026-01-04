## 火灾检测数据合成与分类器（DNN/Transformer）

本项目实现了室内火灾检测数据的合成生成（4 种方法）与分类器训练/评估（DNN 与可选 Transformer），用于对比“仅原始数据”和“原始+合成数据”方案的模型表现，并输出评估表与可视化图表。

### 功能特性
- **数据合成（`src/fire_detection/synth/generator.py`）**：
  - 方法1：分布拟合 + 滑动窗口
  - 方法2：增强模板匹配
  - 方法3：优化时间序列增强
  - 方法4：TGAN（LSTM-GAN）时间序列合成（已修复）
- **模型训练（`dnn_classifier.py`）**：
  - DNN 与可选 Transformer 训练/验证/测试
  - 统一标准化（训练与评估一致），并支持严格无泄漏的组划分（按 `file_source`）
  - 早停与学习率调度
  - 合成数据仅加入训练集（验证/测试严格使用真实数据）
  - 类别不均衡处理（class weights）
  - 指标拓展：ROC-AUC(OvR)、MCC 等

### 目录结构（标准化）
```
火灾模xing/
  data/
    raw/
      Indoor Laboratory Fire Dataset/    # 原始数据集（本地，不提交仓库）
    processed/                           # 处理后的数据（可选输出）
  outputs/                               # 训练/评估输出（图表、模型、CSV、指标JSON）
  src/
    fire_detection/
      __init__.py
      models/
        __init__.py
        dnn.py                           # DNN 模型
        transformer.py                   # Transformer 模型
      training/
        trainer.py                       # 通用训练循环（早停、权重）
      evaluation/
        metrics.py                       # 指标计算统一入口
      utils/
        paths.py                         # 统一输出路径
      data/                              # 若后续迁移 DataProcessor / loaders
      synth/                             # 若后续迁移合成代码模块
  scripts/
    train.py                             # 示例化训练脚本（后续可接入真实数据管线）
  dnn_classifier.py                      # DNN/Transformer 训练评估主脚本
  transformer_classifier.py              # Transformer 模型与训练、评估工具
  src/fire_detection/synth/generator.py    # 合成数据生成（方法1-4）
  合成火灾数据_method*.csv                 # 生成的合成数据（输出，建议移到 outputs/）
  best_fire_dnn_model.pth                # 最佳 DNN 模型（输出，建议移到 outputs/）
  best_fire_transformer_model.pth        # 最佳 Transformer 模型（输出，建议移到 outputs/）
  tgan_fire_model.pth                    # TGAN 模型（输出，建议移到 outputs/）
  dnn_performance_comparison.csv         # 评估对比（输出，建议移到 outputs/）
  model_performance_comparison.png       # 评估图表（输出，建议移到 outputs/）
  火灾数据集合成数据散点图对比.png           # 合成质量对比图（输出，建议移到 outputs/）
  方法4修复后对比图.png                     # 方法4修复说明图（可选输出，建议移到 outputs/）
  系统完成总结.md                           # 项目总结
  README.md
  requirements.txt
  LICENSE
```

### 环境要求
- Python 3.9+（推荐）
- 依赖见 `requirements.txt`
- PyTorch 安装可根据本机 CUDA/CPU 环境选择官方镜像安装方式（若 `pip install torch` 失败，请参考 PyTorch 官网）

将 `src` 加入 Python 路径（解决 ModuleNotFoundError: No module named 'src'）：
```bash
# Windows PowerShell（当前仓库根目录）
$env:PYTHONPATH="$(Get-Location)\src"

# 或 Linux/macOS
export PYTHONPATH=$(pwd)/src
```

安装依赖：
```bash
pip install -r requirements.txt
```

### 数据准备
推荐将原始 CSV 放置在 `data/raw/Indoor Laboratory Fire Dataset/` 下；也兼容旧路径 `Indoor Laboratory Fire Dataset/`。可通过环境变量 `DATA_DIR` 指定数据目录。

### 快速开始
- 生成合成数据（方法1-4，并输出质量对比图与报告）：
```bash
python scripts/generate.py
```

- 训练与评估（DNN 与可选 Transformer，对比原始与原始+合成）：
```bash
python dnn_classifier.py
```

- 图形界面（推荐）
```bash
pip install -r requirements.txt
streamlit run scripts/app.py
```

- 消融实验（自动）：
```bash
python scripts/ablation.py --model both --extra method4
```

- 命令行生成合成数据：
```bash
python scripts/generate.py --methods method4
```

运行后将在 `outputs/` 或当前目录生成：
- `dnn_performance_comparison.csv`、`model_performance_comparison.png`
- 各方法的混淆矩阵图（`confusion_matrix_*.png`）
- 最佳模型权重（`.pth`）
  - 指标 JSON（若开启保存扩展指标）

### 清理与兼容说明
- 顶层 `dnn_classifier.py`、`transformer_classifier.py` 仍保留以兼容旧用法。数据生成功能已整合到 `src/fire_detection/synth/generator.py`。
- 推荐使用 `scripts/` + `src/` 新结构。确认无依赖后，可删除上述旧脚本与根目录同名输出文件（输出现已统一在 `outputs/`）。

### 重要说明
- 本项目已统一“训练/评估阶段特征预处理”，避免重复标准化造成的评估偏差。
- Transformer 的评估改为使用其测试集中的序列与标签，确保与训练处理链一致。
- 合成数据在合并前会使用与原始数据一致的 `StandardScaler` 进行变换；合成标签也会映射到与原始一致的编码空间。

### 常见问题
- Torch 安装失败：请根据显卡/CUDA 版本在 PyTorch 官网选择对应指令安装。
- 中文路径兼容：Windows 下已实测；若在部分环境遇到中文路径问题，请将工程目录改为英文路径。

### 许可证
本项目采用 MIT 许可证，详见 `LICENSE`。


