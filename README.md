# 基于状态感知动态图与 Mamba 的 ASD 分类

本仓库整理了 BIC 2026 论文 **State-Aware Dynamic Graph Learning with Mamba-Based Temporal Modeling for ASD Classification** 相关代码。论文作者：Yuxin Liu、Qiang Cai、Wenjing Yan。

论文链接：[ACM Digital Library，DOI: 10.1145/3809986.3810127](https://doi.org/10.1145/3809986.3810127)

## 研究内容

静息态 fMRI 中的脑功能连接会随时间变化。本文面向自闭症谱系障碍（ASD）分类，将脑活动表示为随时间演化的脑网络状态序列，并结合状态连接信息与 Mamba 的时序建模能力进行受试者分类。

论文方法主要包括以下步骤：

1. **脑状态识别**：在训练折数据上拟合群体级 HMM-MAR，识别重复出现的脑状态；论文实验设置使用 7 个状态。
2. **状态功能连接估计**：根据 HMM 状态后验概率加权计算各状态的 Pearson 功能连接，以保留状态归属的不确定性。
3. **动态图构建**：将每个脑状态表示为一张脑图，脑区为节点，状态特异的功能连接为边权。
4. **状态感知时序建模**：按照状态期望出现时间组织状态表示，并使用 Mamba 建模状态序列的时间依赖关系。
5. **统计特征融合与分类**：将学习到的时序表示与状态分数占比（FO）、平均驻留时间及状态切换统计融合，用于 ASD 分类。

## 代码结构

- `main_classification.py`：图序列分类模型及训练入口。
- `script/1d.py`：从 ROI 1D 时间序列准备图缓存并运行分类实验的脚本入口。
- `script/precompute_graph_cache.py`：分段、连接估计、图稀疏化与缓存生成。
- `utils/connectivity.py`：HMM/CAP 事件分段和连接计算工具。
- `graph_encoder.py`：分类脚本使用的图编码器实现。
- `selective_modeling/`：Mamba 与选择性状态空间模型组件。
- `utils/`：数据集、图结构、连接和位置编码等工具。

## 数据与运行

仓库不包含原始 fMRI、ROI 时间序列、受试者标签、预计算图缓存或训练权重。请根据数据集许可自行准备输入数据。

安装依赖：

```bash
pip install -r requirements.txt
```

查看分类入口参数：

```bash
python main_classification.py --help
```

查看 1D 时间序列及图缓存脚本参数：

```bash
python script/1d.py --help
```

运行前请按论文实验设置填写数据路径、数据划分、预处理与训练参数。复现实验还需要匹配论文使用的数据、依赖版本和随机种子。
