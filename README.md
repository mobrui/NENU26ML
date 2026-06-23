# Credit Card Fraud Detection

基于随机森林与 SMOTE 的信用卡欺诈检测，使用 Kaggle [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)。

## 方法

| 环节 | 方案 |
|------|------|
| 数据预处理 | 去重 → 多数类降采样 (60k) → 80/20 分层划分 |
| 特征工程 | Time sin/cos 周期编码, Amount RobustScaler |
| 不平衡处理 | SMOTE 过采样 (仅训练集) + class_weight='balanced_subsample' |
| 模型 | Random Forest |
| 超参数搜索 | RandomizedSearchCV, 3 折 CV, 30 次迭代, 目标 PRAUC |
| 阈值优化 | PR 曲线上最大化 F1 |
| 评估 | PRAUC 为主, F1/Recall/Precision 为辅 |

## 超参数

```
n_estimators=500  max_depth=25  min_samples_split=2
min_samples_leaf=1  max_features=sqrt
```

## 结果

| 指标 | 默认阈值 (0.5) | 调优阈值 |
|------|---------------|---------|
| PRAUC | 0.8806 | 0.8806 |
| F1 | — | 0.8864 |
| Recall | 0.8526 | 0.8526 |
| Precision | 0.8860 | 0.9231 |
| FP | 6 | 3 |

## 使用

```bash
# 安装依赖
pip install -r requirements.txt

# 训练模型 (~20-30 min)
python main.py

# 生成中文图表
python plot_all_cn.py

```

## 文件结构

```
├── main.py                      # 模型训练与超参数搜索
├── plot_all_cn.py               # 13 张中文分析图表
├── figures_cn/                  # 图表输出目录
├── data.csv/                    # 数据集
│   ├── 00_algorithm_flowchart.png
│   ├── 01_class_distribution.png
│   ├── ...
│   └── 05_v_features/           # V1-V28 密度分布
└── requirements.txt
```

## 数据集

- 来源: Kaggle Credit Card Fraud Detection
- 规模: 284,807 笔交易, 31 列 (Time, V1-V28, Amount, Class)
- 欺诈: 492 笔 (0.172%), 极度不均衡
