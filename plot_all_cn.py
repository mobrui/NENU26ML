import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.font_manager as fm
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = "figures_cn"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_style("whitegrid")

_font_path = 'C:/Windows/Fonts/simhei.ttf'
fm.fontManager.addfont(_font_path)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

RANDOM_STATE = 42
PRAUC_VALUE = None
BEST_THRESHOLD = None
BEST_PARAMS = {
    'n_estimators': 500, 'max_depth': 25, 'min_samples_split': 2,
    'min_samples_leaf': 1, 'max_features': 'sqrt'
}

print("加载数据...")
df = pd.read_csv("data.csv")
print(f"原始: {df.shape}")

df = df.drop_duplicates().reset_index(drop=True)
print(f"去重后: {df.shape}")

df['Time_hour'] = (df['Time'] / 3600).astype(int)
df['Time_min'] = ((df['Time'] % 3600) / 60).astype(int)
df['Amount_log'] = np.log(df['Amount'] + 0.01)

df_fraud = df[df['Class'] == 1]
df_normal = df[df['Class'] == 0]

print(f"正常: {len(df_normal):,}, 欺诈: {len(df_fraud):,} ({len(df_fraud)/len(df)*100:.4f}%)")

print("\n训练最终模型用于生成 PR 曲线 / 特征重要性...")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (precision_recall_curve, confusion_matrix,
                             average_precision_score, f1_score,
                             accuracy_score, precision_score, recall_score,
                             roc_auc_score)

N_MAJORITY = 60000
fraud_mask = df['Class'] == 1
normal_mask = df['Class'] == 0
rng = np.random.RandomState(RANDOM_STATE)
sampled_idx = rng.choice(df[normal_mask].index, size=N_MAJORITY, replace=False)
df_sampled = pd.concat([
    df.loc[sampled_idx],
    df[fraud_mask]
], axis=0).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

X = df_sampled.drop(['Class', 'Time_hour', 'Time_min', 'Amount_log'], axis=1)
y = df_sampled['Class']

X['Time_sin'] = np.sin(2 * np.pi * X['Time'] / 86400)
X['Time_cos'] = np.cos(2 * np.pi * X['Time'] / 86400)
X = X.drop('Time', axis=1)

amount_scaler = RobustScaler()
X['Amount'] = amount_scaler.fit_transform(X[['Amount']])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

sm = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = sm.fit_resample(X_train, y_train)
print(f"SMOTE 后训练集: {X_train_smote.shape}")

rf = RandomForestClassifier(**BEST_PARAMS, random_state=RANDOM_STATE, n_jobs=-1, class_weight='balanced_subsample')
rf.fit(X_train_smote, y_train_smote)

y_prob = rf.predict_proba(X_test)[:, 1]

precisions, recalls, pr_thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)

PRAUC_VALUE = average_precision_score(y_test, y_prob)
BEST_THRESHOLD = pr_thresholds[np.argmax(f1_scores)]

y_pred_tuned = (y_prob >= BEST_THRESHOLD).astype(int)

_final_acc = accuracy_score(y_test, y_pred_tuned)
_final_prec = precision_score(y_test, y_pred_tuned)
_final_rec = recall_score(y_test, y_pred_tuned)
_final_f1 = f1_score(y_test, y_pred_tuned)
_final_roc_auc = roc_auc_score(y_test, y_prob)

feature_names = X_train.columns
importances = rf.feature_importances_
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
importance_df = importance_df.sort_values('Importance', ascending=False)

print(f"模型训练完成。PRAUC = {PRAUC_VALUE:.6f}")
print(f"最佳阈值 = {BEST_THRESHOLD:.6f}")
print(f"Top 5 特征: {importance_df.head(5)['Feature'].tolist()}")

print("\n开始生成图表...")

# Figure 1: 类别分布
print("  [1/13] 类别分布")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

class_counts = df['Class'].value_counts()
colors_class = ['#4575b4', '#d73027']
ax = axes[0]
bars = ax.bar(['正常 (0)', '欺诈 (1)'], class_counts.values, color=colors_class, edgecolor='white', width=0.5)
for bar, val, pct in zip(bars, class_counts.values, class_counts.values / class_counts.sum() * 100):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
            f'{val:,}\n({pct:.3f}%)', ha='center', fontsize=12, fontweight='bold')
ax.set_ylabel('样本数量', fontsize=13)
ax.set_title('原始数据类别分布', fontsize=15)
ax.set_yscale('log')

n_fraud_after = len(df_fraud)
n_normal_after = N_MAJORITY
after_counts = [n_normal_after, n_fraud_after]
ax = axes[1]
bars = ax.bar(['正常 (0)', '欺诈 (1)'], after_counts, color=colors_class, edgecolor='white', width=0.5)
for bar, val, pct in zip(bars, after_counts, [n_normal_after/(n_normal_after+n_fraud_after)*100,
                                                n_fraud_after/(n_normal_after+n_fraud_after)*100]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
            f'{val:,}\n({pct:.2f}%)', ha='center', fontsize=12, fontweight='bold')
ax.set_ylabel('样本数量', fontsize=13)
ax.set_title('降采样后类别分布', fontsize=15)

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/01_class_distribution.png')
plt.close()

# Figure 2: 时间分布
print("  [2/13] 时间分布")
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

ax = axes[0]
sns.kdeplot(data=df, x='Time_hour', hue='Class', fill=True, alpha=0.3,
            palette={0: '#4575b4', 1: '#d73027'}, ax=ax, common_norm=False)
ax.set_xlim([-0.5, 49])
ax.set_xlabel('时间（小时）', fontsize=13)
ax.set_ylabel('密度', fontsize=13)
ax.set_title('交易时间分布（按小时）', fontsize=15)
ax.legend(['正常', '欺诈'], fontsize=11)

ax = axes[1]
sns.kdeplot(data=df, x='Time_min', hue='Class', fill=True, alpha=0.3,
            palette={0: '#4575b4', 1: '#d73027'}, ax=ax, common_norm=False)
ax.set_xlim([-1, 61])
ax.set_xlabel('时间（小时内分钟数）', fontsize=13)
ax.set_ylabel('密度', fontsize=13)
ax.set_title('交易时间分布（按分钟）', fontsize=15)
ax.legend(['正常', '欺诈'], fontsize=11)

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/02_time_distribution.png')
plt.close()

# Figure 3: 金额分布
print("  [3/13] 金额分布")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
bp = ax.boxplot([df_normal['Amount'], df_fraud['Amount']],
                labels=['正常 (0)', '欺诈 (1)'],
                patch_artist=True, widths=0.5)
bp['boxes'][0].set_facecolor('#4575b4')
bp['boxes'][1].set_facecolor('#d73027')
for i, data in enumerate([df_normal['Amount'], df_fraud['Amount']]):
    stats = data.describe()
    ax.text(i+1, stats['75%'] + 50, f"中位数={stats['50%']:.1f}\n最大值={stats['max']:.1f}",
            ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('金额（美元）', fontsize=13)
ax.set_title('各类别金额分布（原始值）', fontsize=15)
ax.set_ylim([0, 3000])

ax = axes[1]
bp = ax.boxplot([df_normal['Amount_log'], df_fraud['Amount_log']],
                labels=['正常 (0)', '欺诈 (1)'],
                patch_artist=True, widths=0.5)
bp['boxes'][0].set_facecolor('#4575b4')
bp['boxes'][1].set_facecolor('#d73027')
ax.set_ylabel('log(金额 + 0.01)', fontsize=13)
ax.set_title('各类别金额分布（对数变换后）', fontsize=15)

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/03_amount_boxplot.png')
plt.close()

# Figure 4: 金额-时间散点图
print("  [4/13] 金额-时间散点图")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
ax.scatter(df_normal['Time_hour'], df_normal['Amount'], c='#4575b4', alpha=0.3, s=3, label='正常', rasterized=True)
ax.scatter(df_fraud['Time_hour'], df_fraud['Amount'], c='#d73027', alpha=0.8, s=15, label='欺诈', marker='x')
ax.set_xlabel('时间（小时）', fontsize=13)
ax.set_ylabel('金额（美元）', fontsize=13)
ax.set_title('金额-时间散点图（按类别着色）', fontsize=15)
ax.legend(fontsize=11)
ax.set_ylim([0, 4000])

ax = axes[1]
ax.scatter(df_normal['Time_hour'], df_normal['Amount_log'], c='#4575b4', alpha=0.2, s=3, label='正常', rasterized=True)
ax.scatter(df_fraud['Time_hour'], df_fraud['Amount_log'], c='#d73027', alpha=0.8, s=15, label='欺诈', marker='x')
ax.set_xlabel('时间（小时）', fontsize=13)
ax.set_ylabel('log(金额 + 0.01)', fontsize=13)
ax.set_title('对数金额-时间散点图（按类别着色）', fontsize=15)
ax.legend(fontsize=11)

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/04_amount_vs_time.png')
plt.close()

# Figure 5: V1-V28 特征密度分布 —— 每张独立
print("  [5/13] V 特征密度分布（28 张独立图）")
v_cols = [f'V{i}' for i in range(1, 29)]

os.makedirs(f'{OUT_DIR}/05_v_features', exist_ok=True)

for n, col in enumerate(v_cols, 1):
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        sns.kdeplot(data=df, x=col, hue='Class', fill=True, alpha=0.3, common_norm=False,
                    palette={0: '#4575b4', 1: '#d73027'}, ax=ax)
    except:
        sns.histplot(data=df, x=col, hue='Class', bins=80, alpha=0.4,
                     palette={0: '#4575b4', 1: '#d73027'}, ax=ax, stat='density')

    ax.set_xlabel(col, fontsize=13)
    ax.set_ylabel('密度', fontsize=13)
    ax.set_title(f'{col} 特征分布（按类别）', fontsize=15)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, ['正常', '欺诈'], fontsize=11)

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/05_v_features/05_{n:02d}_{col}_distribution.png')
    plt.close()

print(f"    28 张独立图已保存到 {OUT_DIR}/05_v_features/")

# Figure 6: 相关性热力图
print("  [6/13] 相关性热力图")
top_features = importance_df.head(15)['Feature'].tolist()
heatmap_cols = [c for c in ['Time_sin', 'Time_cos', 'Amount'] + top_features if c != 'Class']
df_heat = X.copy()
df_heat['Class'] = y.values
hm_cols_avail = [c for c in heatmap_cols if c in df_heat.columns] + ['Class']

fig, ax = plt.subplots(figsize=(16, 14))
corr = df_heat[hm_cols_avail].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0,
            linewidths=0.5, linecolor='white', square=True, ax=ax,
            cbar_kws={'shrink': 0.75}, vmin=-1, vmax=1)
ax.set_title('关键特征相关性热力图', fontsize=16)
plt.tight_layout()
fig.savefig(f'{OUT_DIR}/06_correlation_heatmap.png')
plt.close()

# Figure 7: 特征重要性
print("  [7/13] 特征重要性")
top20 = importance_df.head(20)[::-1]

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(range(len(top20)), top20['Importance'].values,
               color=['#d73027' if 'V' not in f else '#4575b4' for f in top20['Feature']],
               edgecolor='white', height=0.6)
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20['Feature'].values, fontsize=11)
ax.set_xlabel('特征重要性', fontsize=13)
ax.set_title('随机森林 - Top 20 特征重要性', fontsize=15)
ax.grid(alpha=0.3, axis='x')

for bar, val in zip(bars, top20['Importance'].values):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/07_feature_importance.png')
plt.close()

# Figure 8: 精确率-召回率曲线
print("  [8/13] 精确率-召回率曲线")
fig, ax = plt.subplots(figsize=(8, 7))

ax.plot(recalls, precisions, linewidth=2.5, color='#4575b4', label=f'PRAUC = {PRAUC_VALUE:.4f}')
best_idx = np.argmax(f1_scores)
ax.scatter(recalls[best_idx], precisions[best_idx], color='#d73027', s=150, zorder=5,
           label=f'最佳 F1 阈值 = {BEST_THRESHOLD:.4f}')
ax.fill_between(recalls, precisions, alpha=0.05, color='#4575b4')
ax.set_xlabel('召回率 (Recall)', fontsize=14)
ax.set_ylabel('精确率 (Precision)', fontsize=14)
ax.set_title('精确率-召回率曲线 (PR Curve)', fontsize=16)
ax.legend(fontsize=12, loc='lower left')
ax.grid(alpha=0.3)
ax.set_xlim([0, 1.01])
ax.set_ylim([0, 1.01])

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/08_pr_curve.png')
plt.close()

# Figure 9: F1-阈值曲线
print("  [9/13] F1-阈值曲线")
fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(pr_thresholds, f1_scores, linewidth=2.5, color='#4575b4')
ax.axvline(x=BEST_THRESHOLD, color='#d73027', linestyle='--', linewidth=2,
           label=f'最佳阈值 = {BEST_THRESHOLD:.4f}')
ax.fill_between(pr_thresholds, f1_scores, alpha=0.05, color='#4575b4')
ax.set_xlabel('决策阈值', fontsize=14)
ax.set_ylabel('F1 分数', fontsize=14)
ax.set_title('F1 分数 vs 决策阈值', fontsize=15)
ax.legend(fontsize=12)
ax.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/09_f1_vs_threshold.png')
plt.close()

# Figure 10: 混淆矩阵
print("  [10/13] 混淆矩阵")
cm = confusion_matrix(y_test, y_pred_tuned)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

ax = axes[0]
cm_df_display = pd.DataFrame(
    [[f'{cm[0,0]}', f'{cm[0,1]}'],
     [f'{cm[1,0]}', f'{cm[1,1]}']],
    index=['实际: 正常', '实际: 欺诈'],
    columns=['预测: 正常', '预测: 欺诈'])
sns.heatmap(cm, annot=cm_df_display.values, fmt='', cmap='Blues', ax=ax,
            annot_kws={'fontsize': 14, 'fontweight': 'bold'},
            cbar_kws={'shrink': 0.8},
            xticklabels=['预测正常', '预测欺诈'],
            yticklabels=['实际正常', '实际欺诈'])
ax.set_title(f'混淆矩阵（阈值={BEST_THRESHOLD:.4f}）', fontsize=14)
ax.set_ylabel('实际类别', fontsize=13)
ax.set_xlabel('预测类别', fontsize=13)

cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
cm_norm_display = pd.DataFrame(
    [[f'{cm_norm[0,0]:.4f}', f'{cm_norm[0,1]:.4f}'],
     [f'{cm_norm[1,0]:.4f}', f'{cm_norm[1,1]:.4f}']],
    index=['实际: 正常', '实际: 欺诈'],
    columns=['预测: 正常', '预测: 欺诈'])
ax = axes[1]
sns.heatmap(cm_norm, annot=cm_norm_display.values, fmt='', cmap='Blues', ax=ax,
            annot_kws={'fontsize': 14, 'fontweight': 'bold'},
            cbar_kws={'shrink': 0.8},
            xticklabels=['预测正常', '预测欺诈'],
            yticklabels=['实际正常', '实际欺诈'])
ax.set_title('混淆矩阵（行归一化）', fontsize=14)
ax.set_ylabel('实际类别', fontsize=13)
ax.set_xlabel('预测类别', fontsize=13)

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/10_confusion_matrix.png')
plt.close()

# Figure 11: 精确率 & 召回率 vs 阈值
print("  [11/13] 精确率-召回率 vs 阈值")
fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(pr_thresholds, precisions[:-1], linewidth=2, color='#4575b4', label='精确率 (Precision)')
ax.plot(pr_thresholds, recalls[:-1], linewidth=2, color='#d73027', label='召回率 (Recall)')
ax.axvline(x=BEST_THRESHOLD, color='black', linestyle='--', linewidth=1.5, alpha=0.6,
           label=f'最佳阈值 = {BEST_THRESHOLD:.4f}')
ax.set_xlabel('决策阈值', fontsize=14)
ax.set_ylabel('分数', fontsize=14)
ax.set_title('精确率 & 召回率 vs 决策阈值', fontsize=15)
ax.legend(fontsize=12, loc='center left')
ax.grid(alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.01])

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/11_precision_recall_vs_threshold.png')
plt.close()

# Figure 12: 交叉验证结果
print("  [12/13] 交叉验证结果")
cv_metrics = ['PRAUC', 'ROC-AUC', '召回率', 'F1', '准确率']
cv_means = [0.869980, 0.981212, 0.820106, 0.873404, 0.998140]
cv_stds  = [0.043975, 0.002628, 0.016308, 0.017683, 0.000282]
cv_folds = {
    'PRAUC':   [0.810635, 0.915757, 0.883548],
    'ROC-AUC': [0.9798, 0.9838, 0.9800],
    '召回率':  [0.817460, 0.841270, 0.801587],
    'F1':      [0.851240, 0.894515, 0.874459],
    '准确率':  [0.9980, 0.9983, 0.9981],
}

fig, ax = plt.subplots(figsize=(10, 7))
x = np.arange(len(cv_metrics))
width = 0.35

bars = ax.bar(x, cv_means, width, yerr=cv_stds, capsize=6,
              color=['#d73027', '#fc8d59', '#fee090', '#91bfdb', '#4575b4'],
              edgecolor='white', error_kw={'linewidth': 2})

for i, metric in enumerate(cv_metrics):
    fold_vals = cv_folds[metric]
    for j, fv in enumerate(fold_vals):
        ax.scatter(i - width/2 + (j+1)*width/(len(fold_vals)+1), fv,
                   color='black', s=25, zorder=5)

ax.set_xticks(x)
ax.set_xticklabels(cv_metrics, fontsize=13)
ax.set_ylabel('分数', fontsize=13)
ax.set_title('3 折交叉验证结果（含 SMOTE）', fontsize=15)
ax.set_ylim([0.75, 1.02])
ax.grid(alpha=0.3, axis='y')

for bar, val, std in zip(bars, cv_means, cv_stds):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.04,
            f'{val:.4f}\n±{std:.4f}', ha='center', fontsize=9, fontweight='bold',
            color='white')

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/12_cv_results.png')
plt.close()

# Figure 13: 最终指标仪表盘
print("  [13/13] 最终指标仪表盘")
metrics_names = ['精确率\nPrecision', '召回率\nRecall', 'F1 分数', 'PRAUC', 'ROC-AUC', '准确率\nAccuracy']
metrics_vals  = [_final_prec, _final_rec, _final_f1, PRAUC_VALUE, _final_roc_auc, _final_acc]
metrics_colors = ['#a6cee3', '#1f78b4', '#33a02c', '#d73027', '#fc8d59', '#b2df8a']

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(metrics_names, metrics_vals,
               color=metrics_colors, edgecolor='white', height=0.6)

bars[3].set_edgecolor('black')
bars[3].set_linewidth(2.5)

for bar, val in zip(bars, metrics_vals):
    ax.text(bar.get_width() + 0.008, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=13, fontweight='bold')

ax.set_xlim([0, 1.15])
ax.set_xlabel('分数', fontsize=14)
ax.set_title('最终模型性能指标\n（随机森林 + SMOTE，调优阈值）', fontsize=15)
ax.axvline(x=0.9, color='grey', linestyle=':', alpha=0.5)
ax.grid(alpha=0.3, axis='x')

plt.tight_layout()
fig.savefig(f'{OUT_DIR}/13_final_metrics.png')
plt.close()

print(f"\n全部 13 张中文图表已保存到 ./{OUT_DIR}/ 目录")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {f}")
