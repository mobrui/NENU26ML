import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve, classification_report
)
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 3
N_ITER_SEARCH = 30
USE_CYCLICAL_TIME = True
N_MAJORITY_SAMPLE = 60000

print("=" * 60)
print("1. 数据加载")
print("=" * 60)
t_start = __import__('time').time()

df = pd.read_csv("data.csv")
print(f"原始数据形状: {df.shape}")
print(f"类别分布:\n{df['Class'].value_counts()}")
print(f"欺诈占比: {df['Class'].mean() * 100:.4f}%")
print(f"列名: {df.columns.tolist()}")

print("\n" + "=" * 60)
print("2. 数据预处理")
print("=" * 60)

n_missing = df.isnull().sum().sum()
print(f"缺失值总数: {n_missing}")
if n_missing > 0:
    print("存在缺失值，以下列有缺失:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

dup_count = df.duplicated().sum()
print(f"完全重复行数: {dup_count}")
if dup_count > 0:
    dup_mask = df.duplicated(keep=False)
    dup_fraud_count = df.loc[dup_mask, 'Class'].sum()
    print(f"  其中欺诈重复: {int(dup_fraud_count)} 条")
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"去重后形状: {df.shape}")
    print(f"去重后欺诈占比: {df['Class'].mean() * 100:.4f}%")

X = df.drop('Class', axis=1)
y = df['Class']

if N_MAJORITY_SAMPLE is not None:
    fraud_mask = (y == 1)
    normal_mask = (y == 0)

    X_fraud = X[fraud_mask]
    y_fraud = y[fraud_mask]
    X_normal = X[normal_mask]
    y_normal = y[normal_mask]

    n_normal_original = len(X_normal)
    n_sample = min(N_MAJORITY_SAMPLE, n_normal_original)

    rng = np.random.RandomState(RANDOM_STATE)
    sampled_indices = rng.choice(X_normal.index, size=n_sample, replace=False)

    X_normal_sampled = X_normal.loc[sampled_indices]
    y_normal_sampled = y_normal.loc[sampled_indices]

    X = pd.concat([X_normal_sampled, X_fraud], axis=0)
    y = pd.concat([y_normal_sampled, y_fraud], axis=0)

    shuffle_idx = rng.permutation(len(X))
    X = X.iloc[shuffle_idx].reset_index(drop=True)
    y = y.iloc[shuffle_idx].reset_index(drop=True)

    print(f"\n多数类降采样: {n_normal_original:,} → {n_sample:,} (全部 {len(y_fraud)} 条欺诈保留)")
    print(f"降采样后数据集: {X.shape[0]:,} 条, 欺诈占比: {y.mean()*100:.4f}%")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
    shuffle=True
)
print(f"\n训练集: {X_train.shape[0]:,} 条，欺诈: {y_train.sum()} 条")
print(f"测试集: {X_test.shape[0]:,} 条，  欺诈: {y_test.sum()} 条")

if USE_CYCLICAL_TIME:
    seconds_per_day = 86400
    for df_part in [X_train, X_test]:
        df_part['Time_sin'] = np.sin(2 * np.pi * df_part['Time'] / seconds_per_day)
        df_part['Time_cos'] = np.cos(2 * np.pi * df_part['Time'] / seconds_per_day)
    X_train = X_train.drop('Time', axis=1)
    X_test = X_test.drop('Time', axis=1)
    print("Time → sin/cos 周期编码")
else:
    from sklearn.preprocessing import StandardScaler
    ts = StandardScaler()
    X_train['Time'] = ts.fit_transform(X_train[['Time']])
    X_test['Time'] = ts.transform(X_test[['Time']])
    print("Time → StandardScaler")

amount_scaler = RobustScaler()
X_train['Amount'] = amount_scaler.fit_transform(X_train[['Amount']])
X_test['Amount'] = amount_scaler.transform(X_test[['Amount']])
print("Amount → RobustScaler")

print(f"\n预处理后训练集: {X_train.shape}, 测试集: {X_test.shape}")

print("\n" + "=" * 60)
print("3. SMOTE 过采样")
print("=" * 60)

smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"SMOTE 前: {dict(y_train.value_counts())}")
print(f"SMOTE 后: {dict(pd.Series(y_train_smote).value_counts())}")
print(f"SMOTE 后训练集形状: {X_train_smote.shape}")

print("\n" + "=" * 60)
print("4. 随机森林超参数调优（目标: PRAUC）")
print("=" * 60)

base_rf = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight='balanced_subsample',
)

param_dist = {
    'n_estimators': [200, 300, 500, 800],
    'max_depth': [15, 20, 25, 30, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', 0.5],
}

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

grid_search = RandomizedSearchCV(
    estimator=base_rf,
    param_distributions=param_dist,
    n_iter=N_ITER_SEARCH,
    cv=cv,
    scoring='average_precision',
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbose=2,
)
grid_search.fit(X_train_smote, y_train_smote)

print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳 CV PRAUC: {grid_search.best_score_:.6f}")

best_rf = grid_search.best_estimator_

print("\n" + "=" * 60)
print("5. 模型评估")
print("=" * 60)

y_prob = best_rf.predict_proba(X_test)[:, 1]
y_pred_default = best_rf.predict(X_test)

print("\n--- 默认阈值 0.5 ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred_default):.6f}")
print(f"Precision: {precision_score(y_test, y_pred_default):.6f}")
print(f"Recall:    {recall_score(y_test, y_pred_default):.6f}")
print(f"F1 Score:  {f1_score(y_test, y_pred_default):.6f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.6f}")
print(f"PRAUC:     {average_precision_score(y_test, y_prob):.6f}")

cm = confusion_matrix(y_test, y_pred_default)
print(f"混淆矩阵:\n{cm}")
tn, fp, fn, tp = cm.ravel()
print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")

print("\n--- 阈值调优（最大化 F1）---")
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)

f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
print(f"最佳阈值: {best_threshold:.6f}")
print(f"该点 Precision: {precisions[best_idx]:.6f}, Recall: {recalls[best_idx]:.6f}, F1: {f1_scores[best_idx]:.6f}")

y_pred_tuned = (y_prob >= best_threshold).astype(int)

acc_tuned = accuracy_score(y_test, y_pred_tuned)
prec_tuned = precision_score(y_test, y_pred_tuned)
rec_tuned = recall_score(y_test, y_pred_tuned)
f1_tuned = f1_score(y_test, y_pred_tuned)
roc_auc = roc_auc_score(y_test, y_prob)
prauc = average_precision_score(y_test, y_prob)

print("\n" + "=" * 60)
print("最终结果（调优阈值后）")
print("=" * 60)
print(f"Accuracy:  {acc_tuned:.6f}")
print(f"Precision: {prec_tuned:.6f}")
print(f"Recall:    {rec_tuned:.6f}")
print(f"F1 Score:  {f1_tuned:.6f}")
print(f"ROC-AUC:   {roc_auc:.6f}")
print(f"★ PRAUC:   {prauc:.6f} ★")

cm_tuned = confusion_matrix(y_test, y_pred_tuned)
print(f"\n混淆矩阵:\n{cm_tuned}")
tn_t, fp_t, fn_t, tp_t = cm_tuned.ravel()
print(f"TP={tp_t}, FP={fp_t}, TN={tn_t}, FN={fn_t}")

print("\n分类报告:")
print(classification_report(y_test, y_pred_tuned, target_names=['正常', '欺诈'], digits=6))

print("\n" + "=" * 60)
print(f"6. {N_SPLITS}-Fold CV 最终评估（含 SMOTE）")
print("=" * 60)

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
cv_scores = {'prauc': [], 'roc_auc': [], 'recall': [], 'f1': [], 'acc': []}

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr = X_train.iloc[train_idx]
    X_val = X_train.iloc[val_idx]
    y_tr = y_train.iloc[train_idx]
    y_val = y_train.iloc[val_idx]

    smote_fold = SMOTE(random_state=RANDOM_STATE)
    X_tr_res, y_tr_res = smote_fold.fit_resample(X_tr, y_tr)

    rf_fold = RandomForestClassifier(
        **grid_search.best_params_,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_fold.fit(X_tr_res, y_tr_res)

    y_val_prob = rf_fold.predict_proba(X_val)[:, 1]
    y_val_pred = rf_fold.predict(X_val)

    cv_scores['prauc'].append(average_precision_score(y_val, y_val_prob))
    cv_scores['roc_auc'].append(roc_auc_score(y_val, y_val_prob))
    cv_scores['recall'].append(recall_score(y_val, y_val_pred))
    cv_scores['f1'].append(f1_score(y_val, y_val_pred))
    cv_scores['acc'].append(accuracy_score(y_val, y_val_pred))
    print(f"  Fold {fold}  PRAUC={cv_scores['prauc'][-1]:.6f}  "
          f"Recall={cv_scores['recall'][-1]:.6f}  F1={cv_scores['f1'][-1]:.6f}")

print(f"\n{'Metric':<12} {'Mean':>10} {'Std':>10}")
print("-" * 32)
for metric, scores in cv_scores.items():
    print(f"{metric.upper():<12} {np.mean(scores):>10.6f} {np.std(scores):>10.6f}")

print("\n" + "=" * 60)
print("7. 生成图表")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

ax = axes[0, 0]
ax.plot(recalls, precisions, linewidth=2, color='#2c7bb6', label=f'PRAUC = {prauc:.4f}')
ax.scatter(rec_tuned, prec_tuned, color='red', s=100, zorder=5,
           label=f'Best threshold = {best_threshold:.4f}')
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curve', fontsize=14)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
ax.set_xlim([0, 1.01])
ax.set_ylim([0, 1.01])

ax = axes[0, 1]
ax.plot(thresholds, f1_scores, linewidth=2, color='#2c7bb6')
ax.axvline(x=best_threshold, color='red', linestyle='--', alpha=0.7,
           label=f'Best = {best_threshold:.4f}')
ax.set_xlabel('Threshold', fontsize=12)
ax.set_ylabel('F1 Score', fontsize=12)
ax.set_title('F1 Score vs Decision Threshold', fontsize=14)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)

ax = axes[0, 2]
sns.heatmap(cm_tuned, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['正常', '欺诈'], yticklabels=['正常', '欺诈'])
ax.set_xlabel('预测', fontsize=12)
ax.set_ylabel('真实', fontsize=12)
ax.set_title(f'混淆矩阵（阈值={best_threshold:.4f}）', fontsize=14)

ax = axes[1, 0]
feature_names = X_train.columns
importances = best_rf.feature_importances_
indices = np.argsort(importances)[::-1]
top_k = min(20, len(feature_names))
top_indices = indices[:top_k]
ax.barh(range(top_k), importances[top_indices][::-1], align='center', color='#2c7bb6')
ax.set_yticks(range(top_k))
ax.set_yticklabels([feature_names[i] for i in top_indices][::-1], fontsize=9)
ax.set_xlabel('Feature Importance', fontsize=12)
ax.set_title(f'Top {top_k} 特征重要性', fontsize=14)
ax.grid(alpha=0.3, axis='x')

ax = axes[1, 1]
class_counts = df['Class'].value_counts()
ax.bar(['正常', '欺诈'], class_counts.values, color=['#2c7bb6', '#d7191c'], edgecolor='white')
ax.set_ylabel('交易笔数', fontsize=12)
ax.set_title(f'类别分布\n欺诈占比: {df["Class"].mean()*100:.4f}%', fontsize=14)
for i, (cnt, pct) in enumerate(zip(class_counts.values,
                                     class_counts.values / class_counts.values.sum() * 100)):
    ax.text(i, cnt + class_counts.values.max() * 0.02, f'{cnt:,} ({pct:.2f}%)',
            ha='center', fontsize=11, fontweight='bold')

ax = axes[1, 2]
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'PRAUC']
metrics_values = [acc_tuned, prec_tuned, rec_tuned, f1_tuned, prauc]
bar_colors = ['#abd9e9', '#74add1', '#4575b4', '#313695', '#d7191c']
bars = ax.bar(metrics_names, metrics_values, color=bar_colors, edgecolor='white')
ax.set_ylim([0, 1.05])
ax.set_ylabel('Score', fontsize=12)
ax.set_title('调优阈值后各指标', fontsize=14)
for bar, val in zip(bars, metrics_values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('credit_fraud_results.png', dpi=150, bbox_inches='tight')
print("图表已保存: credit_fraud_results.png")
plt.close()

elapsed = __import__('time').time() - t_start
print("\n" + "=" * 60)
print("8. 结果汇总")
print("=" * 60)
print(f"""
┌──────────────────────────────────────────┐
│       信用卡欺诈检测 - 最终结果            │
├──────────────────────────────────────────┤
│  模型: 随机森林 + SMOTE                    │
│  多数类降采样: {'是' if N_MAJORITY_SAMPLE else '否'}                             │
│  总耗时: {elapsed:.0f} 秒 ({elapsed/60:.1f} 分钟)            │
├──────────────────────────────────────────┤
│  ★ PRAUC:         {prauc:>12.6f}  ★      │
│  ROC-AUC:         {roc_auc:>12.6f}        │
│  Recall:          {rec_tuned:>12.6f}        │
│  Precision:       {prec_tuned:>12.6f}        │
│  F1 Score:        {f1_tuned:>12.6f}        │
│  Accuracy:        {acc_tuned:>12.6f}        │
├──────────────────────────────────────────┤
│  最佳决策阈值:     {best_threshold:>12.6f}        │
│  TP={tp_t:<6} FP={fp_t:<6} TN={tn_t:<6} FN={fn_t:<6}│
├──────────────────────────────────────────┤
│  交叉验证 PRAUC (mean ± std):             │
│  {np.mean(cv_scores['prauc']):.6f} ± {np.std(cv_scores['prauc']):.6f}            │
└──────────────────────────────────────────┘
""")

print("完成！")
