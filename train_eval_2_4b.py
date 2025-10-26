# -*- coding: utf-8 -*-
"""
任务2.4(b) 建模 + 评估
三模型：SVM / RandomForest / XGBoost
输入：X_train_feat.npy  ...
输出：模型文件 + 指标 JSON + 混淆矩阵图
"""
import json
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Microsoft YaHei"  # 黑体或雅黑
plt.rcParams["axes.unicode_minus"] = False
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import joblib
import seaborn as sns

# ---------- 1. 加载特征 ----------
print(">>> 加载特征 ...")
X_train = np.load("data/feature_dataset/X_train_feat.npy")
X_val   = np.load("data/feature_dataset/X_val_feat.npy")
X_test  = np.load("data/feature_dataset/X_test_feat.npy")
y_train = np.load("data/raw_dataset/y_train.npy")
y_val   = np.load("data/raw_dataset/y_val.npy")
y_test  = np.load("data/raw_dataset/y_test.npy")

# 合并训练 + 验证用于最终拟合（GridSearch 已做 CV）
X_fit = np.vstack([X_train, X_val])
y_fit = np.hstack([y_train, y_val])

# ---------- 2. 模型定义 ----------
models = {
    "SVM": GridSearchCV(
        SVC(),
        param_grid={"C": [1, 10], "kernel": ["rbf"], "gamma": ["scale"]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1_macro", n_jobs=-1),
    "RandomForest": GridSearchCV(
        RandomForestClassifier(),
        param_grid={"n_estimators": [200, 300], "max_depth": [None, 10]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1_macro", n_jobs=-1),
    "XGBoost": GridSearchCV(
        XGBClassifier(eval_metric="logloss", use_label_encoder=False),
        param_grid={"n_estimators": [300], "max_depth": [5], "learning_rate": [0.05]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1_macro", n_jobs=-1)
}

# ---------- 3. 训练 & 评估 ----------
results = {}
plt.figure(figsize=(15, 4))
for idx, (name, gs) in enumerate(models.items(), 1):
    print(f"\n>>> 训练 {name} ...")
    gs.fit(X_fit, y_fit)
    best_model = gs.best_estimator_
    joblib.dump(best_model, f"models/{name}.pkl")
    print(f"{name} 最佳参数：{gs.best_params_}")

    # 测试集预测
    y_pred = best_model.predict(X_test)

    # 指标
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec  = recall_score(y_test, y_pred, average="macro")
    f1   = f1_score(y_test, y_pred, average="macro")
    results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    print(f"{name} 测试集指标：Acc={acc:.3f}  F1={f1:.3f}")

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    plt.subplot(1, 3, idx)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["N", "OR", "IR", "B"],
                yticklabels=["N", "OR", "IR", "B"])
    plt.title(f"{name}\nAcc={acc:.3f}  F1={f1:.3f}")
    plt.ylabel("True"), plt.xlabel("Pred")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

# ---------- 4. 保存指标 ----------
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\n>>> 已保存 models/*.pkl + results.json + confusion_matrix.png")