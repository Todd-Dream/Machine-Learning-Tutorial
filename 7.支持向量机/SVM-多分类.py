"""
SVM-多分类
原生SVM仅支持二分类, 多分类通过间接策略实现
一对一 （OVO） 每个类别训练一个二分类svm, 投票 -> 票数最多的类别
一对多 （OVR） 每个类别训练一个 该类 vs 其他类, 取概率/置信度最高的类别
具体示例，详见逻辑回归-多分类.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 加载数据集
data = load_iris()
X = data.data
y = data.target

# 数据集划分8：2
# 分层抽样开关 stratify=y, 仅适用于分类问题
# 保证训练集和测试集的 类别比例 与 原始数据 一致
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# SVM模型参数定义
svm = SVC(
    kernel='linear',  # 线性核（鸢尾花数据近似线性可分）
    C=1.0,
    decision_function_shape='ovr',  # 显示指定ovr多分类
    random_state=42
)
# 模型拟合-训练集
svm.fit(X_train_s, y_train)

# 模型评估预测-测试集
y_pred = svm.predict(X_test_s)

accuracy_score = accuracy_score(y_test, y_pred)
classification_report = classification_report(y_test, y_pred,target_names=data.target_names)

print(f"accuracy_score:{accuracy_score:.2%}")
print(f"classification_report:\n{classification_report}")
