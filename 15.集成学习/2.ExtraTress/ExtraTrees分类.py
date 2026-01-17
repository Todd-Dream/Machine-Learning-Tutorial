"""
ExtraTees(极端随机树)
集成学习中 Bagging方法
核心: 在随机森林的基础上引入极端随机性, 提升模型多样性, 兼顾训练效率和泛化能力

与随机森林区别(随机性更强)：
相同点: 均利用 Bootstrap 采样生成多个训练子集, 并行训练多棵决策树, 集成(投票/均值)预测
不同点: 随机森林在特征子集内寻找最优分裂点, ExtraTrees之间在特征子集内随机选分裂点, 无需计算最优值, 训练速度快, 随机性高

核心思想
样本随机: 通过 Bootstrap采样从原始数据中有放回抽取子集, 训练每棵树
特征随机: 每棵树的每个节点分裂时, 随机选择特征集(非全部特征)作为候选
分裂点随机: 对于候选特征, 不计算最优分裂点(基尼系数最小, MSE最小), 在该特征内的取值范围内随机选择一个值作为分裂点
"""

"""
工作流程
数据准备: 预处理训练数据(缺失值, 编码等)
构建森林:
  1) 样本随机, Bootstrap采样生成训练子集
  2) 特征随机, 节点分裂时随机选择n各特征候选
  3) 分裂点随机, 每个候选特征随机选择分裂点
  4) 生成完整树, 不剪枝, 让树自然生长至节点
集成预测: 新样本输入所有树, 投票(多数投票/概率加权) 确定类别
"""

"""
核心公式
分裂准则: 基尼系数/信息熵
ExtraTrees 不通过准则找最优分裂点, 仅有准则评估节点纯度(用于特征重要性)
预测规则: 投票法(硬投票/软投票)
所有决策树中的多数类别
"""

"""
优点
训练速度远快于随机森林(无最优分裂点)
随机性强, 方差更低, 抗过拟合能力优于随机森林
对高维数据, 噪声数据适应性好
可输出特征重要性, 辅助特征选择

缺点
随机性过高, 可能引入轻微偏差, 训练集拟合度略低于随机森林
对异常值敏感, 分裂点随机会放大异常值的影响
黑箱模型, 解释性差
"""

"""
场景应用

适用场景
高维分类任务
对训练速度要求高的场景
随机森林过拟合场景
类别平衡/不平衡的分类任务

实际应用
风控领域: 欺诈交易识别, 信贷违约预测
图像分类: 低维特征的图像类别识别
文本分类: 垃圾邮件识别, 新闻主题分类
工业质检: 产品缺陷类型分类
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = load_iris()
X = data.data
y = data.target
feature_names = data.feature_names
target_names = data.target_names

# 数据集划分
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)

# 初始化模型
extra_clf = ExtraTreesClassifier(
    n_estimators=100,        # 构建100棵决策树
    criterion='gini',        # 基尼系数评估节点纯度
    max_depth=None,          # 树深度无限制
    min_samples_split=2,     # 节点分裂最小样本数2
    min_samples_leaf=1,      # 叶节点最小样本数1
    max_features='sqrt',     # 节点分裂随机选择sqrt(特征数) = sqrt(4) = 2 个特征
    bootstrap=True,          # 开启Bootstrap样本随机
    oob_score=True,          # 计算袋外分数
    n_jobs=-1,               # 用所有CPU核心并行训练
    random_state=42,         # 固定随机种子
    class_weight='balanced'  # 类别平衡
)

# 模型拟合-训练集
extra_clf.fit(X_train, y_train)

# 模型预测评估-测试集
oob_score = extra_clf.oob_score_
y_pred = extra_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
confusion_matrix = confusion_matrix(y_test, y_pred)
classification_report = classification_report(y_test, y_pred, target_names=target_names)
print(f"袋外准确率:{oob_score:.2%}")
print(f"准确率:{accuracy:.4f}")
print(f"混淆矩阵:\n{confusion_matrix}")
print(f"分类报告:\n{classification_report}")

# 特征重要性分析
importance = extra_clf.feature_importances_
importance_df = pd.DataFrame({
    'feature_names': feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)
print("特征重要性:")
print(importance_df)

# 特征重要性可视化
plt.figure(figsize=(10,8))
plt.barh(importance_df['feature_names'], importance_df['importance'], color='skyblue')
plt.xlabel('importance')
plt.title('ExtraTrees分类 特征重要性')
plt.gca().invert_yaxis()  # 降序排列
plt.show()