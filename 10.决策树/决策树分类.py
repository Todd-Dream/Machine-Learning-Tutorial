"""
决策树分类-核心思想
递归分割特征空间, 将数据集划分为子节点,
使每个子节点的样本尽可能属于同一类别（纯度最高）最终形成树结构,
叶节点对应类别, 预测时通过特征值从根节点遍历到叶节点, 输出叶节点类别

工作流程:
1. 初始化: 所有样本视为根节点, 计算当前节点的不纯度(基尼系数、熵)
2. 特征选择: 对各每个特征, 尝试所有可能的分割方式(离散特征-类别, 连续特征-阈值)
计算分割后子节点的不纯度, 选择不不纯度下降最大的特征和分割点
3. 递归分割: 按最优分割方式将当前节点拆分为子节点,
对每个节点进行特征选择-重复(步骤2), 直到满足停止条件(节点纯度为1, 样本数过少, 树深度达到上限)
4. 剪枝: 通过预剪枝 或 后剪枝 减少过拟合, 提高泛化能力
"""

"""
不同特征类型处理方式
纯离散特征: 特征类别直接分割, 计算每个类别子集的不纯度, 选择最优划分
纯连续特征: 对特征值排序, 遍历所有可能阈值, 计算 <= 阈值 & > 阈值两个子集的不纯度, 选择最优阈值
含混合特征: 离散特征按类别、 连续特征按照阈值分割, 递归交替处理, 每次选择当前最优特征
"""

"""
核心参数
基尼系数-Gini: 衡量样本被错分的概率, 0代表纯节点
G = 1 - SUM(pi^2), pi为节点第i类样本占比

信息熵-Entropy: 衡量类别混乱程度, 0代表纯节点
H = - SUM[pi * log(pi)]

信息增益-ID3/C4.5: 父节点不纯度与子节点加权不纯度的差值
IG = H_parent - SUM [ (nj / n) * Hj ], nj为第j个子节点样本数, n为父节点总样本数
信息增益越大, 分割效果越好. 

信息增益率-C4.5: 信息增益 / 分裂信息   -> 解决偏好多类别特征的问题
IGR =  IG / -SUM[ (nj / n) * log2(nj / n) ]

预剪枝:
定义, 在树生成的过程中限制分裂, 提前停止, 方法如下
1. 限制树的最大深度
2. 限制节点最小样本数
3. 限制叶节点最小样本数

后剪枝:
定义, 生成完整树后, 删除对泛化性能无增益的分支
代价复杂度剪枝-CCP: 计算每个分支的复杂度代价, 删除代价超过阈值的分支
"""

"""
经典算法
ID3:(信息增益最大划分)
信息增益选择特征, 仅支持离散特征, 易过拟合
适用场景: 简单离散特征分类任务

C4.5:(信息增益率最大划分)
信息增益率选择特征, 支持连续特征/自动离散化, 可剪枝, 泛化能力优于ID3
适用场景: 混合特征分类任务
连续特征找出所有的阈值, 选择最大的信息增益率划分, 此时的阈值相当于类别, > 阈值, <=阈值

CART:(加权基尼系数最小划分)
基尼系数选择特征, 支持离散/连续特征, 生成二叉树(每个节点分为2个子节点), 用于分类与回归
适用场景: 平衡效率与精度
连续特征找出所有的阈值, 根据最小基尼系数的阈值划分, 此时的阈值相当于类别 > 阈值, <=阈值
"""

"""
优点
可解释性强, 树结构直观
无需特征标准化, 对尺度不敏感
能自然处理混合特征(离散+连续)
训练速度快, 贪心分割, 无迭代

缺点
易过拟合, 深层树会死记训练数据的噪声数据
不稳定, 训练数据微小变化可能会导致树结构巨变
倾向于优先分割多类别离散特征, 可能会引入偏差
对不平衡数据敏感, 多数类可能主导分割
"""

"""
适用场景
模型透明化任务: 金融风控, 医疗诊断 解释决策依据
特征与类别非线性但可解释的场景: 用户属性->购买意愿
快速构建baseline模型(作为复杂模型对比)

实际应用
信用评分: 收入、负债、征信 -> 用户信用等级
客户流失预测: 消费频率、投诉记录 -> 是否流失
疾病风险分类: 年龄、病史、体检指标 -> 判断患病风险
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集
data = load_iris()
X = data.data
y = data.target
feature_names = data.feature_names

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)

# 设置决策树模型参数
clf = DecisionTreeClassifier(
    criterion='gini',      # 不纯度指标, 基尼系数
    max_depth=4,           # 预剪枝, 最大深度4(限制过拟合)
    min_samples_split=10,  # 预剪枝, 节点分裂至少10个样本
    min_samples_leaf=5,    # 预剪枝, 叶节点至少保留5个样本
    ccp_alpha=0.01,        # 后剪枝, 复杂度参数(值越大, 剪枝越狠)
    random_state=42
)

# 模型拟合-训练集
clf.fit(X_train, y_train)

# 模型评估预测-测试集
y_pred = clf.predict(X_test)
accuracy_score = accuracy_score(y_test, y_pred)
classification_report = classification_report(y_test, y_pred, target_names=data.target_names)

print(f"准确率:{accuracy_score:.2%}")
print(f"分类报告:\n{classification_report}")


# 可视化决策树与规则
# 绘制树结构（前3层）
plt.figure(figsize=(15, 8))
plot_tree(
    clf,
    feature_names=feature_names,
    class_names=data.target_names,
    filled=True,
    max_depth=3,
    fontsize=10
)
plt.title('决策树分类器结构（含剪枝）')
plt.show()

# 输出决策规则（文本形式）
print("\n决策规则：")
print(export_text(clf, feature_names=feature_names))


















