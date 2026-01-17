"""
Adaboost
集成学习中的 Boosting
串行训练弱学习器, 自行调整样本权重, 加权样本集成加强学习器
每一轮聚焦于上一轮的错误样本, 逐步提升模型性能

核心特征
串行训练: 弱学习器按顺序训练, 后一轮依赖前一轮的结果
样本加强: 每一轮调整样本权重, 错误预测的样本权重高, 让后续学习器重点学习
模型加权: 最终集成时, 性能好的弱学习器, 分配更高权重, 性能差的权重更低
弱学习器: 简单模型(决策树桩), 避免模型过拟合

核心思想
自适应调整样本权重: 每一轮根据上一轮弱学习器的预测结果, 提高错误率高/高误差的样本权重, 降低正确预测样本的权重
自适应分配弱学习器权重: 弱学习器的错误率/误差 越低, 权重越高, 最终集成时 话语权 更大
目标: 将多个 性能略优于随机猜测 的弱学习器, 集成为一个高精度的弱学习器
"""

"""
工作流程
训练集: D{(x1, y1), ... , (xi, yi)}
弱学习器: h_t(x) (第t轮弱学习器)
样本权重: D_t(i) (第t轮样本i的权重, 初始相等)
弱分类器权重: at  (第t轮弱分类器的集成权重)

1) 初始化样本权重: 第1轮所有样本权重相等 D1(i)= 1/N, i=1,2,..,N
2) 迭代训练弱分类器(共T轮)

a. 基于当前样本权重 Dt 训练弱分类器 h_t(x)

b. 计算 h_t(x) 的错误率 et (错分样本的权重和)
   et = Dt(i) * I (yi 不等于 ht(xi))
   I: 指示函数, 错分为1, 正确为0, Dt 已经归一化

c. 计算弱分类器的权重at (错误率越低, 权重越高)
   at = 1/2 ln( 1-et / et) 
   若et=0, at -> 正无穷, et>=0.5, at <=0, 放弃该弱分类器

d. 更新样本权重(错分样本权重升高, 正确分类降低)
   Dt+1 = Dt(i) * exp(-at * yi * ht(xi) ) / Zt
   Zt: 归一化因子, 保证 Dt+1 为合法概率分布

3) 集成强分类器: 所有T个弱分类器加权投票
"""

"""
优点
简单易实现, 无需复杂的特征工程
基于弱学习器集成, 泛化能力强, 不易过拟合(前提, 弱学习器简单)
对低维、中小规模数据集效果优异
可解释性强于复杂的集成模型(随机森林), 能查看各弱学习器的权重

缺点
对异常值/噪声值敏感 (异常值易被反复加权, 主导训练)
串行训练, 速度慢于Bagging模型(随机森林)
对高维稀疏数据(文本)效果不如梯度提升(XGBoost/LightGBM)
弱学习器数量过多时, 仍可能过拟合
"""

"""
适用场景
二分类/多分类任务, 中小规模数据集(样本数1万以内)
低维特征(特征数<100), 特征与目标非线性但关系不复杂
对模型训练速度要求不高, 追求简单性与泛化性

实际应用
金融风控: 信贷违约二分类(正常/违约), 欺诈交易识别
文本分类: 垃圾邮件识别, 情感分析(正面/负面)
医疗质检: 疾病二分类, 基于低维临床特征
工业质检: 产品缺陷分类
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = load_iris()
X = data.data
y = np.where(data.target == 0, 1, -1)
feature_names = data.feature_names

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)

# 初始化模型
ada_clf = AdaBoostClassifier(
    base_estimator=DecisionTreeClassifier(max_depth=1),  # 弱学习器, 决策树桩(深度1)
    n_estimators=100,                                    # 100个弱学习器
    learning_rate=0.1,                                   # 小学习率+多弱学习器, 降低过拟合
    algorithm='SAMME.R',                                 # 多分类用SAMME.R(精度更高)
    random_state=42                                      # 固定随机种子
)

# 模型拟合-训练集
ada_clf.fit(X_train, y_train)

# 模型预测-测试集
y_pred = ada_clf.predict(X_test)

# 模型评估
weights = ada_clf.estimator_weights_
errors = ada_clf.estimator_errors_
accuracy = accuracy_score(y_test, y_pred)
confusion_matrix = confusion_matrix(y_test, y_pred)
classification_report = classification_report(y_test, y_pred, target_names=['非Setosa', 'Setosa'])
print(f"前5个弱学习器的权重: {weights[:5]}")
print(f"前5个弱学习器的错误率: {errors[:5]}")
print(f"准确率: {accuracy:.2%}")
print(f"混淆矩阵:\n{confusion_matrix}")
print(f"分类报告:\n{classification_report}")




