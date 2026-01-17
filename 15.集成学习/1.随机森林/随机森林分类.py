"""
随机森林是 集成学习 Bagging 方法
核心思想
1) 森林: 构建多个决策树
2) 随机: 构建每棵树的过程中引入随机性, 保证森林中每棵树的多样性、独立性

{ 其中随机包含以下两个随机方面
样本随机: 自助采样法, 原始训练集中有放回抽取一部分样本, 训练每一颗决策树
即 每棵树看到的训练数据都是原始数据集的一个随机子集

特征随机: 在决策树的每个节点分裂时, 不考虑所有的特征, 而是从所有特征中
随机选择一个子集, 然后 在这个子集中选择最优的特征进行分裂 }

3) 集成预测:
分类问题: 多数投票法, 每个决策树都对测试样本进行预测, 最终结果是得票最多的类别
回归问题: 简单平均法, 每个决策树都对测试样本进行预测, 最终结果是所有预测值的平均值

综合多棵决策树的结果, 降低单个决策树的方差, 提高模型整体预测准确性和稳定性
"""

"""
工作流程
1) 数据准备: 获取预处理之后的训练数据(缺失值处理, 编码特征)
2) 构建森林
创建 n 棵决策树
自助采样: 原始数据集有放回抽取训练集, 未被抽取到的样本组成 袋外样本(OOB)
随机特征选择: 构建决策树节点, 所有个特征随机选择部分特征 
构建决策树: 使用随机抽取的训练集、随机选择的特征构建决策树[不会对这棵树剪枝, 保留多样性]
3) 预测
新样本x -> 输入 -> 模型[n 棵决策树] -> [n 个类别/目标值] -> [最多的类别 / 均值]
"""

"""
核心公式
自助采样: 
大小为 N 数据集中有放回抽取训练集, 抽取N次
一个样本不被抽取到的概率为 (1-1/N)^N
N无穷大时, 一个样本不被抽取的概率为 1/e = 36.8%
平均看, 一个树中大概有63.3%的原始样本被使用, 剩余36.8% 为袋外样本

袋外样本OOB: 未被抽取到建立单个决策树模型的样本
单个模型袋外误差:  未被抽取到建立单个决策树模型的样本在该单个模型的误差(均方误差/错误率)
袋外错误率: 所有单个模型袋外误差的平均值

特征重要性: 该特征在森林中所有决策树的所有分裂节点, 不纯度减少值的均值
不纯度减少值(计算)
分类树: 基尼系数 或 信息增益
回归树: 方差减少
"""

"""
优点
高准确率
抗过拟合, 多棵决策树引入随机性, 降低模型方差
处理高维数据, 无需进行特征选择, 内部已经进行了特征选择
对异常值不敏感, 投票机制, 自助采样, 异常值影响削弱
评估特征重要性, 有助于理解数据和模型
训练可并行, 缩短训练时间

缺点
计算成本高, 数据量巨大时, 训练大量的决策树需要较多的计算资源和时间
模型解释性差: 可以知道哪个特征重要, 但是没有具体的路径和原因, 黑箱模型
某些数据集欠拟合, 简单数据集, 模型复杂 不如 单一模型效果好
不适合小样本数据集
"""

"""
适用场景
分类任务: 客户流失预测, 垃圾邮件识别, 疾病诊断, 图像分类
回归任务: 房价预测, 股价预测, 销售额预测
特征重要性分析: 理解哪些因素对结果影响最大的场景 
处理高维数据: 特征数量远大于样本数据
处理非平衡数据: 可调整类别权重参数, 处理类别不平衡问题

金融风控: 预测信贷申请的风险等级、识别信用卡欺诈交易。模型可以分析申请人的收入、负债、信用历史等多个特征
医疗健康: 根据患者的症状、基因数据、生活习惯等预测疾病的发生风险或诊断疾病类型
市场营销: 预测客户对营销活动的响应率、客户流失的可能性, 帮助企业制定更精准的营销策略
推荐系统: 分析用户的历史行为数据（如浏览、点击、购买）, 为用户推荐个性化的商品或内容
自然语言处理 (NLP): 用于文本分类（如新闻分类、情感分析）、垃圾邮件过滤等
图像处理: 用于图像识别和分类, 例如识别图片中的物体
工业质检: 分析生产过程中的传感器数据, 自动检测产品是否存在缺陷
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集
data = load_iris()
X = data.data
y = data.target
feature_names = data.feature_names
target_names = data.target_names

df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
print(f"数据集形状:{df.shape}")
print(f"数据集预览:\n{df.head()}")

# 划分数据集-训练集/测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)
print(f"训练集形状: {X_train.shape}\n测试集形状: {X_test.shape}")

# 初始化随机森林模型-模型参数
rf = RandomForestClassifier(
    n_estimators=100,         # 创建100棵决策树
    max_features='sqrt',      # 每个节点分裂时考虑sqrt(4) = 2个随机特征, 4代表特征总数
    oob_score=True,           # 计算袋外分数
    n_jobs=-1,                # 适用所有的CPU核心进行训练
    class_weight='balanced',  # 对于非平衡数据适用
    random_state=42
)

# 模型训练-训练集
rf.fit(X_train, y_train)


# 模型评估
oob_score = rf.oob_score_
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
confusion_matrix = confusion_matrix(y_test, y_pred)
classification_report = classification_report(y_test, y_pred,target_names=target_names)
print(f"袋外分数: {oob_score:.4f}")
print(f"准确率: {accuracy:.2%}")
print(f"混淆矩阵:\n {confusion_matrix}")
print(f"分类报告:\n {classification_report}")

# 特征重要性分析--------------------------------------
importance = rf.feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)
print(feature_importance_df)

# 对上述的特征重要性进行可视化
plt.figure(figsize=(10, 8))
plt.barh(feature_importance_df['feature'], feature_importance_df['importance'], color='skyblue')
plt.xlabel('importance')
plt.title('随机森林的特征重要性')
plt.show()

# 模型调优---------------------------------------------

# 随机森林模型参数范围
param_grid = {
    'n_estimators': [50, 100, 200],  # n_estimators: 决策树的数量
    'max_depth': [None, 10, 20],     # max_depth: 每棵决策树的最大深度
    'min_samples_split': [2, 5, 10]  # min_samples_split: 分裂一个内部节点所需的最小样本数
}

# 初始化GridSearchCV
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),  # 待调优的基础模型（这里是随机森林分类器）
    param_grid=param_grid,  # 待遍历的超参数网格
    cv=5,                   # 5折交叉验证
    scoring='accuracy',     # 模型评估指标
    n_jobs=-1               # 并行运行的 CPU 核心数
)


# 在训练集上进行网格搜索
grid_search.fit(X_train, y_train)

# 输出最佳参数和最佳分数
best_params = grid_search.best_params_
best_score = grid_search.best_score_
print(f"最佳参数: {best_params}")
print(f"最佳交叉验证分数: {best_score:.4f}")

# 使用最佳模型进行预测
best_rf_model = grid_search.best_estimator_
y_best_pred = best_rf_model.predict(X_test)
best_accuracy = accuracy_score(y_test, y_best_pred)
print(f"最佳模型在测试集上的准确率: {best_accuracy:.4f}")