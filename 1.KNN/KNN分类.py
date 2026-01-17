"""
KNN算法的核心思想
KNN(K近邻)是一种基于实例的 【惰性学习】 算法
通俗解释：物以类聚，人以群分
计算待输入样本与数据集中的所有样本的距离，找出距离最近的k个样本。
根据最近的k个样本多少类别（也称投票法）来预测新样本的类别。

当 k=1 时，称为 最近邻算法，直接将样本归为距离最近的样本所属类别
距离：欧式距离/曼哈顿距离，距离越小表示样本越相似
"""

"""
优点
简单直观：没有复杂的公式推导, 原理利于理解
惰性学习：无需训练过程(仅存储数据), 新数据可直接加入训练集
适应性强：可处理多分类问题
无需假设：适用各种数据分布，不需要假设数据线性可分

缺点
计算成本高：预测时，需要计算与所有训练样本距离，时间复杂度为O(n)
对不平衡数据敏感：若某类样本占比极高，近邻会被主导，导致预测偏差
不适合高维数据：高维数据中样本距离趋于相似，影响距离度量，存在维度灾难
依赖距离度量：不同的距离度量结果也会有差异（欧式距离对尺度敏感）
依赖k值选择：k值太小易过拟合（受噪声影响大），k值太大易欠拟合（边界模糊）
"""

"""
适用场景
小/中样本数据集：样本多会导致计算激增
低维数据：高维数据需降维(PCA), 否则距离度量失效
标签分布均衡的数据：避免某类样本占比过高，导致偏差
实时性要求不高的场景：预测耗时，不适合实时性高的场景
探索性分析：可以快速作为基准模型，评估其他算法改进空间
"""

"""
应用案例
推荐系统：用户A喜欢的商品，与A相似的用户B也可能喜欢（协调过滤思想）
手写数字识别：计算待识别数字与训练集样本的距离，匹配最相似的的已知数字
疾病诊断：根据患者症状特征，匹配历史相似病例的诊断结果
文本分类：垃圾邮件分类，文本特征（词频）与已知垃圾/正常邮件的距离判断
人脸识别： 待识别人脸特征与数据库中人脸距离，找出最相似的匹配项
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import datasets  # 加载数据集
from sklearn.model_selection import train_test_split  # 训练集与测试集划分
from sklearn.preprocessing import StandardScaler  # 数据标准化
from sklearn.neighbors import KNeighborsClassifier  # KNN分类器
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib as mpl
import warnings
mpl.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集(鸢尾花数据集)
iris = datasets.load_iris()
# 取数据集中的前3个特征作为自变量
X = iris.data[:, :3]
y = iris.target

# 先划分数据集再进行标准化，避免数据泄露。
# 即先用训练集进行标准化，测试集仅用训练集的统计量转换测试集，测试集标准化不涉及自身信息

# 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 数据预处理(对数据进行标准化)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 训练KNN模型(训练集)
k = 5  # 设置k值为5, 即选取最近的5个值
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_s, y_train)

# 预测与评估(测试集)
y_pred = knn.predict(X_test_s)

# 测试集的评估报告如下
print(f"准确率:\n{accuracy_score(y_test, y_pred):.2%}")
print("分类报告:\n", classification_report(y_test, y_pred))
print("混淆矩阵:\n", confusion_matrix(y_test, y_pred))

# 取距离最近的5个样本
x_new = X_test_s[0].reshape(1, -1)
x_new_pred = knn.predict(x_new)
dist, idx = knn.kneighbors(X=x_new, n_neighbors=5, return_distance=True)
print(f"{x_new}的预测值:\t{x_new_pred[0]}")
print(f"距离{x_new}最近5个训练样本索引:\t{idx[0]}")
print(f"距离{x_new}最近5个训练样本对应的距离:\t{dist[0]}")
print(f"5个训练样本对应的目标值:\t{pd.DataFrame(y_train).iloc[idx[0]].values}")



