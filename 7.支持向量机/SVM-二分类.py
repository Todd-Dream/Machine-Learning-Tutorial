"""
svm-监督学习算法
核心思想
在特征空间中找到一个最优超平面，
使两类样本间的间隔最大化，尽可能正确分类样本

二分类svm:
线性可分场景：直接寻找最大间隔超平面，
[该超平面到两类样本中最近点的距离最大-间隔最大, 样本都在超平面的正确一侧]

线性不可分场景：通过 [核函数] 将样本映射—>高维空间,
引入 [松弛变量] 允许少量样本误分类, 通过正则化参数控制容错程度
"""

"""
核心公式如下
1. 超平面方程
超平面方程：f(x) = w^T * x + b = 0 (w为权重向量, b为偏置)
分类条件：对样本(xi, yi). 其中, yi 属于 [+1, -1]
如果 w^T * x + b >= 1, 预测为+1,
如果 w^T * x + b <=-1, 预测为-1

2.间隔
间隔：超平面到两类最近样本的距离之和 2/||w||
最大间隔 等价于 最小化||w||^2 / 2

3.目标函数
目标函数：（线性不可分场景，包含松弛变量$）
min(w, b, $) ||w||^2 / 2 + C * sum($i)
约束条件：yi ( w^T * xi + b ) >= 1 - $i 
其中, $i >= 0 为松弛变量, 允许样本误分类
C表示正则化参数, C越大, 对误分类的惩罚越重, 易过拟合, C越小, 容错性越强, 易欠拟合

4. 核函数
核函数: 用于处理非线性数据
线性核-Linear, K(xi, xj) = xi^T * xj (适用于线性可分数据)
径向基核/高斯核-RBF, K(xi, xj) = exp(-Y ||xi - xj||^2 ) | Y > 0, 控制核函数的宽度, Y越大, 拟合越局部
多项式核, K(xi, yi) = (xi^T * xj + 1)^d | d为多项式阶数 
"""

"""
优点
基于结构风险最小化，泛化能力强，不易过拟合
通过核函数处理高维数据，无需降维
仅依赖支持向量/离超平面最近的样本，计算高效
可解释性强，超平面由支持向量决定

缺点
训练时间随样本量增加急剧增长/不适合百万级以上数据
对噪声和异常值敏感/使用前需要对数据进行预处理
多分类间接实现 ovo/ovr, 复杂度高
核函数和参数-C/Y 调优复杂
"""

"""
适用场景
小规模数据集(样本数小于10万)
高维特征数据(文本分类/特征为词向量)
非线性问题(RBF核等)

实际应用
文本分类-垃圾邮件识别、情感分析->高维词袋特征, 线性核/RBF核效果好
图像识别-手写数字识别、人脸识别->核函数处理图像的非线性特征
生物信息学-蛋白质分类、基因序列分析->高维特征的分类
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# 二分类：乳腺癌数据集
data = load_breast_cancer()
X = data.data
y = data.target

# 划分数据集8：2
# 分层抽样开关 stratify=y, 仅适用于分类问题
# 保证训练集和测试集的 类别比例 与 原始数据 一致
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# SVM-二分类模型参数
svm = SVC(
    kernel='rbf',  # 径向基核函（处理非线性）
    C=1.0,  # 正则化参数
    gamma='scale',  # 核系数（默认根据特征数自动计算）
    random_state=42
)

# 模型拟合-训练集
svm.fit(X_train_s, y_train)

# 评估预测-测试集
y_pred = svm.predict(X_test_s)

# 模型评估
accuracy_score = accuracy_score(y_test, y_pred)
classification_report = classification_report(y_test, y_pred, target_names=['恶性', '良性'])
print(f"accuracy:{accuracy_score:.2%}")
print(f"classification_report:\n{classification_report}")