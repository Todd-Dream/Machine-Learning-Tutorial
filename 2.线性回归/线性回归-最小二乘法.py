"""
线性回归-用于预测连续型数值的监督学习算法
核心思想：
构建线性函数拟合特征值与标签的关系，最小化预测值与真实值的误差
y'= w1 x1 + w2 x2 + ... + wn xn + b
w1, w2, ..., wn 为特征系数（权重）, b 是截距, y'是预测值

算法目标: 最小化均方误差（MSE-损失函数）-> 得到最优的 w, b
L(w, b) = 1/m * SUM(yi_pred - yi_real )^2
L(w, b) =  (真实值与预测值的误差 -> 平方 -> 求和 -> 均值) = (均方误差)
"""

"""
优点
简单易理解: 需要线性函数, 系数可解释(例如, x每增加1单位, y平均增加w1)
计算高效: 最小二乘法可直接求闭式解, 无需迭代; 梯度下降法适合并行计算
可解释性强: 系数的正负和大小直接反映特征变量对因变量的影响(正系数表示正相关, 绝对值越大影响越强)
鲁棒性好: MSE对极端值惩罚适中, 可作为基准模型快速验证规律

缺点
仅能拟合线性关系: 无法捕捉自变量与因变量的非线性关联（如x^2 lnx), 需要自行进行构造
对多重共线性敏感: 若特征间高度相关, 会导致系数不稳定, 解释性变差
对极端值敏感: MSE对异常值(如天价房价)惩罚较大, 可能使模型偏向极端值
依赖数据分布假设: 需要残差数据服从正态分布, 若残差数据不符合假设, 预测精度可能下降
"""


"""
适用场景
自变量与因变量呈线性关系: 通过散点图/相关性分析(Pearson系数)初步验证线性趋势
低/中维数据: 特征数据特征不宜过多(最小二乘法在高维数据计算慢, 梯度下降法需要调参)
强解释场景: 如医疗中, 哪个指标影响病情
数据量适中/极大: 小数据-用最小二乘法, 大数据-用梯度下降法（迭代优化）

应用案例
房价预测、销量预测、能源消耗预测、学生成绩预测等
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# 加载数据集
housing = fetch_california_housing()
X = housing.data  # 自变量
y = housing.target  # 因变量
feature_names = housing.feature_names
print(f"数据集规模: {X.shape} | 特征名称: {feature_names}")

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 对数据集进行标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 训练集建立模型（线性回归-最小二乘法）
"""
最小二乘法各个参数含义：
LinearRegression参数：
fit_intercept：是否拟合截距（默认True）
normalize：是否归一化（此处已单独标准化，设为False）
n_jobs：并行计算数（-1表示用所有CPU）
"""
lr_ols = LinearRegression()
lr_ols.fit(X_train_s, y_train)

# 模型预测测试集
y_pred = lr_ols.predict(X_test_s)

# 评估模型效果
mse = mean_squared_error(y_test, y_pred)
r2_score = r2_score(y_test, y_pred)


print("====最小二乘法结果====")
print(f"测试集MSE:\t{mse}")
print(f"测试集R^2:\t{r2_score}")
print(f"特征系数(w):\t{lr_ols.coef_[:8]}")
print(f"截距(b):\t{lr_ols.intercept_:.4f}")







