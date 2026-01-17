"""
支持向量回归机-SVR
核心思想
寻找一个超平面 /回归函数，
使大多数样本落在 e-管道内 /即预测值与真实值的差 <= e
同时,使超平面尽可能平坦 /权重向量的模最小

对于超出管道的样本，通过松弛变量计算损失，通过正则化参数控制超出部分的惩罚
非线性回归通过核函数将样本映射到高维空间，再在高维空间中做线性回归
"""

"""
核心公式

回归函数：
f(x) = w^T * x + b (线性回归)  
f(x) = sum [ai * K(xi, x)] + b (非线性回归通过核函数映射)
e-管道： 样本(xi, yi) 满足 |f(xi) - yi| <= e 时，无损失，超出则计算损失

目标函数：
min(w, b, $, $*) ||w^2|| / 2 + C sum($i +$i*)
约束条件：
f(xi) - yi <= e + $i  (上边界超出)
yi - f(xi) <= e + $i* (下边界超出)
$i, $i* >= 0 (松弛变量)

关键参数：
C: 正则化参数, C越大, 对超出e的样本惩罚越重, 容易过拟合
e: e-管道宽度, e越大, 允许误差的范围越大, 模型越简单
kernel(K): 核函数, 详见SVM二分类
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 由于导入官方的数据集，此处忽略数据预处理步骤-缺失值/异常值处理
# 加载数据集
data = fetch_california_housing()
X = data.data
y = data.target

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# SVR模型参数
svr = SVR(
    kernel='rbf',  # 径向基核(处理非线性)
    C=10.0,  # 正则化参数(根据数据调整)
    epsilon=0.1,  # E-管道参数
    gamma='scale'  # 核函数
)

# 训练集拟合
svr.fit(X_train_s, y_train)

# 预测模型评估-测试集
y_pred = svr.predict(X_test_s)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_absolute_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2_score = r2_score(y_test, y_pred)

print(f"训练集MSE:\t{mse:.4f}")
print(f"训练集RMSE:\t{rmse:.4f}")
print(f"训练集MAE:\t{mae:.4f}")
print(f"训练集R^2:\t{r2_score:.4f}")
