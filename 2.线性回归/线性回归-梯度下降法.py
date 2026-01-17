import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 加载数据集
housing = fetch_california_housing()
X = housing.data
y = housing.target
feature_names = housing.feature_names
print(f"数据集规模: {X.shape}|特征名称:{feature_names}")

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 数据集标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 训练集建立模型(线性回归-梯度下降法)
"""
SGDRegressor各参数含义
loss='squared_error': 对应MSE损失（线性回归的损失函数）
penalty=None: 不使用正则化（纯梯度下降）
fit_intercept=True: 拟合截距
learning_rate= 'invscaling': 学习率随迭代衰减（适合梯度下降）
eta0=0.01: 初始学习率
max_iter=1000: 最大迭代次数
random_state=42: 固定随机种子
"""
lr_sgd = SGDRegressor(
    loss='squared_error',  # MSE作为损失函数（线性回归）
    penalty=None,  # 无正则化
    fit_intercept=True,  # 拟合截距
    learning_rate='invscaling',
    eta0=0.01,  # 初始学习率
    max_iter=1000,  # 最大迭代次数
    random_state=42  # 固定随机种子，确保每次运行结果相同
)
lr_sgd.fit(X_train_s, y_train)

# 模型预测测试集
y_pred = lr_sgd.predict(X_test_s)


# 评估模型效果
mse = mean_squared_error(y_test, y_pred)
r2_score = r2_score(y_test, y_pred)

print("====梯度下降法结果====")
print(f"测试集MSE:\t{mse}")
print(f"测试集R^2:\t{r2_score}")
print(f"特征系数(w):\t{lr_sgd.coef_[:8]}")
print(f"截距(b):\t{lr_sgd.intercept_[0]:.4f}")





