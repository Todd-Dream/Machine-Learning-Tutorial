"""
BP神经网络回归任务与分类任务思想基本相同
区别：
1.输出层无需利用激活函数激活
2.损失函数不再是交叉熵
利用 MSE-均值误差作为损失函数
单个样本损失: L = (y-y')^2
批量样本损失: L = 1/N sum(yi - yi')^2 | N 代表 N个样本
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False
warnings.filterwarnings('ignore')

# 加载数据集
# data = load_diabetes()
data = fetch_california_housing()
X = data.data
y = data.target
print(f"样本数:{X.shape[0]},特征数:{X.shape[1]}")
print(f"目标值范围:[{y.min()},{y.max()}]")

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 建立模型设置模型参数-参数含义详解BP神经网络分类.py
mlp = MLPRegressor(
    hidden_layer_sizes=(64,32),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=500,
    alpha=0.001,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42
)

# 训练集拟合
mlp.fit(X_train_s, y_train)

# 模型评估与预测-测试集
y_pred = mlp.predict(X_test_s)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2_score = r2_score(y_test, y_pred)
print(f"MSE:\t{mse:.4f}")
print(f"RMSE:\t{rmse:.4f}")
print(f"MAE:\t{mae:.4f}")
print(f"R^2:\t{r2_score:.4f}")

# 可视化 预测值 vs 真实值
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, label='预测值 vs 真实值')  # 散点图
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label='理想拟合线(y=x)')  # 理想线
plt.xlabel("真实房价进展")
plt.ylabel("预测房价进展")
plt.title("BP神经网络回归: 预测值与真实值对比")
plt.legend()
plt.show()

# 可视化训练损失变化
plt.figure(figsize=(8, 6))
plt.plot(mlp.loss_curve_, label='训练损失MSE')
plt.xlabel('迭代次数')
plt.ylabel('均方误差MSE')
plt.title('BP神经网络训练损失变化')
plt.legend()
plt.show()

