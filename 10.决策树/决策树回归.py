"""
核心指标
MSE - 均方误差
衡量目标值与 均值 的平方差, 值越小越集中
MSE = 1/n * SUM (yi - yi_mean)^2

MAE - 平均绝对误差
衡量目标值与 中位数 的绝对差, 对异常值更稳健
MAE = 1/n SUM( | yi - y_median |)

决策树回归算法 核心是 CART, 同时支持分类和回归
用 MSE/MAE 衡量分割效果, 生成二叉树

工作流程:
与分类的核心思想类似, 但在最终求解的结果时, 需要对叶节点中的y值求均值
"""

"""
补充
MSE = 1/n * (yi-y的均值)^2
根节点MSE = 1/n (yi - yi_mean)^2
分类后的MSE = n_左 / n_总 * MSE_左 + n_右/n_总 * MSE_右

MSE左 = 1/n_左 (yi_左 - y左_均值)
MSE右 = 1/n_右 (yi_右 - y右_均值)

"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集
data = fetch_california_housing()
X = data.data
y = data.target
feature_names = data.feature_names

# 划分数据集
X_train, X_test, y_trian, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 设置模型参数
clr = DecisionTreeRegressor(
    criterion="squared_error",  # 离散程度: MSE
    max_depth=5,                # 预剪枝: 最大深度5
    min_samples_split=20,       # 预剪枝: 节点分裂至少20个样本
    min_samples_leaf=10,        # 预剪枝: 叶节点至少保留10个样本
    ccp_alpha=0.001,            # 后剪枝: 复杂度参数
    random_state=42
)

# 模型拟合-训练集
clr.fit(X_train, y_trian)

# 模型评估-测试集
y_pred = clr.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2_score = r2_score(y_test, y_pred)

print(f"MSE:\t{mse:.4f}")
print(f"RMSE:\t{rmse:.4f}")
print(f"MAE:\t{mae:.4f}")
print(f"R^2:\t{r2_score:.4f}")

# 绘制树结构（前3层）
plt.figure(figsize=(15, 8))
plot_tree(
    clr,
    feature_names=feature_names,
    filled=True,
    max_depth=3,
    fontsize=8
)
plt.title('决策树回归器结构（含剪枝）')
plt.show()

# 预测值 vs 真实值
plt.figure(figsize=(8, 4))
plt.scatter(y_test, y_pred, alpha=0.6, label='预测值 vs 真实值')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label='理想线（y=x）')
plt.xlabel('真实房价中位数（10万美元）')
plt.ylabel('预测房价中位数（10万美元）')
plt.legend()
plt.show()

