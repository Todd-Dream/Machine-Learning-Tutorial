"""
工作流程
训练集: D = {(x1, y1),...,(xN, yN)}, yi为连续值
弱回归器: ht(x) (第t轮弱回归器, 如决策树桩)
样本权重: Dt(i) (第t轮样本i的权重)
弱回归器权重: at (第t轮弱回归器的集成权重)
"""

"""
1. 初始化样本权重: D1(i) = 1/N, i=1,2,..,N
2. 迭代训练弱回归器: (共T轮)
   a. 基于当前样本权重 Dt 训练弱回归器 ht(x)
   b. 计算归一化误差et(i), 公式如下, 范围[0, 1], 根据loss参数选择方式
       Linear loss(默认): et(i) = |yi - ht(xi)|   / max |yi-ht(xi)|
       Square loss:      et(i) = (yi - ht(xi))^2 / max (yi-ht(xi))^2
       Exponential loss: et(i) = 1 - exp(- |yi - ht(xi)| / max |yi-ht(xi)| )
   c. 计算本轮整体误差 et = sum(Dt(i) * et(i)), i属于1~N
   d. 计算弱回归器权重 at, (学习率v控制)
       at = v * ln( 1-et / et)
   e. 更新样本权重(误差大的样本权重升高)
       Dt+1(i) = Dt(i) * exp( at* et(i) ) / Zt, Zt:归一化因子
3. 集成强回归器: s所有T个强回归器加权平均, 最终预测
   H(x) = sum[at * ht(x)] / sum(at), t属于1~T
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = fetch_california_housing()
X = data.data
y = data.target
feature_names = data.feature_names

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 初始化模型参数
ada_reg = AdaBoostRegressor(
    base_estimator=DecisionTreeRegressor(max_depth=10),  # 弱回归器, 决策树桩
    n_estimators=100,                                   # 100个弱回归器
    learning_rate=0.1,                                  # 小学习率降低过拟合
    loss='linear',                                      # 线性损失(对异常值鲁棒)
    random_state=42                                     # 固定随机种子
)

# 训练模型-训练集
ada_reg.fit(X_train, y_train)

# 模型预测-测试集
y_pred = ada_reg.predict(X_test)

# 模型评估
ada_reg_weights = ada_reg.estimator_weights_
ada_reg_errors = ada_reg.estimator_errors_
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"前5个弱回归器weights:{ada_reg_weights[:5]}")
print(f"前5个弱回归器error:{ada_reg_errors[:5]}")
print(f"MSE:{mse:.4f}")
print(f"RMSE:{rmse:.4f}")
print(f"MAE:{mae:.4f}")
print(f"R^2:{r2:.4f}")

plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("真实房价(万美元)")
plt.ylabel("预测房价(万美元)")
plt.title("Adaboost回归: 真实值 vs 预测值")
plt.show()
