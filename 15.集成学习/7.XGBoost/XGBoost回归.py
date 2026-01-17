"""
工作流程
1. 数据预处理(类别特征处理)
    基学习器: CART决策树, 手动处理类别特征(独热编码/标签编码-无大小关系)

2. 初始化学习器
   常数函数, 最小化初始损失函数确认最优常数
   初始预测值 f0(x) = mean(y)
   平方损失 L(y, y') = 1/2 * (y - y')^2
3. 迭代生成K棵CART树, 每棵树拟合当前模型的残差梯度(二阶优化), 并通过正则化控制复杂度
   1) 计算梯度(二阶泰勒展示近似损失函数), 计算每个样本的一阶导数gi 和 二阶导数hi
      gi = ft-1(xi) - yi
      hi = 1
   2) 采样优化(随机行采样-列特征, 随机行采样-样本数据)
   3) 训练CART树(基于分裂增益选择最优分裂)
   4) 计算叶子节点的最优权重wj
      wj = - gi / hi + 入, i 属于每个叶子节点 j 对应样本集合 Ij
   5) 更新学习器
      ft(x) = ft-1(x)+ n * ft(x)
   6) 正则化
      树复杂度正则化/行&列采样/早停机制
4. 预测结果
   基成所有树的预测值
    y' = f0(x) + n * f1(x) + ... + n * fk(x))
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = fetch_california_housing()
X = data.data
y = data.target

# 划分数据集-训练集/验证集/测试集:7:1:2
X_train, X_temp, y_train, y_temp = train_test_split(X, y, random_state=42, train_size=0.7)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, random_state=42, train_size=0.33)

# 初始化模型
xgb_reg = XGBRegressor(
    n_estimators=500,              # 树的数量
    learning_rate=0.1,             # 学习率
    max_depth=5,                   # 树的最大深度
    subsample=0.8,                 # 样本采样比例
    colsample_bytree=0.8,          # 特征采样比例
    gamma=0.1,                     # 分裂最小增益
    min_child_weight=1,            # 子节点最小样本权重和
    reg_alpha=0,                   # L1 正则化
    reg_lambda=1,                  # L2 正则化
    objective='reg:squarederror',  # 回归目标函数（平方误差）
    random_state=42,               # 随机种子
    eval_metric='rmse'             # 评估指标（均方根误差）
)

# 模型拟合-训练集
xgb_reg.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    early_stopping_rounds=100,
    verbose=100
)

# 预测与评估
y_pred= xgb_reg.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE:{mse:.4f}")
print(f"RMSE:{rmse:.4f}")
print(f"MAE:{mae:.4f}")
print(f"R^2:{r2:.4f}")

# 预测值 VS 真实值
plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel("真实房价(万美元)")
plt.ylabel("预测房价(万美元)")
plt.title("XGBoost回归 真实值 VS 预测值")
plt.grid()
plt.show()

# 特征重要性
feature_names = data.feature_names
importance = xgb_reg.feature_importances_
feam_imp = pd.DataFrame({
    'feature_names': feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)
print(f"特征重要性:\n{feam_imp}")

plt.figure(figsize=(10, 8))
plt.barh(feam_imp['feature_names'], feam_imp['importance'], color='skyblue')
plt.xlabel("importance")
plt.title("XGBoost回归特征重要性")
plt.grid(alpha=0.3)
plt.gca().invert_yaxis()
plt.show()
print(y_pred)

data_pred = pd.DataFrame({
    'y_pred':y_pred,
    'y_real':y_test
})
print(data_pred)


