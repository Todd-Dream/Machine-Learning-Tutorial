import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = fetch_california_housing()
X = data.data
y = data.target

# 划分数据集
X_train, X_temp, y_train, y_temp = train_test_split(X, y, train_size=0.7, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, train_size=0.33, random_state=42)

# 初始化模型
lgb_reg = LGBMRegressor(
    boosting_type='gbdt',          # 提升类型
    num_leaves=31,                 # 叶子节点数
    max_depth=-1,                  # 树的最大深度
    learning_rate=0.1,             # 学习率
    n_estimators=500,              # 树的数量
    subsample=0.8,                 # 样本采样比例
    colsample_bytree=0.8,          # 特征采样比例
    subsample_for_bin=200000,      # 构建直方图的样本数
    max_bin=255,                   # 连续特征的最大桶数
    reg_alpha=0,                   # L1 正则化
    reg_lambda=0,                  # L2 正则化
    min_split_gain=0.0,            # 分裂的最小增益
    min_child_weight=0.001,        # 子节点的最小样本权重和
    objective='regression',        # 回归目标函数：regression（平方误差）、regression_l1（绝对误差）、huber（Huber损失）
    random_state=42,               # 随机种子
    n_jobs=-1,                     # 并行线程数
    silent=True,                   # 是否静默输出
    importance_type='split',       # 特征重要性计算方式
    metric='rmse'                  # 评估指标：rmse（均方根误差）、mae（平均绝对误差）
)

# 模型拟合
lgb_reg.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric='rmse'
)

# 模型预测
y_pred = lgb_reg.predict(X_test)

# 模型评估
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE:{mse:.4f}")
print(f"RMSE:{rmse:.4f}")
print(f"MAE:{mae:.4f}")
print(f"R^2:{r2:.4f}")

# 真实值 vs 预测值
plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel("真实值(万美元)")
plt.ylabel("预测值(万美元)")
plt.title("LightGBM回归 真实值 vs 预测值")
plt.grid()
plt.show()

# 特征重要性
feature_names = data.feature_names
importance = lgb_reg.feature_importances_
heat_imp = pd.DataFrame({
    'feature_names': feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)
print(f"特征重要性:\n{heat_imp}")

# 特征重要性可视化
plt.figure(figsize=(10, 8))
plt.barh(heat_imp['feature_names'], heat_imp['importance'], color='skyblue')
plt.xlabel("importance")
plt.title("LightGBM回归 特征重要性")
plt.grid(alpha=0.3)
plt.gca().invert_yaxis()
plt.show()

data_pred = pd.DataFrame({
    'y_pred':y_pred,
    'y_real':y_test
})
print(data_pred)


