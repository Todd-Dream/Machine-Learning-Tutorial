import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = fetch_california_housing()
X = data.data
y = data.target
feature_names = data.feature_names
df = pd.DataFrame(X, columns=feature_names)
df['MedHouseVal'] = y
print(f"数据集预览:\n{df.head()}")
print(f"数据集形状: {X.shape}")
print(f"特征名称: {feature_names}")

# 数据集划分
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)
print(f"训练集形状{X_train.shape}")
print(f"测试集形状{X_test.shape}")

# 设置模型参数
rf_re = RandomForestRegressor(
    n_estimators=100,     # 创建100棵决策树
    criterion='mse',      # 均方误差作为分裂准则
    max_depth=None,       # 树可以无限生长
    min_samples_split=2,  # 预剪枝: 节点分裂至少2个样本
    min_samples_leaf=1,   # 预剪枝: 叶节点至少保留1个样本
    max_features='sqrt',  # 每个节点分裂时, 考虑sqrt(特征总数) = sqrt(8) = 3个随机特征
    bootstrap=True,       # 自助采样法构建数据集
    oob_score=True,       # 计算袋外分数(对于回归, R^2衡量)
    n_jobs=-1,            # 使用所有CPU核心训练
    random_state=42,      # 保证每次结果一致
    verbose=0             # 不输出详细的训练信息
)

# 模型拟合-训练集
rf_re.fit(X_train, y_train)

# 模型预测评估-测试集
y_pred = rf_re.predict(X_test)

ood_score = rf_re.oob_score_
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
base_r2_score = r2_score(y_test, y_pred)

print("模型评估")
print(f"袋外分数:{ood_score:.4f}")
print(f"MSE:{mse:.4f}")
print(f"RMSE:{rmse:.4f}")
print(f"MAE:{mae:.4f}")
print(f"R^2:{base_r2_score:.4f}")

# 特征重要性------------------------------------
importance = rf_re.feature_importances_
importance_df = pd.DataFrame({
    "features":feature_names,
    "importance":importance
}).sort_values(by='importance', ascending=False)
print("特征重要性")
print(importance_df)

# 特征重要性可视化---------------------------------
plt.figure(figsize=(10, 8))
plt.barh(importance_df['features'], importance_df['importance'], color='skyblue')
plt.xlabel('importance')
plt.title('随机森林回归各特征重要性')
plt.gca().invert_yaxis()
plt.show()

# 真实值与预测值可视化--------------------------------
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('真实房价 (MedHouseVal)')
plt.ylabel('预测房价 (MedHouseVal)')
plt.title('随机森林回归: 真实值 vs. 预测值')
plt.show()

# 模型调优----------------------------------------
# 定义要搜索的参数网格
param_grid = {
    'n_estimators': [50, 100],  # 决策树个数
    'max_depth': [None, 10],    # 树的最大深度
    'min_samples_split': [2, 5]  # 节点分裂个数
}

# 初始化GridSearchCV
grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=3,                              # 3 折交叉验证
    scoring='neg_mean_squared_error',  # 对于回归, 负MSE评估
    n_jobs=-1,
    verbose=1
)

# 训练集搜索最优参数
grid_search.fit(X_train, y_train)

# 得到最优结果
best_params = grid_search.best_params_
best_neg_mse_score = grid_search.best_score_
best_neg_rmse_score = np.sqrt(-grid_search.best_score_)

print(f"最佳参数:\t{best_params}")
print(f"最佳交叉验证负MSE:\t{best_neg_mse_score:.4f}")
print(f"最佳交叉验证RMSE:\t{best_neg_rmse_score:.4f}")

# 最佳模型预测
best_rf_re = grid_search.best_estimator_
y_best_pred = best_rf_re.predict(X_test)
best_r2_score = r2_score(y_test, y_best_pred)
print(f"最佳模型在测试集上的R^2:\t{best_r2_score:4f}")
