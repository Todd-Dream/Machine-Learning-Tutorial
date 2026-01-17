"""
GBDT回归
损失函数: 回归损失 MSE/MAE
每轮CART回归树拟合回归损失的负梯度(即残差)
最终集成所有树的预测值为输出值, 无需概率转换
"""

"""
训练集: D={(x1, y1), (x2, y2), ...,(xn, yn)}, yi为连续值
损失函数: 默认均方误差MSE, L(y, y') = 1/2 * (y-y')^2

1. 初始化强学习器
   初始模型为全局均值(最小化初始MSE)
   F0(x) = 1 / n * sum(yi), i 为 1~n

2. 迭代训练弱学习器(T轮)
   1) 计算负梯度(残差): 负梯度为真实值与当前预测值的差
      rti = aL(yi, F_t-1(xi)) / aF_t-1(xi) = yi - Ft-1(xi)
   
   2) 训练CART回归树
      {xi, rti}训练集, 训练第 t 棵CART回归树 ht(x)
   
   3) 更新强学习器
      Ft(x) = Ft-1(x) + n * ht(x)
   
   4) 正则化: 子采样、树深度限制

3. 最终预测: 输出所有树的加权和(连续值)
   y' = FT(x) = F0(x) + n * h1(x) + ... + n * hT(x)
   
工作流程总结:
F0(x) = 1/n * yi = mean(y)

----------------------------------------------------
第一轮训练
计算残差: e0 = yi - F0(x)
CART回归树: (xi, e0) -> h1(x) (自变量: 特征 xi, 目标列: 残差e0 -> 预测值: h1(x) )
更新学习器: F1(x) = F0(x) + n * h1(x)

第二轮训练
计算残差: e1 = yi - F1(x)
CART回归树: (xi, e1) -> h2(x)------> 第一轮回归树训练得到的残差, 所以命名为e1, 有的命名为e2即作为第二轮训练的目标变量
更新学习器: F2(x) = F1(x) + n * h2(x)

...

第t轮训练
计算残差: et-1 = yi - Ft-1(x)
CART回归树: (xi, et-1) -> ht(x)------> 第t-1轮回归树训练得到的残差, 所以命名为et-1, 有的命名为et即作为第t轮训练的目标变量
更新学习器: Ft(x) = Ft-1(x) + n * ht(x)
----------------------------------------------------
最终结果: Ft(x)=F0+η⋅h1(x)+η⋅h2(x)+...+η⋅ht(x)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 模拟缺失值
np.random.seed(42)
X.loc[X.sample(frac=0.1).index, 'AveBedrms'] = np.nan   # 10%缺失值

# 填充缺失值
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
X = pd.DataFrame(X_imputed, columns=data.feature_names)

# 划分数据集
X_train, X_test,y_train, y_test = train_test_split(X, y, random_state=42, train_size=0.8)

# 初始化GBDT模型参数
gbdt_reg = GradientBoostingRegressor(
    loss='huber',  # 损失函数:Huber (鲁棒异常值, 混合MSE/MAE)
    learning_rate=0.05,       # 学习率:0.05
    n_estimators=500,         # 500棵决策树
    max_depth=5,              # 树深度: 5层
    min_samples_split=5,      # 节点分裂最小样本数: 5
    min_samples_leaf=2,       # 叶节点最小样本数: 2
    subsample=0.8,            # 子采样比例: 80%
    max_features='sqrt',      # 分裂时考虑个 sqrt(特征数)
    validation_fraction=0.1,  # 预留10%验证集
     n_iter_no_change=50,     # 早停, 50轮损失不下降则停止
    random_state=42           # 固定随机种子
)

# 模型训练-训练集
gbdt_reg.fit(X_train, y_train)

# 模型预测-测试集
y_pred = gbdt_reg.predict(X_test)

# 模型评估-测试集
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
plt.scatter(y_test, y_pred, alpha=0.5, color='green')
plt.plot([y_test.min(), y_test.max()],[y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel("真实房价(万美元)")
plt.ylabel("预测房价(万美元)")
plt.title("GBDT回归: 真实值 vs 预测值")
plt.grid(alpha=0.3)
plt.show()

# 特征重要性
feat_imp = gbdt_reg.feature_importances_
feat_imp_df = pd.DataFrame({
    'feature_names': data.feature_names,
    'importance': feat_imp
}).sort_values(by='importance', ascending=False)
print(f"特征重要性\n{feat_imp_df}")

# 特征重要性可视化
plt.figure(figsize=(10, 8))
plt.barh(feat_imp_df['feature_names'], feat_imp_df['importance'], color='skyblue')
plt.xlabel("importance")
plt.ylabel('feature_names')
plt.title("GBDT回归各个特征重要性")
plt.show()

