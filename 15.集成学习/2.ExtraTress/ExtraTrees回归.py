"""
工作流程
数据准备: 预处理训练数据(缺失值, 编码)
构建森林:
1) 样本随机, Bootstrap采样生成训练子集
2) 特征随机, 节点分裂时随机选择 n 个特征作为候选
3) 分裂点随机, 对候选特征随机选择分裂点, 划分节点
4) 生成完整树, 不剪枝, 叶节点为该节点样本的均值
集成预测: 新样本输入所有的树, 最终预测值为树预测值的均值

核心公式
分裂准则: 均方误差, 平均绝对误差
预测规则: y_pred = 1/n * yi (yi ->第 i 棵树的预测值)
袋外误差: OOB_mse = 1/N  * (yi - yi_oob)^2 (yi_oob ->袋外树预测值)

优点: 对非线性回归任务拟合能力强, 训练速度快, 抗过拟合
缺点: 对异常值比随机森林更敏感(分裂点随机可能误分异常值), 对纯线性数据拟合效果不如线性回归
"""

"""
ExtraTrees 与 随机森林 对比

ExtraTrees 
分裂点: 随机选择     | 寻找最优分裂点
训练速度: 快        | 慢
随机性: 极高        | 较高
方差: 更低(抗过拟合) | 较高
偏差: 略高          | 略低
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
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

# 初始化模型
extra_reg = ExtraTreesRegressor(
    n_estimators=100,     # 决策树的个数: 100 棵决策树
    criterion='mse',      # 均方误差评估节点纯度
    max_depth=None,       # 树无深度限制
    min_samples_split=2,  # 节点分裂最小样本数 2
    min_samples_leaf=1,   # 节点最小样本数 1
    max_features='sqrt',  # 节点随机选择特征 sqrt(特征个数) = sqrt(8) =3
    bootstrap=True,       # 开启Bootstrap样本随机
    oob_score=True,       # 计算袋外R^2分数
    n_jobs=-1,            # 所有CPU核心并行训练
    random_state=42,      # 固定随机种子
    verbose=0             # 不输出训练日志
)

# 模型拟合-训练集
extra_reg.fit(X_train, y_train)

# 模型预测-测试集
y_pred = extra_reg.predict(X_test)

# 模型评估
oob_score = extra_reg.oob_score_
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2_score = r2_score(y_test, y_pred)
print(f"袋外分数:\t{oob_score:.4f}")
print(f"均方误差:\t{mse:.4f}")
print(f"均方根误差:\t{rmse:.4f}")
print(f"平均绝对误差:\t{mae:.4f}")
print(f"R^2:\t{r2_score:.4f}")

# 特征重要性分析
importance = extra_reg.feature_importances_
importance_df = pd.DataFrame({
    'feature_names':feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)
print(importance_df)

# 真实值与预测对比图
plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_pred.min(), y_pred.max()], 'r--')
plt.xlabel("真实房价(万美元)")
plt.ylabel("预测房价(万美元)")
plt.title("ExtraTrees回归 真实值与预测值 对比")
plt.show()

# 特征重要性可视化
plt.figure(figsize=(10, 8))
plt.barh(importance_df['feature_names'], importance_df['importance'],  color='lightgreen')
plt.xlabel('importance')
plt.title('ExtraTrees回归 特征重要性')
plt.gca().invert_yaxis()
plt.show()
