"""
岭回归-L2正则化线性回归
核心思想
在普通线性回归的损失函数中加入系数平方和的正则化项，
通过惩罚大系数防止过拟合

与LASSO回归的区别
L2正则化不会将系数压缩至0（不剔除特征）
让所有系数变小，对高度相关的特征会让系数趋于平均（而非随机保留一个）
岭回归-L2正则化适合不能丢特征的场景
LASSO-L1正则化适合自动降维的场景

核心公式
预测函数-与普通线性回归一致
y'= w1 x1 + w2 x2 + ... + wn xn + b
w1, w2, ..., wn 为特征系数（权重）, b 是截距, y'是预测值

损失函数-均方误差MSE + L2正则化项
L(w, b) =[ 1/m * SUM(yi_pred - yi_real )^2 ] + [ a * SUM(wj^2)]
第一个[]: MSE(均方误差), 确保模型对训练数据的拟合能力、
第二个[]: L2正则化(惩罚项), a >=0 表示正则化强度
a = 0 退化为线性回归
a 越大，对大系数的惩罚越强，所有系数会被压缩越小（但不会为0）
"""

"""
优点
缓解过拟合：L2正则化通过惩罚大系数，避免模型过拟合数据中的噪声数据，提高泛化能力
多重共线性稳健：当特征高度相关时，L2正则化会使相关特征系数均摊权重，系数稳定
保留所有特征：不会将任何特征压缩至0
适用于高维数据

缺点
无特征选择能力：所有特征的系数均为0，模型可能会保留冗余特征
对正则化参数a敏感：a太小可能过拟合，太大欠拟合
仅适用线性关系：本质是线性模型，无法捕捉数据的非线性关联
"""

"""
适用场景
存在多重共线性：特征间高度相关，需要相关特征的系数更稳定
需要保留所有特征：业务场景要求不能丢弃任何特征
高维数据但特征均有意义：特征数多，但没有特征都有意义
普通线性回归失效：当特征数>=样本数，普通线性回归闭式解不存在/矩阵不可逆，可用L2正则求解
"""

"""
应用案例
前提条件：保留所有的特征
经济学预测，医药指标分析，图像处理，推荐系统基础模型
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib as mpl
import warnings
mpl.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集
housing = fetch_california_housing()
X_true = housing.data  # 共8个特征
y = housing.target

# 构造数据集: 模拟多重共线性-添加3个高度相关特征
np.random.seed(42)
X_corr1 = X_true[:,0] + np.random.normal(0, 0.05, size=X_true.shape[0])  # 与特征1高度相关
X_corr2 = X_true[:,2] + np.random.normal(0, 0.05, size=X_true.shape[0])  # 与特征2高度相关
X_corr3 = X_true[:,3] + np.random.normal(0, 0.05, size=X_true.shape[0])  # 与特征3高度相关

# 合并特征：原始特征8个+3个高度相关特征 = 11 个特征
X = np.hstack([X_true,
               X_corr1.reshape(-1, 1),
               X_corr2.reshape(-1, 1),
               X_corr3.reshape(-1, 1)
               ])

# 特征名称（标记相关特征）
feature_names = list(housing.feature_names) + [
    f'与{housing.feature_names[0]}相关',
    f'与{housing.feature_names[1]}相关',
    f'与{housing.feature_names[2]}相关',
]

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 交叉验证求解模型最优参数a
"""
Ridge关键参数：
alphas：正则化强度（a越大，惩罚越强，系数越小）
fit_intercept：是否拟合截距（默认True）
max_iter：迭代次数（岭回归可通过解析解或梯度下降求解，此处用解析解）
cv：交叉验证折数（RidgeCV中使用）
"""
# 以下为新版本RidgeCV求解最优参数a值
# ridge_cv = RidgeCV(
#     alphas=np.logspace(-4, 1, 100),  # 候选a值（对数分布，覆盖多个数量级）
#     cv=5,                            # 5折交叉验证
#     fit_intercept=True
# )
# ridge_cv.fit(X_train_scaled, y_train)
# print(f"最优正则化参数α：{ridge_cv.alpha_:.6f}")


# 新版本的替代方案如下
# GridSearchCV做交叉验证-替代RidgeCV
alphas = np.logspace(-4, 1, 100)  # 候选a值(对数分布, 覆盖多个数量级别)
grid_search = GridSearchCV(
    estimator=Ridge(fit_intercept=True, solver='sparse_cg'),  # 基础模型
    param_grid={'alpha': alphas},  # 传入候选a值
    cv=5,  # 5折交叉验证
    scoring='neg_mean_squared_error'  # 评估指标-负MSE
)
# 拟合数据，开始搜索最优a
grid_search.fit(X_train_s, y_train)
best_alpha = grid_search.best_params_['alpha']  # 最优a
print(f"最优正则化参数a：{best_alpha:.6f}")

# 建立模型
ridge = Ridge(
    alpha=best_alpha,
    random_state=42,
    fit_intercept=True,
    solver='sparse_cg'
)

# 模型预测
ridge = ridge.fit(X_train_s, y_train)
y_pred = ridge.predict(X_test_s)

# 模型评估
mse = mean_squared_error(y_test, y_pred)
r_score = r2_score(y_test, y_pred)
print(f"测试集MSE:\t{mse}")
print(f"测试集R^2:\t{r_score}")


# 训练普通线性回归（对比用）
from sklearn.linear_model import LinearRegression
lr = LinearRegression(fit_intercept=True)
lr.fit(X_train_s, y_train)
# 提取系数
coef_ridge = ridge.coef_  # 最优岭回归的系数
coef_lr = lr.coef_             # 普通线性回归的系数
# 绘制对比图
plt.figure(figsize=(14, 6))
x = np.arange(len(feature_names))
width = 0.35
plt.bar(x - width/2, coef_ridge, width, label='岭回归', color='skyblue')
plt.bar(x + width/2, coef_lr, width, label='普通线性回归', color='orange')
plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
plt.xlabel('特征名称')
plt.ylabel('系数值')
plt.title(f'岭回归 vs 普通线性回归系数对比（α={best_alpha:.6f}）')
plt.xticks(x, feature_names, rotation=45, ha='right')
plt.legend()
plt.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.show()