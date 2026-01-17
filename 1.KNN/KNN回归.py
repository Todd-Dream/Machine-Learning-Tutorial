"""
KNN回归算法的核心思想：
对于新样本，先计算与训练集中所有样本的距离，找出距离最近的k个样本，
再对 k个近邻的连续值取均值（等权重）或加权均值（距离越近权重越大） ，作为新样本的预测结果
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib as mpl
import warnings
warnings.filterwarnings('ignore')
mpl.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据(加州房价，20640 * 8 连续特征)
X, y = fetch_california_housing(return_X_y=True, as_frame=True)

# 选择两个特征作为自变量
X = X[['MedInc','AveRooms']]

# 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 对数据进行标准化（KNN对量纲敏感）
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 建立模型 【k值 = 5】
knn = KNeighborsRegressor(n_neighbors=5, weights='uniform', algorithm='auto')
knn.fit(X_train_s, y_train)

# 预测
y_pred = knn.predict(X_test_s)

# 评估
print("R^2:\t", r2_score(y_test, y_pred))
print("MSE:\t", mean_squared_error(y_test, y_pred))
print("RMSE:\t", np.sqrt(mean_squared_error(y_test, y_pred)))
print("MAE:\t", mean_absolute_error(y_test, y_pred))
