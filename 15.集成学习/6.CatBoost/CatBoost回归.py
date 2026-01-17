"""
工作流程
训练集: D={(x1, y1),(x2,y2),...,(xn,yn)}, yi为连续值, xi为连续/类别特征
弱学习器: 对称决策树, 每层所有节点用同一特征分裂
损失函数: 默认均方误差(MSE), 可选MAE(绝对误差)、Huber损失(鲁棒异常值)
类别特征编码: 目标统计量ts, 平衡类别分布和全局均值

运行步骤
1. 数据预处理(类别特征处理)
2. 初始化强学习器: 初始预测为全局正样本的对数几率(保证初始损失最小)
   F0(x) = 1/N * sum(yi)
3. 迭代训练弱学习器
   1) 计算残差(梯度): 残差为损失函数对当前预测值的负梯度(拟合方向)
      rti = a(yi, Ft-1(xi)) / aFt-1(xi) = yi - o(Ft-1(xi))
   2) 有序提升采样: 随机生成样本排列, 基于排列计算 有序梯度, 避免梯度估计偏差
   3) 训练对称决策树: 用当前残差 rti 训练第t棵对称决策树 ht(x)
   4) 更新强学习器(学习率n控制步长): Ft(x) = Ft-1(x) + n * ht(x)
   5) 正则化: L2正则, 样本子采样, 树深度限制, 防止过拟合
4. 预测结果
   集成所有树的预测值
   y'= F0(x) + n * h1(x) + n * h2(x) + ... + n * ht(x)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
california = fetch_california_housing()
X = pd.DataFrame(california.data, columns=california.feature_names)
y = california.target

# 手动添加类别特征(模拟真实场景: 地区类别、房屋类型)
np.random.seed(42)
X['region'] = np.random.choice(['North', 'South', 'East', 'West'], size=len(X))
X['house_type'] = np.random.choice(['Apartment', 'House', 'Villa'], size=len(X))

# 划分数据集:(训练集/验证集/测试集-7:1:2)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, train_size=0.7, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, train_size=0.33, random_state=42)

# 识别类别特征
cat_features = ['region', 'house_type']
print(f"类别特征:{cat_features}")

# 封装为CatBoost Pool
train_pool = Pool(data=X_train, label=y_train, cat_features=cat_features)
val_pool = Pool(data=X_val, label=y_val, cat_features=cat_features)
test_pool = Pool(data=X_test, label=y_test, cat_features=cat_features)

# 初始化CatBoost模型
cb_reg = CatBoostRegressor(
    loss_function='RMSE',       # 回归损失: 均方根误差(与目标量纲一致)
    learning_rate=0.05,         # 学习率: 0.05(平衡拟合与泛化)
    iterations=500,             # 500棵对称决策树
    depth=6,                    # 树的深度: 6层
    l2_leaf_reg=5,              # L2正则: 减少过拟合
    rsm=0.8,                    # 样本采样比例
    cat_features=cat_features,  # 指定类别特征
    early_stopping_rounds=50,   # 早停: 验证集损失50轮不下降停止
    verbose=100,                # 每100轮输出一次训练日志
    random_state=42,            # 固定随机种子
    task_type='CPU'             # 训练硬件
)

# 模型拟合调优-训练集/验证集
cb_reg.fit(
    train_pool,           # 传递训练集
    eval_set=val_pool,    # 传递验证集
    use_best_model=True   # 使用验证集最优模型, 避免过拟合
)

# 模型预测-测试集
y_pred = cb_reg.predict(test_pool)

# 模型评估
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE:{mse:.4f}")
print(f"RMSE:{rmse:.4f}")
print(f"MAE:{mae:.4f}")
print(f"R^2:{r2:.2%}")

# 真实值与预测值
plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel("真实房价(万美元)")
plt.ylabel("预测房价(万美元)")
plt.title("真实值 vs 预测值")
plt.grid()
plt.show()

# 特征重要性
feat_imp = cb_reg.get_feature_importance(prettified=True)
print(f"特征重要性:{feat_imp}")
plt.figure(figsize=(10, 8))
plt.barh(feat_imp['Feature Id'], feat_imp['Importances'])
plt.xlabel("特征重要性")
plt.ylabel("特征名称")
plt.title("CatBoost回归 特征重要性")
plt.show()

# 训练损失函数
plt.figure(figsize=(10, 8))
train_loss = cb_reg.get_evals_result()['learn']['RMSE']
val_loss = cb_reg.get_evals_result()['validation']['RMSE']
plt.plot(train_loss, label='Train RMSE')
plt.plot(val_loss, label='Val RMSE')
plt.xlabel('迭代次数')
plt.ylabel('RMSE')
plt.title('CatBoost 训练集/验证集 迭代次数')
plt.legend()
plt.grid()
plt.show()

# 待预测的数据
new_data = pd.DataFrame({
    'MedInc': [8.3252, 3.8462, 5.6431],            # 连续特征：收入中位数
    'HouseAge': [41.0, 21.0, 52.0],                # 连续特征：房屋年龄
    'AveRooms': [6.9841, 6.2381, 8.2881],          # 连续特征：平均房间数
    'AveBedrms': [1.0238, 0.9719, 1.0734],         # 连续特征：平均卧室数
    'Population': [322.0, 2401.0, 496.0],          # 连续特征：人口数
    'AveOccup': [2.5556, 2.1098, 2.8333],          # 连续特征：平均居住人数
    'Latitude': [37.88, 37.86, 37.85],             # 连续特征：纬度
    'Longitude': [-122.23, -122.22, -122.25],      # 连续特征：经度
    'region': ['North', 'South', 'East'],          # 类别特征：地区（与训练时一致）
    'house_type': ['House', 'Apartment', 'Villa']  # 类别特征：房屋类型
})

# 方法1
new_pool = Pool(data=new_data, cat_features=cat_features)
new_result1 = cb_reg.predict(new_pool)
print(f"新数据预测结果1:{new_result1}")

# 方法2
new_result2 = cb_reg.predict(new_data)
print(f"新数据预测结果2:{new_result2}")