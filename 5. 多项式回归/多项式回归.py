"""
多项式回归
核心思想
构造多项式特征（高阶项，交互项），
将自变量与因变量的非线性关系转换为线性关系建模
多项式回归可对原始数据进行升维，捕捉非线性趋势
二次多项式：y = w1 * x + w2 * x^2 + b
交互项式：y = w1 * x1 + w2 * x2 + w3 * x1 * x2 + w4 * x1^2 + w5 * x2^2 + b\
本质：线性模型（参数w是线性组合），但是特征空间x被拓展到高阶/多项式维度

注意事项
优先选择低阶多项式（2-3阶），避免高阶导致过拟合
结合正则化（多项式回归+岭回归），缓解过拟合风险
特征标准化（高阶项 量纲差异大，影响参数学习）
"""

"""
优点
拟合非线性关系：可捕捉特征与因变量的曲线关系（二次、三次曲线），灵活性高
实现简单：基于线性回归框架，增加多项式转换，无需更改模型核心逻辑
可解释性强：低阶多项式的特征意义仍可解释（如x^2表示边际效应递增/递减）

缺点
易过拟合： 高阶多项式（5阶以上）会过度拟合训练数据中的噪声，导致泛化能力差
特征维度爆炸：特征数会随着阶数急剧增加，易引发维度灾难，计算量大，过拟合风险高
对异常值敏感：高阶项会放大异常值影响（如极端值x经过x^5转换后数值极大，主导模型预测）
解释性下降：高阶项与和交互项的意义不直观（如，x1*x2难以用业务逻辑解释）
"""

"""
适用场景
特征与目标变量存在明显非线性趋势：通过可视化初步观察曲线关系
低阶多项式可近似场景：非线性关系不极端，高阶项无意义
数据量适中：需足够样本支持多项特征学习
"""

"""
应用案例
物理学模型：自由落体运动的距离与时间呈二次关系，可用二次多项式回归拟合
经济学边际效应：广告投入与销量的关系（初期销量随投入递增，后期增速放缓甚至下降），适合二次多项式
生物学生长曲线：细菌繁殖、植物生长初期加速，后期放缓趋势，可用三次多项式近似
房价与房龄：房龄较小时房价随年龄增长下降缓慢，房龄较大时下降加速，符合二次多项关系
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 生成模拟数据
np.random.seed(42)

# x: 0~10之间100个点，形状为（100，1）
X = np.linspace(0, 10, 100).reshape(-1, 1)

# y: 二次函数+噪声 （噪声幅度1.5）
y = 0.5*X**2 + 2*X + 3 + np.random.normal(0, 1.5, size=X.shape)

# 可视化原始数据（非线性）
plt.figure(figsize=(10, 8))
plt.scatter(X, y, alpha=0.6, color='blue', label='原始数据')
plt.xlabel('x')
plt.ylabel('y')
plt.title('原始数据的非线性分布')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 划分数据集（训练集/测试集）
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 多项式回归实现(1阶-线性, 2阶-二次，5阶-高阶)
degrees = [1, 2, 5]

# 存储不同模型的结果
models = []  # 存储模型
mse_train_list = []  # 存储训练集MSE
mse_test_list = []  # 存储测试集MSE
r2_test_list = []  # 存储测试集R^2得分

for degree in degrees:

    # 多项式特征生成
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)  # 转换训练集特征 x->[x, x^2, x^3, ... x^degree]
    X_test_poly = poly.transform(X_test)  # 转换测试集特征（复用训练集的特征转换规则）

    # 特征数据标准化
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_poly)
    X_test_s = scaler.transform(X_test_poly)

    # 线性回归拟合多特征
    model = LinearRegression()
    model.fit(X_train_s, y_train)
    models.append(model)

    # 线性回归预测
    y_train_pred = model.predict(X_train_s)
    y_test_pred = model.predict(X_test_s)

    # 线性回归评估
    mse_train = mean_squared_error(y_train, y_train_pred)
    mse_test = mean_squared_error(y_test, y_test_pred)
    r2_test_score = r2_score(y_test, y_test_pred)
    mse_train_list.append(mse_train)
    mse_test_list.append(mse_test)
    r2_test_list.append(r2_test_score)
    print(f"阶数:{degree}\t多项式特征数:{X_train_poly.shape[1]}\t"
          f"训练集MSE:{mse_train:.4f}\t测试集MSE:{mse_test:.4f}\t测试集R^2:{r2_test_score:.4f}")

# 可视化不同阶数的拟合效果
plt.figure(figsize=(12, 8))
plt.scatter(X, y, alpha=0.5, color='blue', label='原始数据')

# 绘制不同阶数的拟合曲线（用排序后的x确保曲线平滑）
x_plot = np.linspace(0, 10, 200).reshape(-1, 1)  # 更密集的x用于绘图
for i, degree in enumerate(degrees):
    # 对绘图数据做同样的多项式转换和标准化
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    x_plot_poly = poly.fit_transform(x_plot)

    scaler = StandardScaler()
    x_plot_poly_scaled = scaler.fit_transform(x_plot_poly)  # 仅为绘图，用x_plot的标准化
    y_plot = models[i].predict(x_plot_poly_scaled)

    plt.plot(x_plot, y_plot, linewidth=2, label=f'{degree}阶多项式（测试集R^2={r2_test_list[i]:.3f}）')

plt.xlabel('x')
plt.ylabel('y')
plt.title('不同阶数多项式回归的拟合效果对比')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 可视化不同阶数的误差（过拟合现象）
plt.figure(figsize=(10, 5))
x_ticks = np.arange(len(degrees))
width = 0.35

# 绘制训练集和测试集MSE
plt.bar(x_ticks - width / 2, mse_train_list, width, label='训练集MSE', color='lightblue')
plt.bar(x_ticks + width / 2, mse_test_list, width, label='测试集MSE', color='orange')
plt.xticks(x_ticks, degrees)
plt.xlabel('多项式阶数')
plt.ylabel('均方误差（MSE）')
plt.title('不同阶数的训练集与测试集MSE对比（体现过拟合）')
plt.legend()
plt.grid(alpha=0.3, axis='y')
plt.show()



