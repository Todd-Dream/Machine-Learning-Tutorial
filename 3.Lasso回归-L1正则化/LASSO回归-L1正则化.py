"""
LASSO回归-L1正则化线性回归

核心思想-最小化损失函数
在普通线性回归的损失函数中加入系数绝对值之和的正则化项
通过惩罚大系数防止过拟合, 同时实现自动特征选择
即将不重要的特征系数压缩为0

核心公式：
预测函数-同普通线性回归
y'= w1 x1 + w2 x2 + ... + wn xn + b
w1, w2, ..., wn 为特征系数（权重）, b 是截距, y'是预测值

损失函数
L(w, b) =[ 1/m * SUM(yi_pred - yi_real )^2 ] + [ a * SUM(|wj|)]
第一个[]: MSE(均方误差), 确保模型对训练数据的拟合能力、
第二个[]: L1正则化(惩罚项), a >=0 表示正则化强度
a = 0 时, 退化为普通线性回归
a 越大, 对大系数的惩罚越强, 越多系数被压缩至0 (特征被剔除)

a变化的通俗解释:
总损失 = MSE + 惩罚项[a * sum(|wj|)]

L1防止过拟合的原因
a越大, 惩罚项在总损失中的占比越高, 模型为了最小化总损失, 牺牲部分拟合能力, 让系数wj尽可能小, 甚至为0来降低惩罚项

L1过大欠拟合的原因
a过大, 惩罚项在总损失中的占比过高, 为了最小化总损失, 模型过度牺牲拟合能力, 让系数wj大多数为0, 但无法捕捉数据规律, 造成欠拟合
"""

"""
优点
自动特征选择: L1正则化将不重要的特征系数压缩至0, 直接实现降维, 简化模型(无需手动筛选特征)
缓解过拟合: 通过惩罚大系数, 避免模型过度拟合训练数据中的噪声数据, 提高泛化能力
可解释性强: 系数解(多数系数为0), 模型简洁, 仅剩的非零系数对应关键特征, 便于解释
适用高维数据: 特征是远大于样本数场景中, 能有效筛选核心特征

缺点
对高相关特征处理粗糙: 若多个特征相关, 会随机将其中一个系数保留为非0, 其他压缩至0, 而不是均摊权重
正则化参数a敏感: a的取值直接影响模型效果(太小易过拟合, 太大易欠拟合), 通过交叉验证调优
仅适用线性关系: 本质是线性模型, 无法捕捉非线性关系 
"""

"""
适用场景
高维数据降维
模型简洁性优先的场景, 便于理解落地 例如, 业务场景要求指标少但精准影响最终结果, 信用卡风控仅需3-5个关键指标
存在冗余特征: 数据中存在大量无关或弱相关特征, 需要剔除冗余信息
多重共线性场景: 特征间存在相关性, 但关注保留核心特征, 如文本分类中的词袋特征
"""

"""
应用案例
基因数据分析：从数万基因特征中，筛选出与疾病相关的关键基因
金融风控：从用户的收入、负债、征信记录等上百个特征中，筛选出影响 违约 的核心指标, 简化风控模型
文本分类：对高维词袋特征（如 10000 个词），自动保留与类别相关的关键词（如 “折扣”“促销” 与 “购买意愿” 相关）
医学诊断：患者的血压、血糖、血常规等数十项指标中，筛选出诊断某疾病的关键指标
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV
import matplotlib.pyplot as plt
import matplotlib as mpl
import warnings
mpl.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')


# 加载数据集
housing = fetch_california_housing()
X_true = housing.data  # 共8列特征
y = housing.target
# 构造数据(添加22个随机噪声特征，模拟冗余数据，共30个特征)
np.random.seed(42)
X_noise = np.random.randn(X_true.shape[0], 22)  # 随机噪声特征
X = np.hstack([X_true, X_noise])  # 合并, 共30个特征（8个有效+22个噪声）
feature_names = list(housing.feature_names) + [f'噪声特征{i}' for i in range(22)]

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)


# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 建立模型/参数最优化
"""
Lasso关键参数：
alpha：正则化强度（a越大，惩罚越强，系数越稀疏）
fit_intercept：是否拟合截距（默认True）
max_iter：迭代次数（LASSO通过坐标下降法求解，需足够迭代次数）
cv：交叉验证折数（LassoCV中使用）
"""

# LassoCV自动选择最优a-(交叉验证)
lasso_cv = LassoCV(
    alphas=np.logspace(-4,1,100),  # 候选a值（对数分布，覆盖多个数量级）
    cv=5,  # 5折交叉验证
    fit_intercept=True,
    max_iter=10000,  # 确保收敛
    random_state=42
)
lasso_cv.fit(X_train_s, y_train)

# 得到最优参数a
print(f"最优正则化a:\t{lasso_cv.alpha_:.6f}")

# 利用得到的最优a训练lasso模型
lasso = Lasso(
    alpha=lasso_cv.alpha_,
    fit_intercept=True,
    max_iter=10000,
    random_state=42
)
lasso.fit(X_train_s, y_train)

# 模型预测
y_pred = lasso.predict(X_test_s)

# 模型评估
mse = mean_squared_error(y_test, y_pred)
r_score = r2_score(y_test, y_pred)
print(f"测试集MSE:\t{mse}")
print(f"测试集R^2:\t{r_score}")

# 查看所有特征的系数
coef = lasso.coef_
# 统计非零系数的数量（被保留的特征）
non_zero_idx = np.where(coef != 0)[0]
non_zero_count = len(non_zero_idx)
print(f"\n总特征数：30 | 非零系数特征数（被保留）：{non_zero_count}")
print(f"被保留的特征：{[feature_names[i] for i in non_zero_idx]}")

# 绘制系数分布（突出非零系数）
plt.figure(figsize=(12, 6))
plt.bar(range(len(coef)), coef, color='lightblue')
# 标记非零系数
for i in non_zero_idx:
    plt.bar(i, coef[i], color='orange')  # 非零系数用橙色标记
plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
plt.xlabel('特征索引（0-29）')
plt.ylabel('系数值')
plt.title(f'LASSO回归系数分布（α={lasso_cv.alpha_:.6f}，非零系数={non_zero_count}）')
plt.xticks(range(0, 30, 2))  # 间隔2显示x轴刻度
plt.grid(alpha=0.3, axis='y')
plt.show()
