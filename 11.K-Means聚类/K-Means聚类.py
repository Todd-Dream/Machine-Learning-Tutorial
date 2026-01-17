"""
K-means聚类核心思想
无监督学习 的聚类算法
核心思想：将数据集自动划分为 K 个簇(Cluster), 使得
*簇内相似度高: 同一簇内的样本点尽可能接近 (簇内样本距离近)
*簇间相似度低: 不同簇中的样本点尽可能远离 (簇间样本距离远)

K-means聚类的实现过程:
1. 随机选择 K 个样本作为初始 质心 (簇的中心)
2. 计算每个样本到 质心 的距离, 将样本分配到 最近的质心 所在簇
3. 计算每个簇的质心 (簇内所有样本均值)
4. 重复步骤2-3, 直到质心位置不再显著变化(收敛) 或 达到最大迭代次数
"""

"""
核心参数

欧式距离
样本点 xi = (xi1, xi2, xi3, ... , xin)
质心  uj = (uj1, uj2, uj3, ... , ujn)
xi 与 uj 的欧式距离
d(xi, uj) = sqrt( sum(xik - ujk)^2 )

xi = (x1, x2, x3)
ui = (ui, u2, u3)
d(xi, ui) = [(x1-u1)^2 + (x2-u2)^2 + (x3-u3)^2]^1/2

目的: 计算两个id之间的距离
1, 2 - 代表id为 x 的列特征 x1, x2
4, 5 - 代表id为 y 的列特征 y1, y2
x = (1, 2)
y = (4, 5)
d(x,y) = [(1-4)^2 + (2-5)^2]^1/2

质心更新公式
第 j 个簇 Cj 包含 m 个样本, 新质心为簇内所有样本的均值
uj = 1/m SUM(x), 其中 x 属于Cj, 即 x 属于第 j 个簇

目标函数
平方误差和SSE: 衡量聚类效果的指标, 值越小表示簇内样本越集中
SSE = SUM(SUM d(x, uj)^2 )
d(x,μj)是样本x与质心μj的欧氏距离
d(x,μj)^2是欧氏距离的平方-避免开方运算，简化计算，且与距离趋势一致
内层求和 ∑ x∈Cj 表示对第 j 个簇内所有样本的距离平方求和
外层求和 ∑ j=1-K 表示对所有 K 个簇的距离平方和再求和

轮廓系数
ai: 样本点 i 到同簇内其他样本的平均距离(簇内紧密度) 越小越好
bi: 样本点 i 到最近其他簇的所有样本的平均距离(簇间分离度) 越大越好
单个样本i轮廓系数: si = b(i) - a(i) / max{ai, bi}
所有样本集轮廓系数: si_all = 1/n * sum(si), n 代表样本个数
轮廓系数范围: [-1, 1],
si=1, 样本点与同簇内其他样本点距离较远, 聚类效果较好  -> bi大, ai小
si=0, 样本点可能位于两个簇的边界, 聚类效果一般 -> ai = bi
si<0, 样本点被错误归类到某个簇, 聚类效果较差 -> bi小 ai大
"""

"""
优点
简单高效: 时间复杂度O(nkt), n-样本数, k-簇数, t-迭代次数, 适合大数据集
易于实现: 逻辑直观, 无需复杂数学推导
聚类效果稳定: 在凸形分布的数据集上表现好(球形/椭圆形)

缺点
需提前指定K值: K选择影响结果, 无通用方法缺点最优值, 人工经验/肘部法
对初始质心敏感: 不同初始质心可能导致不同聚类结果
对异常值敏感: 异常值会显著拉偏质心(预处理去除异常值)
不适应非凸簇: 对不规则形状(环形, 条形)的簇聚类效果差
只能处理数值型特征: 将类别特征编码为数值(独热编码)
"""

"""
适用场景
数据呈现凸形分布: 用户消费数据(高/中/低 消费簇)、图像像素颜色分布
需快速聚类: 大数据场景(百万级样本), 要求算法高效
探索性分析: 聚类发现潜在分组

实际应用
客户分群: 购买频率、消费金额、浏览时长 -> 客户分为高价值、潜力、低价值群体
图像分割: 像素RGB颜色值聚类 -> 分割前景与背景(人脸识别 分离人脸 和 背景)
异常检测: 聚类后, 远离所有簇质心的样本视为异常 (信用卡欺诈交易检测)
文本聚类: 将新闻按关键词向量聚类, 划分成政治、体育、娱乐等主题
"""

"""
计算示例数据
二维样本 -> 两列特征
6个样本点 -> A, B, C, D, E, F

ID 特征1 特征2
A  1     1
B  1     2
C  2     1
D  5     5
E  5     6
F  6     5

目标: 聚成两个簇即 K=2
随机初始化质心, K=2
随机选取两个样本点作为质心
u1 = A(1,1)
u2 = D(5,5)

计算每个样本点到u1, u2 的距离
d(A, u1) = sqrt( (1-1)^2 + (1-1)^2 ) = 0    -> u1
d(A, u2) = sqrt( (1-5)^2 + (1-5)^2 ) = 5.66  

d(B, u1) = sqrt( (1-1)^2 + (2-1)^2 ) = 1    -> u1
d(B, u2) = sqrt( (1-5)^2 + (2-5)^2 ) = 5

d(C, u1) = sqrt( (2-1)^2 + (1-1)^2 ) = 1    -> u1
d(C, u2) = sqrt( (2-5)^2 + (1-5)^2 ) = 5

d(D, u1) = sqrt( (5-1)^2 + (5-1)^2 ) = 5.66
d(D, u2) = sqrt( (5-5)^2 + (5-5)^2 ) = 0    -> u2

d(E, u1) = sqrt( (5-1)^2 + (6-1)^2 ) = 6.40
d(E, u2) = sqrt( (5-5)^2 + (6-5)^2 ) = 1    -> u2

d(F, u1) = sqrt( (6-1)^2 + (5-1)^2 ) = 6.40
d(F, u2) = sqrt( (6-5)^2 + (5-5)^2 ) = 1    -> u2

u1簇 = (A, B, C) -> u1' = (1+1+2/3, 1+2+1/3) = (1.33, 1.33)  
u2簇 = (D, E, F) -> u2' = (5+5+6/3, 5+6+5/3) = (5.33, 5.33)

备注:质心更新
u1'(列特征1, 列特征2) - u2' 同理求解
列特征1 = A_列特征1 + B_列特征1 + C_列特征1
列特征2 = A_列特征2 + B_列特征2 + C_列特征2

再次计算每个样本点到 u1', u2'的距离
...
...
u1簇 = (A, B, C)
u2簇 = (D, E, F)

last_result: A、B、C属于1类, D、E、F属于1类
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, accuracy_score
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 创建模拟数据
# 生成3个簇的随机数据, 样本数500, 特征数2
X, y_true = make_blobs(
    n_samples=500,    # 样本数
    centers=3,        # 真实簇数, 用于模拟, 实际未知
    cluster_std=0.6,  # 簇内标准差(控制簇的紧凑程度)
    random_state=42
)

# 特征含义:X[:,0]=消费频率(年/次), X[:,]=年均消费额(万元)
print(f"数据形状:{X.shape}")  # 500个样本, 两个特征

# 训练K-means模型(K=3)
kmeans = KMeans(
    n_clusters=3,      # 簇数K=3, 业务经验/肘部法确定
    init='k-means++',  # 质心初始化方法, 避免初始值过近
    n_init=10,         # 多次初始化(10次), 取SSE最小结果
    max_iter=300,      # 最大迭代次数
    random_state=42    # 随机种子, 保证结果可复现
)

# 拟合模型
y_pred = kmeans.fit_predict(X)  # y_pred为每个样本的簇标签(0,1,2)

# 模型评估(无监督模型评估指标)
SSE = kmeans.inertia_  # SSE (平方误差和): 值越小, 簇内越集中
print(f"聚类SSE:{SSE:.2f}")

silhouette_avg = silhouette_score(X, y_pred)  # 轮廓系数(-1~1): 越接近于1, 聚类效果越好(簇内近, 簇间远)
print(f"轮廓系数:{silhouette_avg:.4f}")

# 可视化聚类结果
plt.figure(figsize=(10, 8))
#  绘制样本点
plt.scatter(X[:,0], X[:,1], c=y_pred, s=50, cmap='viridis', alpha=0.7, label='样本点')

# 绘制质心
centers = kmeans.cluster_centers_  # 质心坐标
plt.scatter(centers[:,0], centers[:,1], c='red', s=200, alpha=0.9, marker='*', label='质心')
plt.xlabel('消费频率（次/年）')
plt.ylabel('年均消费额（万元）')
plt.title('K-means聚类结果（K=3）')
plt.legend()
plt.show()

result = pd.DataFrame(X, columns=['x1', 'x2'])
result['预测标签'] = y_pred
print(result)