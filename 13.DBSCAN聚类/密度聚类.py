"""
密度聚类
核心思想
基于数据点的密度划分簇,
认为簇由足够密集的样本 组成的连续区域, 而簇之间被低密度区域噪声分隔

无需预先指定簇数
能自动识别噪声点(即不属于任何簇的样本)
可发现任意形状的簇(环形/不规则形), 突破K-means仅能识别凸簇的限制

核心概念
E-邻域: 以样本x为中心, 半径为E的区域 (距离度量常用欧氏距离)
核心对象: 若样本x的 E-邻域 内至少包含 MinPts 个样本(包括自身), 则x为核心对象
密度直达: 若样本y在核心对象x的E-邻域内, 则y由x密度直达
密度可达: 若存在样本链 x1->x2->...->xn, 每个xi+1由xi密度直达, 则xn由x1密度可达
密度相连: 若存在核心对象x, 使得 xi 和 xj 都由x密度可达, 则 xi 与 xj 密度相连
簇: 由所有相互密度相连的样本组成的最大集合
噪声点: 既不是核心对象, 也不由任何核心对象密度可达的样本
"""

"""
工作流程
1. 初始化参数: 设定E(邻域半径) 和 MinPts(核心对象的最小样本数)
2. 计算E-邻域: 对每个样本, 计算其E-邻域内的所有样本
3. 识别核心对象: 筛选出E-邻域内样本数>= MinPts 的核心对象
4. 构建簇: 从核心对象出发, 递归找到所有密度可达的样本, 形成一个簇
5. 处理剩余样本: 重复步骤4, 直到所有核心对象都被分配到簇
6. 标记噪声: 未被任何簇包含的样本标记为噪声点
"""

"""
核心公式
距离公式
样本x = (x1, x2, ..., xm)
样本y = (y1, y2, ..., ym)
样本x与y的欧氏距离: d(x, y) = sqrt[(xi - yi)^2]
"""

"""
优点
无需预设簇数, 自动识别噪声
可发现任意形状的簇
对异常值不敏感(自动标记为噪声)

缺点
对参数邻域, MinPts敏感, 需要调优
高维数据中, 距离度量失效(需要先降维, 如PCA)
计算复杂度高, 时间复杂度O(n^2), 不适合超大数据集
"""

"""
场景应用
适用场景: 低维数据, 含噪声的数据集, 需要发现非凸簇的场景

实际应用
异常检测: 信用卡欺诈识别(欺诈交易为噪声点)、 网络攻击检测
空间数据聚类: 城市交通流量热点分析(高密度区域为拥堵点), 地理位置聚类(餐厅分布)
图像分割: 根据像素密度划分图像区域(如前景与背景)
文本聚类: 根据词频密度划分主题(新闻分类)
"""

"""
手动计算案例
6个二维样本
A(0, 0) B(0, 1) C(1,0) D(2,2) E(2,3) F(5,5)
参数设定: 邻域=1.5, MinPts=3

步骤1. 计算每个样本的邻域 及 样本数

计算 A 与 A B C D E F 之间的距离
d(A, A) = 0
d(A, B) = 1
d(A, C) = 1 
d(A, D) = 2sqrt(2)
d(A, E) = sqrt(13) 
d(A, F) = 5sqrt(2)
其中A, B, C 满足在邻域内,即小于1.5, 且 样本数 = 3 >= MinPts
由此判断 A 为核心对象

B: 邻域内样本为 A, B, C -> 样本数 = 3 >= MinPts -> 核心对象
C: 邻域内样本为 A, B, C -> 样本数 = 3 >= MinPts -> 核心对象
D: 邻域内样本为 D, E    -> 样本数 = 2 <  MinPts -> 非核心对象
E: 邻域内样本为 D, E    -> 样本数 = 2 <  MinPts -> 非核心对象
F: 邻域内样本为 F       -> 样本数 = 1 <  MinPts -> 非核心对象

步骤2. 识别核心对象与密度关系
核心对象: A B C - BA, CA, AB, CB
B 在 A 的邻域内, B 由 A 密度直达
C 在 A 的领域内, C 由 A 密度直达
A 在 B 的领域内, A 由 B 密度直达
C 在 B 的领域内, C 由 B 密度直达
A、B、C 相互密度直达 ->  密度相连

步骤3. 构建簇
从核心对象A出发, 所有密度可达的样本为A, B, C -> 形成簇 {A, B, C}

步骤4. 处理剩余样本
D(2,2) 和 E(2,3): 非核心对象, 且不由任何核心对象 密度可达(即与A、B、C的距离均 >= 1.5) -> 噪声点
F(5, 5): 非核心对象, 且与其他样本距离均 >= 1.5 -> 噪声点

步骤5. 最终结果
簇1 = {A, B, C}
噪声点: D、E、F
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建数据集(6个二维样本)
X = np.array([
    [0, 0],  # A
    [0, 1],  # B
    [1, 0],  # C
    [2, 2],  # D
    [2, 3],  # E
    [5, 5],  # F
])

# DBSCAN模型
model = DBSCAN(
    eps=1.5,            # 邻域半径
    min_samples=3,      # 核心对象最小样本数
    metric='euclidean'  # 使用欧式距离
)

# 训练模型获取结果
labels = model.fit_predict(X)  # 标签: -1表示噪声点, 其他数字表示簇编号

# 打印结果
print("样本聚类标签", labels)
print("簇的数量", len(set(labels)) - (1 if -1 in labels else 0))  # 排除噪声点
print("噪声点的数量", list(labels).count(-1))

result = pd.DataFrame(X, columns=['x1', 'x2'])
result['标签'] = labels
print(result)

# -----------------------------------------------------------------
# 可视化聚类结果
plt.figure(figsize=(8, 6))
# 绘制簇（不同颜色）
unique_labels = set(labels)
colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]

for label, color in zip(unique_labels, colors):
    if label == -1:
        # 噪声点：黑色
        plt.scatter(X[labels == label, 0], X[labels == label, 1], c='k', marker='x', label='噪声点')
    else:
        # 簇：对应颜色
        plt.scatter(X[labels == label, 0], X[labels == label, 1], c=[color], label=f'簇{label+1}')

# 添加样本标签（A、B、C、D、E、F）
for i, (x, y) in enumerate(X):
    plt.text(x+0.1, y, chr(65+i))  # 65是ASCII码的'A'

plt.title('DBSCAN聚类结果（ε=1.5，MinPts=3）')
plt.xlabel('x1')
plt.ylabel('x2')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()