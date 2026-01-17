"""
层次聚类
构建层次化的簇结构(树状图)实现聚类

核心: 自底向上合并 或者 自顶向下分裂
凝聚式: 每个样本作为单独簇, 不断合并距离最近的簇, 直到所有样本合并为一个簇  或者 达到预设簇数
分裂式: 所有样本作为一个簇, 不断分裂距离最远的子簇, 直到每个样本为单独簇   或者  达到预设簇数
"""

"""
工作流程
1. 初始化: 每个样本为独立的簇 (n个样本-n个簇)
2. 计算距离矩阵: 计算所有簇(初始为样本)之间的距离(例如, 欧式距离)
3. 合并簇: 找到距离最近的两个簇, 合并为一个新簇
4. 更新距离矩阵: 根据新簇与其他簇的距离(最小距离等), 更新距离矩阵
5. 重复步骤3-4: 直到簇数达到预设值(如k) 或者 所有样本合并为一个簇
"""

"""
核心参数
样本间距离:
样本x = (x1, x2, ..., xm)
样本y = (y1, y2, ..., ym)
欧式距离: d(x, y) = sqrt[ sum(xi - yi) ^2 ]

簇间距离(决定如何度量两个簇的距离)
单linkage(最小距离): 两簇中最近样本对的距离
全linkage(最大距离): 两簇中最远样本对的距离
平均linkage(平均距离): 两簇中所有样本对的平均距离
ward linkage(方差最小化): 合并两簇后, 簇内总方差的增加量, 优先合并使总方差增加最小的簇
"""

"""
优点
无需预先严格指定簇数, 可通过树状图选择
生成的树状图可直观展示聚类层次关系
适用于非凸形状簇

缺点
计算复杂度高, 时间复杂度O(n^3), 不适合大数据集
一旦合并/分裂无法回溯, 对噪声和异常值敏感
对高维数据效果较差(需要先降维)
"""

"""
适用场景与应用
适用场景: 小样本数据集(样本数 < 1000)、需要层次化结构的场景, 低维数据

实际应用 
生物学: 基因序列聚类(构建进化树)
文本挖掘: 新闻主题层次聚类(科技-互联网-AI)
客户分群: 按消费能力和频率构建客户等级 (高价值-中价值-低价值)
"""

"""
案例数据计算
数据集: 4个2维样本, A(1,1), B(2,2), C(4,4), D(5,5)
目标簇数: 2簇

步骤1. C1 = {A}, C2 = {B}, C3 = {C}, C4 = {D}

步骤2. 计算距离矩阵-欧氏距离
d(A, B) = sqrt[(1-2)^2 + (1-2)^2] = sqrt(2) = 1.414
d(A, C) = 4.243 
d(A, D) = 5.656
d(B, C) = 2.828
d(B, D) = 4.243
d(C, D) = 1.414

距离矩阵
     A      B    C      D
 |---------------------------|
A|   0    1.414 4.243  5.656 |
-|---------------------------|
B|  1.414  0    2.828  4.243 |
-|---------------------------|
C|  4.243 2.828  0     1.414 |
-|---------------------------|
D|  5.656 4.243 1.414   0    |
-|---------------------------|

步骤3. 第一次合并
最小距离合并
d(A, B) = 1.414
d(C, D) = 1.414
任选一组合并, 合并A,B
新簇: C5 = {A, B}, 
此时剩余簇 C5, C3, C4

步骤4. 更新距离矩阵
单linkage: 新簇与其他簇的距离 = 两簇中距离最近的样本
d(C5, C3) = min( d(A, C), d(B, C) ) = d(B, C) = 2.828
d(C5, C4) = min( d(A, D), d(B, D) ) = d(B, D) = 4.243
d(C3, C4) = 1.414

距离矩阵
    C5     C3    C4
C5   0   2.828  4.243
C3 2.828   0    1.414
C4 4.243  1.414  0

步骤5. 第二次合并
C6 = {C3, C4} = {C, D}
此时剩余簇 C5, C6

步骤6. 更新距离矩阵
d(C5, C6) = min( d(A,C), d(B, C), d(A, D), d(B, D) ) = d(B, C) = 2.828

距离矩阵
     C5     C6
C5   0    2.828
C6 2.828    0

步骤7. 第三次合并
C = {C5, C6} = {A, B, C, D}

最终聚类结果: {A, B}, {C, D}

整个聚类的树状图如下
C1, C2, C3, C4
C5, C3, C4
C5, C6
C

A-B-C-D - (1类)
|
AB-C-D  - (3类)
|
AB-CD   - (2类)
|
ABCD    - (1类)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import pandas as pd
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 创建数据集 (4个样本, 每个样本两个特征)
X = np.array([
    [1, 1],  # A
    [2, 2],  # B
    [4, 4],  # C
    [5, 5]   # D
])

# 层次聚类模型
model = AgglomerativeClustering(
    n_clusters=2,         # n_clusters=2, 目标簇数为2
    # linkage='single',     # 簇间距离用单linkage (最小距离)
    # affinity='euclidean'  # 样本用欧式距离
)

# 聚类-聚类标签
labels = model.fit_predict(X)

# 打印聚类结果
print("样本聚类标签:", labels)  # 输出: [1 1 0 0], [A、B为一类, C、D为一类]
result = pd.DataFrame(X, columns=['x1', 'x2'])
result['标签'] = labels
print(result)

# 绘制树状图
# linkage函数用于计算层次聚类的合并顺序
Z = linkage(X, method='single', metric='euclidean')  # 与模型参数保持一致
plt.figure(figsize=(8, 6))
dendrogram(Z, labels=['A', 'B', 'C', 'D'], distance_sort='ascending')
plt.title('层次聚类树状图-单linkage')
plt.xlabel('样本')
plt.ylabel('距离')
plt.show()

