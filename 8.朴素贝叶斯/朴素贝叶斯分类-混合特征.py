"""
朴素贝叶斯
核心思想-概率推理
概率判断类别：
对于一个新样本，计算它属于每一个类别的概率(后验概率)
选择概率高的类别作为预测结果

关键假设：
假设所有样本特征之间相互独立(每一个特征的取值不影响其他特征)
该假设目的: 简化计算过程, 让模型快速处理数据
"""

"""
核心公式
X样本特征集合 X = (x1, x2, xn)
y可能出现类别 C = (C1是, C2否, ...)
预测类别 y = 后验概率最大的类 = arg maxC

后验概率
后验概率-C1 = P(C1) * P(x1 | C1) * P(x2 | C1) * ... * P(xn | C1)
后验概率-C2 = P(C2) * P(x1 | C2) * P(x2 | C2) * ... * P(xn | C2)
...
后验概率-C. = P(C.) * P(x1 | C.) * P(x2 | C.) * ... * P(xn | C.)
arg_maxC [ P(C) * P(x1 | C) * P(x2 | C) * .. * P(xn | C)]

先验概率
P(C): 先验概率, 类别C出现的比例
例如, 违约样本占总样本的30%, 则P(违约) = 0.3

-似然度
P(xi | C): 似然度, 在类别C中, 特征 x1 出现的概率
例如, 违约样本中 月收入 < 3000 的比例为60%, 则P(月收入<3000|违约) = 0.6
"""

"""
关键参数

纯离散特征-分类朴素贝叶斯(CategoricalNB)
似然度计算: 频率计算 = 类别C的特征值在总样本中出现的次数 / 类别C总样本
核心参数: alpha(拉普拉斯平滑): 避免某特征在类别中为出现导致概率为0, 默认1.0, 值越大, 平滑越强.

连续特征&混合特征-高斯朴素贝叶斯(GaussianNB)
似然度计算: 假设模型服从正态分布, 用类别内的均值、方差计算概率
核心参数: 无需手动调参, 模型通过训练数据自动学习均值和方差

alpha-拉普拉斯平滑
定义: 在特征取值的频数统计假如常数, 在分母中加入该特征所有取值数量
确保即使某个特征取值未出现, 也能得到一个非零的概率估计

无拉普拉斯平滑: P(x = v | C) = k / N
有拉普拉斯平滑: P(x = v | C) = k + a / N + a * m 
N: 总体样本 C 类别的样本数
k: C 类别样本数据中 x = v 的样本数
m: x 特征的所有取值(即特征x中有m个类别)
a: 平滑参数
"""

"""
优点
计算简单: 仅需统计频率、概率, 可快速求解
速度快: 训练和预测时间短, 适合大规模数据
小样本友好: 少量数据即可训练, 适合特征多, 样本少的场景

缺点
特征独立性假设过严: 实际业务场景中, 各类特征可能相关. 如, 收入和职业相关 
无法捕捉特征组合效应: 如 高收入+已婚 对违约的特殊影响

适用场景与实际应用
离散特征为主：客户违约预测（婚姻状况、职业等）、疾病筛查（症状有无、病史等）。
连续特征为主：医疗风险预测（血压、血糖等指标）、用户消费能力预测（收入、年龄等）。
混合特征：信贷评估（收入（连续）+ 职业（离散））、购房意向预测（年龄（连续）+ 教育程度（离散））。
实际应用：垃圾邮件过滤（关键词是否出现（离散）+ 邮件长度（连续））、新闻分类（主题词频（离散）+ 文章字数（连续））
"""

"""
手动计算案例
10个样本 - 两个特征
性别-x1    周末习惯-x2   是否喜欢户外活动-y
(男/女)    (宅家/外出)    (喜欢/不喜欢)

1. 计算喜欢与不喜欢 
 P(喜欢)、
 P(不喜欢)
 
2. 性别特征 
 P(男 | 喜欢)、P(女 | 喜欢)、
 P(男 | 不喜欢)、P(女 | 不喜欢)
 
3. 周末习惯 
 P(宅家 | 喜欢)、P(外出 | 喜欢)
 P(宅家 | 不喜欢)、P(外出 | 不喜欢)

4. 后验概率公式
   后验概率 = P(类别) * P(性别 | 类别) * P(周末习惯 | 类别)
  
新样本数据如下
性别 = 男, 周末习惯 = 外出, 预测是否喜欢户外活动?

P1 = P(喜欢)后验概率 = P(喜欢) * P(男 | 喜欢) * P(外出 | 喜欢)
P2 = P(不喜欢)后验概率 = P(不喜欢) * P(男 | 不喜欢) * P(外出 | 不喜欢)

P1 > P2, 则 预测 喜欢
P1 < P2, 则 预测 不喜欢
"""

"""
纯连续特征的朴素贝叶斯（高斯朴素贝叶斯）核心步骤：
计算每个类别的先验概率
计算每个类别下特征的均值和方差（描述正态分布）
用正态分布估计新样本的似然度（特征离均值越近，似然度越高）
比较后验概率，选择概率最高的类别

假设有两个特征x1连续, x2连续, y-两个类别(通过,未通过)
P(通过)、P(未通过)
(1)筛选 x1中  通过  的数据 x1-通过  ========> 计算该数据的均值与方差
(2)筛选 x1中 未通过 的数据 x1-未通过 ========> 计算该数据的均值与方差
(3)筛选 x2中  通过  的数据 x2-通过  ========> 计算该数据的均值与方差
(4)筛选 x2中 未通过 的数据 x2-未通过 ========> 计算该数据的均值与方差

计算新样本的的似然度, 公式
似然度是 在某个类别下，特征取该值的概率, 正态分布的概率密度函数为：
P(x|均值, 方差) = 1/sqrt(2*Π * 方差的平方) * exp( -(x-均值)^2 / 2*方差的平方)

新样本 x1_new , x2_new (差值越小似然度越高,P值越大)
x1_new 比较(1),(2)的均值之间的距离，x1_new的值 与 (1)/(2)的均值之差, 比较特征x1 通过/未通过的似然度大小 =》 P(x1|通过), P(x1|不通过)
x2_new 比较(3),(4)的均值之间的距离，x2_new的值 与 (3)/(4)的均值之差, 比较特征x2 通过/未通过的似然度大小 =》 P(x2|通过), P(x2|不通过)

后验概率 = P(类别) * P(特征1|类别) * P(特征2|类别)
P1 = P(通过) * P(x1 | 通过) * P(x2 | 通过)
P2 = P(不通过) * P(x1 | 不通过) * P(x2 | 不通过)

"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB  # 高斯朴素贝叶斯-纯连续特征/混合特征
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False
warnings.filterwarnings('ignore')

# 构造数据集
np.random.seed(42)
n_samples = 1000

X = pd.DataFrame({
    '年龄': np.random.randint(20, 61, n_samples),  # 连续特征
    '月收入': np.random.uniform(3000, 30000, n_samples),  # 连续特征
    '婚姻状况': np.random.randint(1, 4, n_samples),  # 离散特征 (1-3)
    '工作年限': np.random.randint(1, 5, n_samples),  # 多类别离散 (1-4)
})
y = pd.DataFrame({
    '购车意向': np.where((X['月收入'] > 15000) | (X['工作年限'] >= 3), '有意向', '无意向')
})

# 数据集划分
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, stratify=y, random_state=42)

# 数据标准化(只针对连续特征)
scaler = StandardScaler()
continuous_cols = ['年龄', '月收入']
X_train[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
X_test[continuous_cols] = scaler.transform(X_test[continuous_cols])

# 模型建立-模型参数/训练集
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# 模型评估预测-测试集
y_pred = gnb.predict(X_test)

accuracy_score = accuracy_score(y_test, y_pred)
classification_report = classification_report(y_test, y_pred)
print(f"准确率: {accuracy_score:.2%}")
print(f"分类报告:\n{classification_report}")

# 混淆矩阵可视化
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['无意向', '有意向'], yticklabels=['无意向','有意向'])
plt.title('混合特征: 构成意向预测混淆矩阵')
plt.show()
