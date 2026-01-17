"""
BP神经网络-多层前馈神经网络
核心思想：
通过 前向传播 计算预测结果, 反向传播 优化参数 的迭代过程,
学习输入特征 与 输出类别 的非线性映射关系, 最终实现分类

核心逻辑
模拟人脑神经元的信号传递机制, 通过多层神经元 加权求和 + 激活函数 处理
将输入特征转化为输出类别, 再反向传播误差, 用梯度下降调整神经元间的连接权重, 最小化预测误差
"""

"""
工作流程
1. 网络初始化: 
定义网络结构(输入层、隐藏层、输出层的神经元数量), 随机初始化 各层权重(w) 和 偏置(b)
权重代表特征重要性、偏置调整输出基准

2. 前向传播
输入特征 -> 输入层 -> 隐藏层 -> 输出层 -> 预测值
每层神经元计算: 对输入特征加权求和(z = w1*x1+w2*x2+...+wn*xn+b)
每层神经元输出: 通过激活函数(如RelU)处理z, 得到神经元输出 a = f(z)
激活函数的作用: 引入非线性, 防止网络退化为线性模型, 使网络能学习复杂关系(如,年龄&收入共同对消费能力的影响)

3. 计算损失 
利用损失函数(交叉熵)计算输出层预测值与真实类别的差异, 损失值越小, 预测越准确

4. 反向传播
目的: 求误差梯度, 损失值从输出层反向传递到输入层
根据链式法则, 计算每个 权重的梯度 和 偏置的梯度
梯度为正, 说明增大参数会增加损失; 梯度为负, 说明增大参数会减少损失

5. 参数更新
目的: 更新 w、b ,减少损失值
根据梯度和学习率, 调整 权重和偏置
w_new = w_old - 学习率 * 梯度
b_new = b_old - 学习率 * 梯度

6. 迭代优化
重复步骤2-5, 直到损失值收敛 或 达到最大迭代次数, 得到最优参数
"""

"""
核心参数
学习率
作用: 控制参数更新的幅度(步长), 梯度下降核心参数
常用值: 0.001, 0.01, 0.1 可根据数据调整
学习率过大, 参数震荡, 难以收敛最优值
学习率过小, 参数更新慢, 训练时间长, 可能陷入局部最优

-------
激活函数(隐藏层的激活函数 和 输出层的激活函数 通常不一样)
作用: 给神经元引入非线性, 网络拟合非线性关系, 常用激活函数如下,

ReLU: f(x) = max(0, x)
优点: 计算快, 解决 梯度消失问题/深层网络中梯度不衰减, 适合隐藏层
缺点: 部分神经元可能 死亡 (输出恒为0)

Sigmoid: f(x) = 1 / 1 + e^-x
优点: 输出范围0-1, 适合二分类输出层, 可表示概率
缺点: 梯度易消失, 深层网络中梯度接近0
  
Tanh: 双曲正切 f(x) = (e^x - e^-x) / (e^x + e^-x)
优点: 输出范围 -1~1, 比Sigmoid更对称, 适合隐藏层

关键规则
隐藏层: 优先用RelU/变体, 
目的: 提取非线性特征, 避免梯度消失/爆炸/计算高效

输出层: 多分类用Softmax, 二分类用Sigmoid, 回归用线性激活-无激活函数
目的: 输出格式匹配任务, 便于计算损失
------

交叉熵/损失函数
作用: 衡量分类任务中, 预测概率分布 与真实分布的差异
特点: 多错误预测的惩罚明显, 适合分类任务

二分类交叉熵
L(y, y') = -[y . log(y') + (1-y) log (1-y') ]
y = 1 时, L(y, y') = -log(y'), 
y' 越接近于 1, log(y') 越接近0, 损失越小 -> 预测为类别1的损失 

y = 0 时, L(y, y') = -log(1-y')
y' 越接近于 0, 损失越小, 预测错误的损失   -> 预测为类别0的损失

多分类交叉熵
L(y, y') = - SUM(yi * log(yi'))
yi: 独热编码, 只有1个位置为1, 其余为0
损失简化为 -log(yc') (c代表真实类别)

如, 真实类别为2, 则 y2=1 , 损失为 -log(y2')
解释: 真实类别2 对应的预测概率越接近于1, 损失越小
"""

"""
优点
非线性拟合能力强: 多层结构、激活函数学习特征间复杂的非线性关系
泛化能力较好: 数据充足、参数合理, 适用图像、文本、数值等复杂分类任务
灵活性高: 隐藏层结构可定义、激活函数适配不同场景

缺点
易过拟合: 复杂网络/多层神经元 会死记训练数据, 可能导致测试集表现不佳
训练速度慢: 深层网络参数多, 反向传播计算量大
可解释性差: 权重w 和 偏置b 的物理意义不明确, 无法直观解释为什么被分到某一类
对特征尺度敏感: 输入特征必须标准化, 否则尺度大的特征会主导权重更新
"""

"""
适用场景&实际应用
非线性强的分类任务: 客户流失预测(多特征交互影响)
高维数据: 图像识别、文本分类
数据量适中: 数据量过小易过拟合, 过大需要依赖优化器/Adam 或者简化网络结构
实际应用: 图像识别-分类身份, 文本分类-邮件分类|情感分析情绪正面/负面, 医疗诊断-预测疾病类型, 故障诊断-分类故障类型
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集
data = load_breast_cancer()
X = data.data
y = data.target
print(f"样本数:\t{X.shape[0]}\t特征数据:\t{X.shape[1]}")
print(f"良性样本数:\t{sum(y)}\t恶性样本数:\t{len(y)-sum(y)}")

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, stratify=y, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# BP神经网络模型-模型参数/隐藏层激活函数可自定义设置, 输出层激活函数模型自动决定
mlp = MLPClassifier(
    hidden_layer_sizes=(64,32),  # 隐藏层结构: 第1层64神经元, 第2层32神经元 (平衡拟合与复杂度)
    activation='relu',           # 激活函数: ReLU (解决梯度消失, 适合隐藏层)
    solver='adam',               # 优化器: adam (自适应学习率, 适合中等数据集)
    learning_rate_init=0.001,    # 初始学习率: 0.001 默认值, 平衡收敛速度和稳定性
    max_iter=300,                # 最大迭代次数: 300, 确保损失收敛
    alpha=0.001,                 # L2正则化系数: 0.001, 轻微惩罚大权重, 防止过拟合
    early_stopping=True,         # 早停, 若验证集损失不在下降, 提取停止, 防止过拟合
    validation_fraction=0.1,     # 从训练集中划分10%作为验证集, 配合早停
    random_state=42              # 随机种子, 保证结果可复现
)

# 训练模型-训练集(前向传播+反向迭代)
mlp.fit(X_train_s, y_train)

# 模型预测评估-测试集
y_pred = mlp.predict(X_test_s)

accuracy_score = accuracy_score(y_test, y_pred)
classification_report = classification_report(y_test, y_pred, target_names=['恶性', '良性'])
print(f"准确率:{accuracy_score:.2%}")
print(f"分类报告:\n{classification_report}")

# 混淆矩阵可视化
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['恶性', '良性'],
            yticklabels=['恶性', '良性'])
plt.title('混淆矩阵')
plt.show()

# 可视化损失
plt.figure(figsize=(8, 4))
plt.plot(mlp.loss_curve_, label='训练损失')  # mlp.loss_curve_记录每次迭代的损失
plt.xlabel('迭代次数')
plt.ylabel('交叉熵损失')
plt.title('BP神经网络训练损失变化（损失逐渐下降说明收敛）')
plt.grid()
plt.legend()
plt.show()
