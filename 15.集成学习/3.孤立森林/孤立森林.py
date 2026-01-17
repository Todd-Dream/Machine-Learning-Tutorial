"""
孤立森林
无监督学习 异常检测 集成学习 Bagging 算法
核心: 针对异常点易被孤立的特性, 通过集成多棵树随机构建的孤立树,以路径长度衡量样本的异常程度

核心思想
异常点的本质:
在特征空间中, 异常点数量少、分布稀疏且离群, 能被随机划分快速孤立
正常点分布密集, 需要更多划分步骤才能孤立

核心手段:
随机采样构建多棵孤立树, 每棵树通过随机选择特征、随机选择分裂值 划分数据
异常点在孤立树中的平均路径长度远短于正常点, 以此量化异常程度

无监督特性：
无需标注 异常/正常 标签, 仅通过数据分布的稀疏性识别异常
"""

"""
孤立森林 - Bagging方法
并行集成: 多棵iTree独立构建, 无依赖关系, 可并行训练
随机采样: 每棵iTree基于原始数据无放回随机子集构建, 降低过拟合
随机子空间: 每棵iTree分裂时随机选择特征子集, 提升基学习器的多样性
聚合结果: 最终异常分数由所有的iTree的路径长度聚合得到, 而非单棵树的结果
"""

"""
工作流程
训练集: X = {x1, x2, ..., xN}, xi 属于 R^d, d维特征, 无标签
孤立树iTree: 单棵用户孤立样本的二叉树, 内部节点为 特征+分裂值, 叶节点为单个样本
路径长度h(x): 样本x 从 iTree根节点 到 叶节点 的路径步数
异常分数s(x): 0~1之间的数值, 越接近1越可能时异常点, 越接近0越可能是正常点

运行步骤
1. 随机采样构建iTree单棵
   1) 从原始数据中无放回采样n个样本, 作为当前iTree的根节点
   2) 随机选择一个特征q, q属于1~d, 随机选择该特征的分裂值p(p 在 特征q 的最小值与最大值之间)
   3) 按p将根节点样本划分为左右子节点, xq < p 的样本到左节点, xq >= p 的样本到右节点
   4) 递归执行步骤2~3,直到满足以下条件停止:
      叶节点仅含有1个样本(无法在划分)
      树的深度达到最大值(max_depth)
   5) 完成单颗iTree的构建

2. 构建孤立森林(多棵iTree)
重复步骤1, 构建T棵独立的iTree, 形成孤立森林

3. 计算样本的平均路径长度
对每个样本x, 遍历所有iTree, 计算其在每颗iTree中的路径长度hi(x),取平均值
   E(hx) = 1/T * sum(hi(x)), i 属于1~T

4. 计算异常分数
正常样本的期望路径长度 c(n) 归一化, 得到最终异常分数
    s(x, n) = 2^( -E(hx) / c(n) )
c(n)是样本数为n的二叉搜索树的平均路径长度(修正因子),
    c(n) = 2*H(n-1) - 2*(n-1)/n
H(k)为第k个调和数, H(k) = ln(k) + 0.5772156649(欧拉常数)

异常分数解读
s(x)=1.0, 路径长度极短, 样本是异常点
s(x)=0.0, 路径长度极长, 样本是正常点
s(x)=0.5, 无法区分, 样本可能处于正常/异常的边界
"""

"""
优点
高效: 时间复杂度为O(T * n * log n) (T=树数, n=采样数), 线性时间复杂度, 适合百万级别样本的高维数据
无监督: 无需标注异常标签, 解决无标签场景(金融风控)的异常检测
低内存占用: 随机采样构建iTree, 无需存储全量数据, 适合内存受限的场景
无需距离/密度计算: 无需计算样本间的距离, 高维效果更优
可解释性强: 可以通过特征重要性(分裂次数)分析异常的核心驱动特征

缺点
对局部异常不敏感: 仅能识别全局稀疏的异常点, 对正常簇中的局部小异常效果差
对极不平衡数据效果差: 异常占比 < 0.1%时, 采样难以覆盖异常点, 导致漏检
对离散特征不友好: 仅适配连续特征, 离散特征需要先编码(One-Hot) 或数值化
对噪声敏感: 数据中的噪声点会被误判为异常, 需要先做数据清洗
无法处理类别不平衡的特征: 特征取值分布极不均匀, 分裂时易失效
"""

"""
适用场景
无标签异常检测: 核心适配场景, 尤其适合高维、大数据量的无标签数据
全局异常识别: 识别特征空间中整体稀疏的异常点(而非局部)
实时性要求高的场景: 模型训练和推理速度快, 可适配毫秒级实时检测

实际应用
金融风控: 交易金额/频次异常/设备、IP集群、操作路径异常
网络安全: DDos攻击/异常登录/端口访问频率异常
工业质检: 传感器数据偏离正常范围
电商零售: 刷单/异常下单/虚假交易/下单频次/金额异常/账号关联异常
运维监控: 指标偏离正常波动范围/接口调用频率异常
"""

"""
计算案例
ID  x1  x2  样本类型
1   1   2    正常
2   1   3    正常
3   2   2    正常
4   2   3    正常
5   10  10   异常

构造步骤
根节点: [ID1, ID2, ID3, ID4, ID5]

                                                 1,2,3,4,5
                                                     |
                                           特征x1, 范围1~10,分裂值5.5
                                           |                     |    
                                        1,2,3,4                  5
                                           |
                                    特征x2, 范围2~3, 分裂值2.5
                                    |                      |  
                                   1,3                    2,4
                                    |                      |
                         特征x1, 范围1~2, 分裂值1.5  特征x1, 范围1~2, 分裂值1.5
                         |                     |  |                     |
                         1                     3  2                     4 
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report, precision_recall_curve
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 模拟金融风控数据
np.random.seed(42)

# 正常样本
normal_samples, _ = make_blobs(
    n_samples=5000,                              # 样本个数:5000
    n_features=4,                                # 特征个数(领券次数, 交易金额偏离度, 操作频次, 关联用户数)
    centers=[[5, 0.5, 20, 1], [8, 0.8, 25, 2]],  # 正常簇中心
    cluster_std=[1.0, 2.0],
    random_state=42
)

# 异常样本, 模拟薅羊毛/欺诈行为(高频领券, 高金额偏离)
anomaly_samples = np.random.uniform(
    low=[15, 2.0, 50, 5],      # 异常特范围, 领券次数>=15, 金额偏离>=2.0
    high=[30, 5.0, 80, 10],
    size=(250, 4)
)

# 合并数据
X = np.vstack([normal_samples, anomaly_samples])
# 手动生成标签: 0-正常, 1-异常, 用于验证
y = np.hstack([np.zeros(5000), np.ones(250)])

# 特征命名(金融风控场景)
feature_names = ['coupon_count_5min', 'amount_deviation', 'operate_freq', 'related_user_num']
df = pd.DataFrame(X, columns=feature_names)
df['true_label'] = y  # y 表示真实标签, 仅验证时使用
print(f"数据集形状:{X.shape}, 异常值占比:{len(anomaly_samples)/len(X):.2%}")

# 初始化模型参数
is_forest = IsolationForest(
   n_estimators=100,      # 100 棵iTree, 平衡效果与速度
   max_samples='auto',    # 每棵iTree采样256个样本(默认)
   contamination='auto',  # 实际业务异常比例未知, 用auto
   max_features=1.0,      # 分裂时使用所有的4个特征
   bootstrap=False,       # 无放回采样
   n_jobs=-1,             # 所有CPU核心并行训练
   random_state=42,       # 固定随机种子, 结果可复现
   verbose=0              # 不输出训练日志
)

# 模拟拟合
is_forest.fit(X)

# 模型推理, 计算异常分数和标签
raw_score = is_forest.decision_function(X)  # 分数
pred_label = is_forest.predict(X)           # 标签 -1 => 负数表示异常

# 转换异常分数(0~1)
raw_score = 0.5 - raw_score
# 转换预测标签 -1=异常, 1=正常 转换 0 = 正常, 1 = 异常
pred_label = np.where(pred_label==-1, 1, 0)

# 结果合并
df['raw_score'] = raw_score
df['pred_label'] = pred_label

# 模型评估
auc = roc_auc_score(df['true_label'], df['raw_score'])
print(f"模型AUC(异常分数区别能力): {auc:.4f}")

# 精确率-召汇率曲线
precision, recall, thresholds = precision_recall_curve(df['true_label'], df['raw_score'])

# F1最优阈值
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"最优异常分数阈值:{best_threshold:.4f}, 对应F1值: {np.max(f1_scores): .4f}")

print("异常样本:")
df_nonormal = df[df['pred_label']==1]
print(df_nonormal)
print(df_nonormal.count())

print("正常样本:")
df_nonormal = df[df['true_label']==1]
print(df_nonormal)
print(df_nonormal.count())

# 孤立森林异常分数分布---------------------------------
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x="raw_score", hue="true_label", kde=True, bins=50)
plt.axvline(x=best_threshold, color="red", linestyle="--", label=f"最优阈值：{best_threshold:.4f}")
plt.xlabel("异常分数（0=正常，1=异常）")
plt.ylabel("样本数")
plt.title("孤立森林异常分数分布（正常vs异常）")
plt.legend()
plt.show()

# 真实标签与预测标签对比--------------------------------
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="coupon_count_5min",
    y="amount_deviation",
    hue="true_label",
    style="pred_label",
    alpha=0.7,
    s=50
)
plt.xlabel("5分钟领券次数")
plt.ylabel("交易金额偏离度")
plt.title("金融风控样本分布（颜色=真实标签，形状=预测标签）")
plt.legend(["正常（真实）", "异常（真实）", "正常（预测）", "异常（预测）"])
plt.show()


# 实时推理示例（单用户风险评分）-------------------------------------
def real_time_anomaly_score(user_features):
    """
    实时计算单个用户的异常分数
    :param user_features: 字典，如{"coupon_count_5min": 20, "amount_deviation": 3.5, "operate_freq": 60, "related_user_num": 8}
    :return: 异常分数（0~1）、风险等级
    """
    # 特征向量转换
    X_user = np.array([[
        user_features["coupon_count_5min"],
        user_features["amount_deviation"],
        user_features["operate_freq"],
        user_features["related_user_num"]
    ]])
    # 计算原始分数并转换为0~1
    raw_scores = is_forest.decision_function(X_user)[0]
    anomaly_score = 0.5 - raw_scores
    # 风险等级划分
    if anomaly_score >= best_threshold:
        risk_level = "高风险（薅羊毛/欺诈）"
    elif anomaly_score >= 0.3:
        risk_level = "中风险（疑似异常）"
    else:
        risk_level = "正常"
    return anomaly_score, risk_level

# 示例：实时评估一个薅羊毛用户
user_features1 = {"coupon_count_5min": 25, "amount_deviation": 4.0, "operate_freq": 70, "related_user_num": 9}
score, level = real_time_anomaly_score(user_features1)
print(f"\n实时推理结果：")
print(f"用户特征：{user_features1}")
print(f"异常分数：{score:.4f}")
print(f"风险等级：{level}")