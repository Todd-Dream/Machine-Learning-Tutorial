"""
逻辑回归-多分类原理
核心思路
将多分类问题拆解成多个二分类问题/直接拓展模型输出适配多类别的概率分布
"""

"""
策略1
一对多（OVR）
原理：为每个类别单独训练一个 二分类逻辑回归模型，
用该类别作为正类，其它类别作为负类，最终通过概率投票确定结果

步骤：
假设有k个类别（A,B,C k=3）
为每个类别训练一个二分类模型
模型1：正类 = A, 负类 = B + C (判断是否为A)
模型2：正类 = B, 负类 = A + C (判断是否为B)
模型3：正类 = C, 负类 = A + B (判断是否为C)

预测：输入样本得到3个模型 -> 3个属于该类的类别
如：P(A) = 0.8, P(B) = 0.3, P(C) = 0.1
最终取概率最大的类别A作为结果

示例：利用逻辑回归识别手写数字(0~9,共10类)
OVR会训练10个模型(判断是否为0、是否为1,...,是否为9), 
预测哪个模型给出的概率最高, 就判定为哪个数字

优缺点
优点：简单高效，仅需要训练k（k代表类别）个模型，适合类别多的场景（10类、20类）
缺点：类别不平衡，（某类别样本极少），对应模型可能欠拟合（负类样本多，正类会被稀释）
"""

"""
策略2
一对一(OVO)
原理：
为每一对样本训练一个 二分类逻辑回归模型, 
仅用两个类别的样本训练，最终通过投票决定结果

步骤：
假如有k个类别，需要训练 k*(k-1) / 2 个模型 （每对样本类别1个）
假如有3类，则需要训练 3*2 / 2 = 3 个模型
类别：A, B, C
模型1：A vs B (A、B的样本, 判断 A or B) 
模型2：A vs C (A、C的样本, 判断 A or C)
模型3：B vs C (B、C的样本, 判断 B or C)

预测
输出样本得到3个模型 -> 每个模型投一票
模型1：投A
模型2：投A
模型3：投B
得票最多的类别 A(2票) = 最终结果

示例：
鸢尾花分类（山鸢尾、变色鸢尾、维吉尼亚鸢尾共 3 类）
OVO会训练 山鸢尾vs变色鸢尾、山鸢尾vs维吉尼亚鸢尾、变色鸢尾vs维吉尼亚鸢尾 三个模型
预测统计每个类别被投票的次数，次数最多者为结果

优缺点：
优点：每个模型仅用两个样本、避免OVR的类别不平衡问题，分类更加精准
缺点：模型数量随类别数急剧增加，计算成本高，适合类别少的场景（3~5类）
"""

"""
策略3
softmax(多分类逻辑回归)
原理：逻辑回归直接扩展，无需拆解多个二分类模型
通过softmax函数直接输出每个类别的概率（概率和为1）
适合类别互斥的场景（样本只属于一个类别）、

步骤：
-线性预测：对每个类别i, 计算线性得分 zi = wi^T * x + bi (wi是类别i的权重，x是样本特征)
-概率映射：利用softmax函数将得分转化为概率（确保所有类别的概率和为1），公式如下，
y' = e^zi / sum(e^zj)
例如，3个类别的得分如下，
z1 = 2, z2=1, z3=0
       ↓
y1' = e^2 / e^2 + e^1 + e^0 =  0.67
y2' = e^1 / e^2 + e^1 + e^0 =  0.24
y3' = e^0 / e^2 + e^1 + e^0 =  0.09

预测：概率最大0.67 -> y1, 预测类别为1

示例：
图像识别中，判断图片是猫、狗、鸟，softmax回归直接输出三类的概率
猫 = 0.8
狗 = 0.15 
鸟 = 0.05 
猫的概率最大判定为猫
 
优缺点
优点：端到端训练一个模型->效率高, 概率输出合理(和为1), 适合类别互斥场景
缺点: 仅适合类别互斥任务 (不适合多标签分类、样本同时属于两个类别)
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report

# 加载数据集
data = load_iris()
X = data.data
y = data.target

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 模型参数设置与模型结果对比

# 方案1. ovr(适合多类)
lr_ovr = LogisticRegression(
    multi_class='ovr',  # 显示指定ovr
    solver='liblinear',  # liblinear仅支持ovr
    max_iter=1000,
    random_state=42
)

lr_ovr.fit(X_train_s, y_train)
y_pred_ovr = lr_ovr.predict(X_test_s)  # 预测结果-类别
y_pred_proba_ovr = lr_ovr.predict_proba(X_test_s)  # 预测概率（用于AUC）

accuracy_ovr = accuracy_score(y_test, y_pred_ovr)
roc_auc_score_ovr = roc_auc_score(y_test, y_pred_proba_ovr, multi_class='ovr')
print(f"{5*'='}ovr策略{5*'='}")
print(f"accuracy:\t{accuracy_ovr:.4f}")
print(f"roc_auc_score:\t{roc_auc_score_ovr:.4f}\n")

# 方案2. Softmax(适合互斥多类)
lr_softmax = LogisticRegression(
    multi_class='multinomial',  # 指定softmax
    solver='saga',  # sage支持multinomial
    max_iter=1000,
    random_state=42
)

lr_softmax.fit(X_train_s, y_train)
y_pred_softmax = lr_softmax.predict(X_test_s)  # 预测结果-类别
y_pred_proba_softmax = lr_softmax.predict_proba(X_test_s)  # 预测概率（用于AUC）

accuracy_softmax = accuracy_score(y_test, y_pred_softmax)
roc_auc_score_softmax = roc_auc_score(y_test, y_pred_proba_softmax, multi_class='ovr')
print(f"{5*'='}Softmax策略{5*'='}")
print(f"accuracy:\t{accuracy_softmax:.4f}")
print(f"roc_auc_score:\t{roc_auc_score_softmax:.4f}")



