"""
GBDT: 集成学习-Boosting
核心思想: 梯度下降优化损失函数
串行训练多棵CART回归树(即使分类任务也用回归树),
每棵树上拟合一轮模型残差(负梯度), 最终加权集成所有弱学习器,
形成高精度的强学习器

核心特征:
串行训练: 弱学习器(CART回归树), 按顺序训练, 后一轮完全依赖前一轮的预测结果
梯度拟合: 每轮训练的目标是拟合 损失函数对当前模型预测值的负梯度(残差), 本质-梯度下降优化损失
加权集成: 每棵弱学习树的贡献由学习率控制, 最终模型是所有树的加权和
弱学习器: 统一用CART回归树(分类任务中, 回归树拟合梯度, 最终转换为类别概率)
"""

"""
GBDT分类核心思想:
弱学习器: CART回归树, 梯度提升框架最小化分类损失函数(对数损失)
核心过程: 每一轮生成的回归树拟合当前模型的负梯度(分类任务残差)
学习率: 控制每棵树的贡献权重
结果: 所有树的预测值累加 -> sigmoid(二分类)/softmax(多分类) -> 转换类别概率 -> 高精度分类

工作流程:
训练集D = {(x1, y1), (x2, y2), ..., (xN, yN)}, yi 范围 0 or 1 (二分类标签)
损失函数(对数损失): L(y,p) = -y * ln(p) - (1-y) * ln(1-p), p为预测概率
弱学习器: CART回归树, 输出连续值
学习率: n (控制每棵树的贡献, n 属于 0~1 且 n!=0 )

1. 初始化强学习器
   初始模型为常数, 最小化初始损失(全局正样本比例的对数几率)
   F0(x) = ln(p / 1-p), 其中, p = 1 / N * yi (全局正样本比例)
   
2. 迭代训练弱学习器 (T轮)
   1) 计算负梯度(残差): 第t轮, 损失函数对当前预测值 F_t-1(xi) 的负梯度为:
      rti = a L(yi, F_t-1(xi) ) / a F_t-1(Xi) = y - o(F_t-1(xi))
      o(z) = 1 / 1 + e^z (sigmoid函数, 将对数几率转换为概率)
   2) 训练CART回归树: {xi, rti} 训练集, 训练第 t 棵 CART 回归树 ht(x), 输出节点值 rtj (j为叶节点编号)
   3) 更新强学习器(学习率控制步长):
      F_t(x) = F_t-1(x) + n * ht(x)
   4) 正则化: 通过子采样, 树深度限制, 叶节点最小样本数防止过拟合
   
3. 预测结果
   集成所有树的预测值, 转换为类别概率:
   FT(x)=F0+η⋅h1(x)+η⋅h2(x)+...+η⋅hT(x)
   P(y=1|x) = o(FT(x)) = 1 / 1 + e^-FT(x)
   硬标签预测 y_pred = round( P(y=1|x) ) [小于0.5 -> 0 | 大于0.5 -> 1], 多分类用softmax 替换 sigmoid

总结: 
计算对数几率 : F0 = ln( p / 1-p )
------------------------------------------
第一轮训练
对数几率转概率: sigmoid(F0)
     计算残差: e0 = y - sigmoid(F0)
CART回归树:   (xi, e0) -> h1(x) (自变量: 特征 xi, 目标列: 残差e0 -> 预测值: h1(x) )
更新学习器:    F1(x) = F0(x) + η⋅h1(x)

-------------------------------------------
第二轮训练
对数几率转概率: sigmoid(F1)
     计算残差: e1 = y - sigmoid(F1)------> 第一轮回归树训练得到的残差, 所以命名为e1, 有的命名为e2即作为第二轮训练的目标变量
CART回归树:   (xi, e1) -> h2(x) (自变量: 特征 xi, 目标列: 残差e1 -> 预测值: h2(x) )
更新学习器:    F2(x) = F1(x) + η⋅h2(x)

...

-------------------------------------------
第T轮训练
对数几率转概率: sigmoid(F_t-1)
     计算残差: et-1 = y - sigmoid(Ft-1)------> 第t-1轮回归树训练得到的残差, 所以命名为et-1, 有的命名为et即作为第t轮训练的目标变量
CART回归树:   (xi, et-1) -> ht(x) (自变量: 特征 xi, 目标列: 残差et-1 -> 预测值: ht(x) )
更新学习器:    Ft(x) = Ft-1(x) + η⋅ht(x)
-------------------------------------------

最终结果: Ft(x)=F0+η⋅h1(x)+η⋅h2(x)+...+η⋅ht(x)
P(y=1|x) = sigmoid(Ft(x)) -> 概率判断
-------------------------------------------
 
"""

"""
优点
拟合能力极强, 可建立复杂的非线性分类关系, 精度远高于单一决策树/AdaBoost
泛化性可控, 通过子采样、树深度限制、早停等正则化手段, 可有效防止过拟合
支持多分类, 原生适配多分类任务, 无需手动拆解二分类
可输出特征重要性, 辅助特征选择和业务解释

缺点
训练速度慢, 串行训练且学习器为CART树(比决策树桩复杂), 大数据量下效率低
对异常值敏感, 异常值会放大梯度, 导致模型过度拟合
调参复杂, 学习率、树数、树深度等参数需要组合调优
对缺失值敏感, 需要先填充缺失值 
"""

"""
适用场景
中大规模数据(样本数1万~100万)、中低维特征(<1000)
非线性分类任务(风控、推荐)
需要高精度、可解释(特征重要性)的分类场景
二分类/多分类均适配

实际应用
金融风控: 信贷违约二分类、欺诈交易识别、反洗钱检测
推荐系统: 用户点击 / 购买预测
医疗诊断: 疾病多分类(癌症分型、慢性病风险等级)
文本分类: 垃圾邮件多分类、 情感分析、新闻主题分类
工业质检: 产品缺陷多分类(外观缺陷、功能缺陷) 
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 划分训练集、测试集
X_trian, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, stratify=y, random_state=42)

# 初始化GBDT分类器
gbdt_cf = GradientBoostingClassifier(
    loss='deviance',  # 损失函数: 多分类对数损失
    learning_rate=0.1,  # 学习率: 0.1
    n_estimators=100,  # 100棵CART回归树
    max_depth=3,  # 树深度: 3层(防止小数据集过拟合)
    min_samples_split=2,  # 节点分裂最小样本数: 2
    min_samples_leaf=1,  # 叶节点最小样本数: 1
    subsample=1.0,  # 子采样比例: 100
    max_features='sqrt',  # 分裂时考虑 sqrt(特征个数) = sqrt(4) = 2 个特征
    random_state=42  # 固定随机种子, 结果可复现
)

# GBDT拟合-训练集
gbdt_cf.fit(X_trian, y_train)

# GBDT预测-测试集
y_pred = gbdt_cf.predict(X_test)  # 硬标签
y_pred_proba = gbdt_cf.predict_proba(X_test)  # 类别概率

# GBDT评估-测试集

# 准确率-硬标签
accuracy = accuracy_score(y_test, y_pred)

# auc-独热编码/OVR策略/类别概率
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])  # 独热编码
auc = roc_auc_score(y_test_bin, y_pred_proba, multi_class='ovr')

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=['真实setosa', '真实versicolor', '真实virginica'],
    columns=['预测setosa', '预测versicolor', '预测virginica']
)

# 分类报告
clf_report = classification_report(y_test, y_pred, target_names=['setosa', 'versicolor', 'virginica'])

print(f"准确率:{accuracy:.2%}")
print(f"AUC:{auc:.4f}")
print(f"混淆矩阵:\n{cm_df}")
print(f"分类报告:\n{clf_report}")

# 特征重要性
feat_imp = pd.DataFrame({
    'feature_names': data.feature_names,
    'importance': gbdt_cf.feature_importances_
}).sort_values(by='importance', ascending=False)
print("特征重要性:")
print(feat_imp)

# 特征重要性可视化
plt.figure(figsize=(10, 8))
plt.barh(feat_imp['feature_names'], feat_imp['importance'], color='skyblue')
plt.xlabel("importance")
plt.ylabel('feature_names')
plt.title('GBDT分类各个特征的重要性')
plt.tight_layout()
plt.show()

# 训练损失函数可视化(是否过拟合)
plt.figure(figsize=(10, 6))

# 训练集损失(每轮对数损失)
train_loss = gbdt_cf.train_score_
plt.plot(train_loss, label='train log_loss', color='blue', linewidth=1.5)
plt.xlabel("迭代次数(树的数量)")
plt.ylabel("对数损失(log_loss)")
plt.title("GBDT训练损失曲线")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

