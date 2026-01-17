"""
LightGBM-GBDT优化
集成学习Boosting方法

核心思想
基于梯度提升框架, 迭代生成弱学习器(CART), 每棵树拟合当前模型的残差梯度

优化点
直方图算法: 将连续特征离散化为直方图, 减少内存和计算量
梯度单边采样: 对样本进行采样, 保留梯度大的样本, 减少计算量
互斥特征捆绑: 将高度互斥的特征捆绑为一个特征, 减少特征数量
基于叶子的生长策略: 优先分裂信息增益最大的叶子节点, 而非逐层生长, 提升模型精度与效率
"""

"""
工作流程:
1. 数据预处理
   输入: 特征矩阵X、目标类别y
   类别特征处理、直方图构建

2. 初始化模型
   二分类: 正样本的对数几率 f0 = log(p/1-p), p = 1/n sum(yi)
   多分类: 初始预测为各类别的对数几率(类别先验概率)

3. 迭代训练弱学习器
   每轮生成一棵树ft(x),并加权后加入模型:
   ft(x) = ft-1(x) + n * ft(x)
   每颗ft(x)的生成过程
   1) 梯度计算计算当前预测值ft-1(xi)的一阶导数 gi 和 二阶导数 hi
      gi = sigmoid(ft-1(xi)) - yi                           (二分类)
      hi = sigmoid(ft-1(xi)) * ( 1 - sigmoid(ft-1(xi)) )    (二分类)
   2) 梯度单边采样(GOSS) 
      仅保留梯度大的样本和随机采样的梯度小样本
   3) 互斥特征捆绑(EFB)
      将高度互斥的特征捆绑为一个新特征, 减少特征数量
      计算特征间的互斥率, 将互斥率高于阈值的特征捆绑
      捆绑后的特征值通过偏移量区分原特征(特征A:v, 特征B: v + max_A)
   4) Leaf-wise树生长: 优先分裂增益最大的叶子节点, 而非逐层生长, 提升模型精度和效率
      计算每个叶子节点的分裂增益(基于直方图的一阶+二阶参数)
      选择增益最大的叶子节点进行分裂, 生成新的左右叶子节点
   5) 利用直方图累计的特性, 快速计算分裂前后的梯度和, 进而计算分裂增益
   6) 计算叶子节点权重
   
4. 设置正则化参数与停止条件

5. 预测结果
   基成所有树的预测值, 转换为类别概率或者类别
   P(y=1|x) = sigmoid(f0(x) + n * f1(x) + ... + n * fk(x))
"""

"""
优点
训练速度快: 直方图算法减少计算量, GOSS和EFB减少样本/特征数量, Leaf-wise提升生长效率
内存占用小: 直方图存储离散化特征, 无需存储原始连续值
精度高: Leaf-wise生长策略能找到更优的分裂点, 提升模型精度
支持类别特征: 无需手动处理编码, 直接处理类别特征
支持并行化: 特征并行, 数据并行, 投票并行, 加速训练

缺点
易过拟合: Leaf-wise生长易过拟合
噪声敏感: 异常值导致梯度异常大, 影响后续树的学习
调参复杂: 参数众多, 需要调优
"""

"""
适用场景
大规模数据, 高维特征
训练速度要求高的场景(在线学习, 实时预测)
分类任务

实际应用
推荐系统、金融风控、广告技术、医疗诊断
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
data = load_breast_cancer()
X = data.data
y = data.target

# 划分数据集
X_train, X_temp, y_train, y_temp = train_test_split(X, y, train_size=0.7, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, train_size=0.33, random_state=42)

# 初始化模型参数
lgb_clf = LGBMClassifier(
    boosting_type='gbdt',          # 提升类型：gbdt（默认）、dart（ dropout 提升树）、goss（梯度单边采样）、rf（随机森林）
    num_leaves=31,                 # 叶子节点数（控制树复杂度，需满足 num_leaves < 2^max_depth）
    max_depth=-1,                  # 树的最大深度（-1 表示无限制，建议 3-8 防止过拟合）
    learning_rate=0.1,             # 学习率（步长，越小越稳定，需配合更多树）
    n_estimators=100,              # 树的数量（迭代次数）
    subsample=0.8,                 # 训练样本采样比例（0.8-1.0，减少过拟合）
    colsample_bytree=0.8,          # 每棵树的特征采样比例（0.8-1.0，减少过拟合）
    subsample_for_bin=200000,      # 构建直方图的样本数（加速直方图生成）
    max_bin=255,                   # 连续特征的最大桶数（离散化粒度，默认 255）
    reg_alpha=0,                   # L1 正则化系数（惩罚叶子权重，用于特征选择）
    reg_lambda=0,                  # L2 正则化系数（惩罚叶子权重，防止过拟合）
    min_split_gain=0.0,            # 分裂的最小增益（即 gamma，默认 0）
    min_child_weight=0.001,        # 子节点的最小样本权重和（默认 0.001，防止过拟合）
    objective='binary',            # 目标函数：binary（二分类）、multiclass（多分类）
    class_weight=None,             # 类别权重（处理不平衡数据，如 'balanced'）
    random_state=42,               # 随机种子
    n_jobs=-1,                     # 并行线程数（-1 表示使用所有 CPU 核心）
    silent=True,                   # 是否静默输出（默认 True）
    importance_type='split',       # 特征重要性计算方式：split（基于分裂次数）、gain（基于分裂增益）
    metric='auc',                  # 评估指标：auc（二分类）、binary_logloss（对数损失）、error（错误率）
    categorical_feature=[],        # 类别特征索引列表（需转换为整数类型，如 [0, 1]）
    early_stopping_round=100       # 早停轮数（连续 100 轮验证集指标无提升则停止）
)

# 模型拟合调参
lgb_clf.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],  # 验证集-用于早停和监控
    eval_metric='auc',          # 验证集评估指标
)

# 模型预测
y_pred = lgb_clf.predict(X_test)
y_pred_prob = lgb_clf.predict_proba(X_test)[:,1]

# 模型评估
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_prob)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)
print(f"\naccuracy:{accuracy:.2%}")
print(f"auc:{auc:.4f}")
print(f"混淆矩阵:\n{cm}")
print(f"分类报告:\n{report}")

# 特征重要性
feature_names = data.feature_names
importance = lgb_clf.feature_importances_
heat_imp = pd.DataFrame({
    'feature_names':feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)
print(f"特征重要性:\n{heat_imp}")

# 特征重要性可视化
plt.figure(figsize=(10, 8))
plt.barh(heat_imp['feature_names'], heat_imp['importance'], color='skyblue')
plt.xlabel("importance")
plt.ylabel('feature_names')
plt.title("LightGBM分类 特征重要性")
plt.grid(alpha=0.2)
plt.gca().invert_yaxis()
plt.show()