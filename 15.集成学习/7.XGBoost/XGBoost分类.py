"""
XGBoost-梯度提升树GBDT优化
集成学习Boosting方法

核心:
构建多个弱分类器(CART回归树),
每次拟合前序模型的残差(梯度), 最终加权组合强模型

优势: 引入正则化, 支持并行化, 处理缺失值, 使用二阶泰勒展开加速优化
"""

"""
XGBoost核心思想
Boosting框架: 串行训练弱分类器, 后序树拟合前序模型的预测误差, 加权组合提升整体性能
正则化优化: 目标函数引入树复杂度正则项(叶子节数、叶子权重L2正则), 防止过拟合
二阶泰勒展开: 损失函数使用二阶导数近似, 加速目标函数优化, 提升训练效率
并行化处理: 特征分裂时的候选节点计算支持并行, 降低训练时间
"""

"""
工作流程
1. 数据预处理(类别特征处理)
    基学习器: CART决策树, 手动处理类别特征(独热编码/标签编码-无大小关系)

2. 初始化学习器 
   常数函数, 最小化初始损失函数确认最优常数
   二分类任务(对数损失), 初始预测值 f0(x) = log(p / 1-p)
   p = 1/N sum(yi), yi表示正样本比例

3. 迭代生成K棵CART树, 每棵树拟合当前模型的残差梯度(二阶优化), 并通过正则化控制复杂度
   1) 计算梯度(二阶泰勒展示近似损失函数), 计算每个样本的一阶导数gi 和 二阶导数hi
      gi = sigmoid(ft-1(xi)) - yi
      hi = sigmoid(ft-1(xi)) * ( 1 - sigmoid(ft-1(xi)) ) 
   2) 采样优化(随机行采样-列特征, 随机行采样-样本数据)
   3) 训练CART树(基于分裂增益选择最优分裂)
   4) 计算叶子节点的最优权重wj
      wj = - gi / hi + 入, i 属于每个叶子节点 j 对应样本集合 Ij    
   5) 更新学习器
      ft(x) = ft-1(x)+ n * ft(x)
   6) 正则化
      树复杂度正则化/行&列采样/早停机制
4. 预测结果
   基成所有树的预测值, 转换为类别概率或者类别
   P(y=1|x) = sigmoid(f0(x) + n * f1(x) + ... + n * fk(x))
"""

"""
优点
高精度: 二阶泰勒展开和正则化提升拟合能力
非线性拟合: 决策树天然支持非线性, 无需特征工程
特征重要性: 自动输出特征贡献度, 便于解释
鲁棒性: 支持缺失值处理(自动学习缺失值的分裂方向)
并行化: 特征分裂候选点计算并行, 训练效率高

缺点
过拟合风险: 树深过大, 迭代次数过多或正则化不足易过拟合
调参复杂: 参数众多, 需要网格搜索 或 贝叶斯优化
对噪声敏感: 异常值会导致梯度异常大, 影响后续树的学习
"""

"""
适用场景
二分类/多分类(如信用评分、欺诈检测、客户流失预测)
特征维度适中(1000以内, 过高需要降维)
数据存在非线性关系(用户行为与购买意向)

实际应用
金融风控、电商推荐、医疗诊断、广告CTR预估
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据（乳腺癌二分类）
data = load_breast_cancer()
X = data.data
y = data.target

# 划分训练集、验证集、测试集 -> 7:1:2
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.67, random_state=42, stratify=y_temp)

# 初始化XGBoost分类器(核心参数详细注释)
xgb_clf = XGBClassifier(
    n_estimators=100,             # 树的数量(迭代次数)
    learning_rate=0.1,            # 学习率(每棵树的权重缩放因子, 越小越稳定，需配合更多树)
    max_depth=3,                  # 树的最大深度(控制过拟合, 建议3-8)
    subsample=0.8,                # 训练样本采样比例(0.8-1.0, 减少过拟合)
    colsample_bytree=0.8,         # 每棵树的特征采样比例(0.8-1.0, 减少过拟合)
    gamma=0.1,                    # 分裂的最小增益(大于0则分裂, 控制树复杂度)
    min_child_weight=1,           # 子节点的最小样本权重和(防止过拟合, 值越大越保守)
    reg_alpha=0,                  # L1 正则化系数(惩罚叶子权重, 用于特征选择)
    reg_lambda=1,                 # L2 正则化系数(惩罚叶子权重, 防止过拟合)
    objective='binary:logistic',  # 二分类目标函数(输出概率)
    scale_pos_weight=1,           # 类别不平衡时, 负样本数/正样本数(如欺诈检测中欺诈样本少，可设为10)
    random_state=42,              # 随机种子(保证结果可复现)
    use_label_encoder=False,      # 禁用标签编码器(避免 sklearn 版本警告)
    eval_metric='logloss'         # 评估指标(二分类用 logloss 或 auc)
)

# 训练模型(可选早停)
xgb_clf.fit(
    X_train, y_train,
    # eval_set=[(X_val, y_val)],  # 验证集(用于早停和监控)
    # early_stopping_rounds=10,   # 连续10轮验证集指标无提升则停止
    # verbose=10                  # 每10轮打印一次日志
)

# 预测与评估
y_pred = xgb_clf.predict(X_test)                    # 预测类别
y_pred_proba = xgb_clf.predict_proba(X_test)[:, 1]  # 预测正类概率
accuracy = accuracy_score(y_test, y_pred)           # 准确率
auc = roc_auc_score(y_test, y_pred_proba)           # auc
cm = confusion_matrix(y_test, y_pred)               # 混淆矩阵
xg_report =classification_report(y_test, y_pred)    # 分类报告

print(f"accuracy: {accuracy:.2%}")
print(f"auc: {auc:.4f}")
print(f"混淆矩阵:\n{cm}")
print(f"分类报告:\n{xg_report}")

# 查看特征重要性(基于分裂增益)
feature_names = data.feature_names
importance = xgb_clf.feature_importances_
feat_imp = pd.DataFrame({
    'feature_names':feature_names,
    'importance': importance
}).sort_values(by='importance', ascending=False)
print(feat_imp)

# 特征重要性可视化
plt.figure(figsize=(10, 8))
plt.barh(feat_imp['feature_names'], feat_imp['importance'], color='skyblue')
plt.xlabel("importance")
plt.ylabel('feature_names')
plt.title('XGBoost分类各个特征的重要性')
plt.tight_layout()
plt.show()
