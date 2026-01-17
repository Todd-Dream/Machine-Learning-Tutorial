"""
CatBoost - Boosting
(梯度提升树-GBDT改进版)
核心: 自动处理类别特征、减少梯度估计偏差(有序提升)、使用对称决策树降低过拟合

串行训练: 弱学习器(对称决策树) 按顺序训练, 后一轮依赖前一轮残差
残差拟合: 每一轮的目标是拟合上一轮模型的预测残差(梯度)
加权集成: 最终模型为所有弱学习器的加权和(学习率控制权重)
核心改进: 有序提升减少偏差、使用对称决策树降低过拟合
"""

"""
创新点
自动处理类别特征: 无需手动编码, 目标统计量编码, 适配高频/低频类别
有序提升: 随机生成样本排列, 基于排列计算有序梯度, 解决GBDT的梯度估计问题
对称决策树: 树的每一层节点用用同一特征分裂, 结构对称, 减少过拟合和训练时间
正则化体系: L2正则, 子采样, 树复杂度限制、早停等, 防止过拟合
"""

"""
对称决策树                         根节点
                                 是否学生             
                         是 1       |            否 0
                   |-———————————————————————————————————|      
                是否关注                               是否关注        
          是  1    |    否 0                      是  1  |      否 0
        |-------------------|                   |-----------------|
    value1                value2             value3             value4

----------------
  值     index  
value1    11    
value2    10    
value3    01
value4    00
----------------
树结构是已知的, 新输入一个数据, 根据特征找到索引, 便可以得到value值, 预测速度快
"""

"""
核心思想: 对称决策树为弱学习器, 基于梯度提升框架
通过 有序提升 修正传统GBDT的梯度估计偏差, 
同时自动对类别特征 做目标统计量编码, 
最终加权集成多棵决策树, 输出类别概率(或者硬标签)

核心目标: 类别特征多、数据规模大的场景下, 兼顾高精度和泛化性
"""

"""
工作流程
训练集: D={(x1, y1),(x2,y2),...,(xn,yn)}, yi为类别标签, xi为连续/类别特征
弱学习器: 对称决策树, 每层所有节点用同一特征分裂
损失函数: 默认对数损失, 多分类用交叉熵损失
类别特征编码: 目标统计量ts, 平衡类别分布和全局均值

运行步骤
1. 数据预处理(类别特征处理)
2. 初始化强学习器: 初始预测为全局正样本的对数几率(保证初始损失最小)
   F0(x) = ln(p/1-p) 
   p = 1/N sum(yi) (p代表正样本比例)
3. 迭代训练弱学习器
   1) 计算残差(梯度): 残差为损失函数对当前预测值的负梯度(拟合方向)
      rti = a(yi, Ft-1(xi)) / aFt-1(xi) = yi - o(Ft-1(xi))
      o(z) = 1 / 1 + e^-z (sigmoid函数, 将对数几率转换为概率)
   2) 有序提升采样: 随机生成样本排列, 基于排列计算 有序梯度, 避免梯度估计偏差
   3) 训练对称决策树: 用当前残差 rti 训练第t棵对称决策树 ht(x)
   4) 更新强学习器(学习率n控制步长): Ft(x) = Ft-1(x) + n * ht(x)
   5) 正则化: L2正则, 样本子采样, 树深度限制, 防止过拟合
4. 预测结果
   集成所有树的预测值, 转换为类别概率/类别
   类别概率: P(y=1|x) = o(F0(x) + n * h1(x) + n * h2(x) + ... + n * ht(x) )
   类别: y_pred = round( P(y=1|x) ) >0.5 -> 1, < 0.5 -> 0
"""

"""
优点
原生支持类别特征: 无需手动编码, 解决高频类别特征编码过拟合、低频代码无意义的问题
泛化能力强: 有序提升+对称决策树, 大幅减少GBDT梯度偏差和过拟合
工程效率高: 支持CPU/GPU加速, 训练速度优于XGBoost(类别特征场景下)
正则化完善: 集成L2正则, 子采样, 早停等
多分类适配: 原生支持多分类, 无需手动拆解为二分类

缺点
异常值敏感: 连续特征的异常值会影响分裂点选择, 需要先进行预处理
小样本易过拟合: 样本数<1000时, 易拟合噪声
参数调优成本: 核心参数需要组合调优
内存占用高: 处理高维类别特征时, 内存消耗高于LightGBM
"""

"""
适用场景
中大规模数据(样本数1万~1000万, 特征数10~1000)
含大量类别特征的分类任务(用户画像、金融风控)
需要高精度、低过拟合的工业场景(对泛化性要求更高)
支持二分类/多分类, 兼容小批量增量训练

实际应用
金融风控、电商推荐、医疗诊断、广告投放、工业质检
"""

"""
类别特征编码
CatBoost - 有序目标统计(ordered TS)
随机排序训练数据 + 时间顺序采样, 根本上避免标签泄露

传统目标统计TS
核心: 类别在训练集中的目标均值 -> 编码类别特征
TS(c) = (sum(yi) + a * p) / (|S(c)| + a)

S(c): 包含类别c的样本集合
yi: 样本i的目标值, 其中, i属于S(c)
a: 平滑参数(避免类别参数过少导致的方差过大)
p: 全局目标均值(平滑基准)
----------------------------------------------
ordered TS(避免标签泄露关键)
1.随机排列训练数据: 将训练集随机打乱, 得到一个固定排列顺序P
2.时间顺序采样: 每个样本i, 仅使用排列P中位于i之前的样本计算该样本的类别编码
ordered_TS(c, i) = (sum(yj) + a * p) /(sum(1) + a)

sum(yj), j<i,xj=c
sum(1),  j<i,xj=c
每个样本的编码仅依赖历史样本的目标信息, 完全避免了标签泄露

多轮排列增强
为进一步降低方差, CatBoost 会生成K个不同的随机排列,
对每个排列训练一棵决策树, 最终集成所有树的结果
这相当于对 Ordered TS 进行了集成平滑, 提升模型泛化能力
----------------------------------------------
计算案例
ID 特征  目标值  ts_result
1   A     1     0.533
2   B     0     0.533
3   A     0     0.533
4   C     1     0.800
5   B     1     0.533
-----------------------------------------------
平滑参数:    a = 1
全局目标均值: p = 1+0+0+1+1/5 = 0.6

传统TS: (sum(yi) + a * p) / (|S(c)| + a)
A-> 出现类别A的样本={ID1, ID3}, 样本集合|Sc|=2, yi={1,0}=1+0=1, a=1, p=0.6 -> TS(A)= 1 + 1 * 0.6 / 2+1 = 0.533
B-> 出现类别B的样本={ID2, ID5}, 样本集合|Sc|=2, yi={0,1}=0+1=1, a=1, p=0.6 -> TS(B)= 1 + 1 * 0.6 / 2+1 = 0.533
C-> 出现类别C的样本={ID4},      样本集合|Sc|=1, yi={1}=1,       a=1, p=0.6 -> TS(C)= 1 + 1 * 0.6 / 1+1 = 0.800
------------------------------------------------
ordered_ts: (sum(yj) + a * p) /(sum(1) + a)
将样本进行随机排列得到如下结果
排列位置    ID   特征    目标值    ots_result
1          3    A       0        0.6
2          1    A       1        0.3
3          4    C       1        0.6
4          2    B       0        0.6
5          5    B       1        0.3
ID3 -> A ID3之前出现类别A的样本={},    样本集合sum(1)=0, yi=0, a=1, p=0.6 -> OTS(ID3) = 0 + 1 * 0.6 / 0+1 = 0.6
ID1 -> A ID1之前出现类别A的样本={ID3}, 样本集合sum(1)=1, yi=0, a=1, p=0.6 -> OTS(ID1) = 0 + 1 * 0.6 / 1+1 = 0.3
ID4 -> C ID4之前出现类别C的样本={},    样本集合sum(1)=0, yi=0, a=1, p=0.6 -> OTS(ID4) = 0 + 1 * 0.6 / 0+1 = 0.6
ID2 -> B ID2之前出现类别C的样本={},    样本集合sum(1)=0, yi=0, a=1, p=0.6 -> OTS(ID2) = 0 + 1 * 0.6 / 0+1 = 0.6 
ID5 -> B ID5之前出现类别B的样本={ID2}, 样本集合sum(1)=1, yi=0, a=1, p=0.6 -> OTS(ID5) = 0 + 1 * 0.6 / 1+1 = 0.3
将打乱顺序的数据复原即按照ID排序
ID  特征    目标值    ots_result
1    A       1        0.3
2    B       0        0.6
3    A       0        0.6
4    C       1        0.6
5    B       1        0.3
------------------------------------------------
多轮排列增强
为进一步降低方差, CatBoost会生成多个随机排列, 对每个排列计算Ordered TS并训练一棵树，最终集成所有树的结果
-----------------------------------------------
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载泰坦尼克号数据集（预测生存与否，含性别、船舱等级等类别特征）
data = fetch_openml(name='titanic', version=1, as_frame=True)
df = data.frame

# 数据预处理
# 构造目标变量
# 目标变量：survived（0=死亡，1=生存）
X = df.drop(['survived', 'boat', 'body', 'home.dest', 'name', 'ticket', 'cabin'], axis=1)  # 移除无关/唯一特征
y = df['survived'].astype(int)  # 确保目标为整数类型

# 识别类别特征
# 泰坦尼克号数据集的类别特征（根据实际情况调整）
cat_features = ['pclass', 'sex', 'sibsp', 'parch', 'embarked']  # pclass=船舱等级, sibsp=兄弟姐妹数, parch=父母子女数
print(f"类别特征列表: {cat_features}")

# 处理类别特征缺失值
print("\n处理前类别特征缺失值统计：")
print(X[cat_features].isnull().sum())

# 处理缺失值：先转换Categorical类型为object, 再填充缺失值
for col in cat_features:
    if pd.api.types.is_categorical_dtype(X[col]):
        X[col] = X[col].astype(object)             # 转换为object类型避免Categorical错误
    X[col] = X[col].fillna("missing").astype(str)  # 填充缺失值并转换为字符串

print("\n处理后类别特征缺失值统计：")
print(X[cat_features].isnull().sum())

# 连续特征缺失值处理
# 泰坦尼克号的age特征有缺失值（连续特征）,用中位数填充
if 'age' in X.columns:
    X['age'] = X['age'].fillna(X['age'].median())

# fare特征也可能有缺失值
if 'fare' in X.columns:
    X['fare'] = X['fare'].fillna(X['fare'].median())


# 划分数据集(训练集/验证集/测试集 7: 1: 2)
# 训练集(7/10=0.7), 验证集+测试集(1+2/10=0.3)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, random_state=42, train_size=0.7, stratify=y)
# 验证集(1/3=0.33), 测试集(2/3=0.67)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, random_state=42, train_size=0.33, stratify=y_temp)

# 封装为CatBoost Pool(优化训练效率、自动识别类别特征)
train_pool = Pool(data=X_train, label=y_train, cat_features=cat_features)
val_pool = Pool(data=X_val, label=y_val, cat_features=cat_features)
test_pool = Pool(data=X_test, label=y_test, cat_features=cat_features)

# 初始化CatBoost分类器
cb_clf = CatBoostClassifier(
    loss_function='Logloss',    # 二分类损失函数: 对数损失
    learning_rate=0.05,         # 学习率: 平衡拟合与泛化
    iterations=500,             # 树的数量: 500
    depth=6,                    # 树的深度: 6层
    l2_leaf_reg=5,              # L2正则: 增强正则化, 减少过拟合
    subsample=0.8,              # 样本采样比例: 80%, 随机采样
    rsm=0.8,                    # 特征采样比例: 80%
    cat_features=cat_features,  # 指定类别特征
    early_stopping_rounds=50,   # 早停: 验证集损失50轮不下降则停止
    verbose=100,                # 每100轮输出一次训练日志
    random_state=42,            # 固定随机种子
    task_type='CPU'             # 训练硬件
)

# 训练集拟合, 验证集调参最优
cb_clf.fit(
    train_pool,          # 传递训练集
    eval_set=val_pool,   # fit方法中传递验证集
    use_best_model=True  # 使用验证集最优模型，避免过拟合
)

# 测试集预测/评估
y_pred_prob = cb_clf.predict_proba(test_pool)[:,1]
y_pred = cb_clf.predict(test_pool)

rc = roc_auc_score(y_test, y_pred_prob)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, target_names=['死亡', '生存'])

print(f"roc_auc_score:{rc:.4f}")
print(f"accuracy_score:{accuracy:.4f}")
print(f"混淆矩阵:\n{cm}")
print(f"分类报告:\n{class_report}")


# 特征重要性可视化
feat_imp = cb_clf.get_feature_importance(prettified=True)
print(f"特征重要性:\n{feat_imp}")
plt.figure(figsize=(12, 8))
plt.barh(feat_imp['Feature Id'], feat_imp['Importances'])
plt.xlabel('特征重要性')
plt.ylabel('特征名称')
plt.title('CatBoost分类 特征重要性')
plt.gca().invert_yaxis()
plt.show()

# 训练损失曲线
plt.figure(figsize=(10, 6))
train_loss = cb_clf.get_evals_result()['learn']['Logloss']     # 训练集损失
val_loss = cb_clf.get_evals_result()['validation']['Logloss']  # 验证集损失
plt.plot(train_loss, label='Train Logloss')
plt.plot(val_loss, label='Val Logloss')
plt.xlabel('Iterations')
plt.ylabel('Logloss')
plt.title('CatBoost Training/Validation Loss Curve')
plt.legend()
plt.grid(alpha=0.3)
plt.show()