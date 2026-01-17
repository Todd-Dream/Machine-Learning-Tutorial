"""
逻辑回归是用于二分类任务的监督学习算法。（也可以进行多分类）
核心思想：用线性回归模型拟合数据，利用sigmoid函数映射概率

核心逻辑
先对特征做线性组合，得到连续输出
z = w1 * x1 + w2 * x2 +...+ wn * xn + b

概率映射
sigmoid函数将z映射到[0, 1] 区间，输出属于正类的概率
y' = o(z) = 1 / 1 + e^-z
若 y' >= 0.5, 预测正类
若 y' <  0.5, 预测负类

损失优化
利用交叉熵损失，避免梯度消失，优化 权重 w 和截距 b
损失函数公式
L(w, b) = - 1/n * sum[y * log(y')+ (1-y) * log(1-y')]
y表示真实值（类别）
y'表示预测值

"""

"""
优点
简单高效：模型结构简单，训练和推理速度快，适合大数据量/实时性高的场景
可解释性强：系数w可解释，正系数表示特征促进类，负系数表示抑制正类，系数绝对值越大，影响越强
输出概率值：不仅能分类，还可用输出置信度，适合需要风险评估的场景
鲁棒性较好：对噪声不敏感，且支持正则化L1/L2缓解过拟合
数据要求低：无需特征非线性转换（若线性不可分，可手动加特征），对数据分布假设宽松

缺点
只能拟合线性决策边界：无法捕捉特征与目标变量的非线性关系
对异常值敏感：极端值会干扰线性组合z的计算，影响概率映射结果
原生仅适用于二分类：原生不支持多分类
对特征质量依赖高：若特征冗余或相关性强，会影响系数稳定性，（需要做特征选择）
不适合严重不平衡数据：如正样本占比极低，模型偏向多数类
"""

"""
适用场景
二分类任务
概率解释任务，如违约概率
数据量适中/较大的情况
特征线性可分/弱非线性：若为非线性，特征工程处理，如添加x -> x^2作为新列，
实时决策场景：推荐系统的实时点击预测、支付场景的实时风控
"""

"""
实际应用案例
金融风控-信用卡违约概率
医疗诊断-预测患者是否患有某种疾病
营销运营-用户行为预测
垃圾邮件分类-是否为垃圾邮件
舆情分析-用户评论是否为负面评价
"""
import numpy as np
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集
data = load_breast_cancer()
X = data.data
y = data.target  # 1 代表良性，0 代表恶性
feature_names = data.feature_names

# 数据基本信息
print(f"数据集规模—>特征数:{X.shape[1]}, 样本数:{X.shape[0]}")
print(f"良性样本数:{sum(y)}, 恶性样本数:{len(y)-sum(y)}")

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 训练集-逻辑回归模型

"""
LogisticRegression关键参数：
penalty：正则化方式（'l1'/'l2'，默认'l2'，缓解过拟合）
C：正则化强度的倒数（C越小，正则化越强）
solver：求解器（'liblinear'适合小数据集二分类，兼容性好；'saga'适合大数据/正则化）
max_iter：迭代次数（确保模型收敛）
class_weight：类别权重（默认None，不平衡数据可用'balanced'自动调整权重）
"""

lr = LogisticRegression(
    penalty='l2',  # L2正则化，默认，系数稳定
    C=1.0,  # 正则化强度，默认，通过交叉验证调整
    solver='liblinear',  # 兼容旧版本，适合二分零
    max_iter=1000,  # q确保收敛
    random_state=42
)
lr.fit(X_train_s, y_train)

# 测试集-模型预测
y_pred = lr.predict(X_test_s)
y_pred_proba = lr.predict_proba(X_test_s)[:, 1]  # 预测为正类（良性）的概率

# 模型指标评估
accuracy = accuracy_score(y_test, y_pred)  # 准确率
cm = confusion_matrix(y_test, y_pred)  # 混淆矩阵
class_report = classification_report(y_test, y_pred, target_names=['恶性', '良性'])  # 模型评估报告
roc_auc = roc_auc_score(y_test, y_pred)  # roc_auc分数
print(f"准确率:{accuracy:.4f}")
print(f"混淆矩阵:\n{cm}")
print(f"混淆矩阵解读:")
print("[[真负类（恶性预测正确）, 假正类（恶性误判良性）]")
print("[假负类（良性误判恶性）, 真正类（良性预测正确）]]")
print(f"分类报告:\n{class_report}")
print(f"ROC-AUC分数: {roc_auc:.4f}")

# 图1：混淆矩阵热力图
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['恶性', '良性'],
            yticklabels=['恶性', '良性'])
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('逻辑回归混淆矩阵热力图')
plt.show()

# 图2：ROC曲线
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC曲线（AUC={roc_auc:.4f}）')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # 随机猜测基线
plt.xlabel('假正类率（FPR）')
plt.ylabel('真正类率（TPR）')
plt.title('逻辑回归ROC曲线')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 提取系数（每个特征对应一个系数，反映对“良性”的影响）
coefs = lr.coef_[0]
# 按系数绝对值排序，找影响最大的前5个特征
top5_idx = np.argsort(np.abs(coefs))[-5:]
top5_features = feature_names[top5_idx]
top5_coefs = coefs[top5_idx]

# 可视化top5特征系数
plt.figure(figsize=(10, 6))
colors = ['red' if c < 0 else 'green' for c in top5_coefs]  # 负系数（促恶性）红，正系数（促良性）绿
plt.barh(top5_features, top5_coefs, color=colors)
plt.xlabel('系数值（正值：促进良性；负值：促进恶性）')
plt.title('影响乳腺癌诊断的Top5特征（逻辑回归系数）')
plt.grid(alpha=0.3, axis='x')
plt.show()


