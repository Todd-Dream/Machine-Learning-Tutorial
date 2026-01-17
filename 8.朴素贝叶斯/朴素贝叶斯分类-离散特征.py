import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB  # 多类别离散特征
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 构造数据集
np.random.seed(42)
n_samples = 600
X = pd.DataFrame({
    '职业': np.random.randint(1, 5, n_samples),  # 1-4代表四种职业
    '教育程度': np.random.randint(1, 4, n_samples),  # 1-3代表3种教育程度
})
y = pd.DataFrame({
    '客户类型': np.where(
        (X['职业'] == 4) | (X['教育程度'] == 3), '高价值用户',
        np.where(X['教育程度'] == 2, '潜力用户', '普通用户'))
})
data = X.join(y)

X = data[['职业', '教育程度']]
y = data['客户类型']

# 数据集划分
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, stratify=y, random_state=42)

# 模型建立-训练集
cnb = CategoricalNB(alpha=1.0)  # alpha=1.0, 拉普拉斯平滑, 避免概率为0
cnb.fit(X_train, y_train)

# 模型预测评估-测试集
y_pred = cnb.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
classification_report = classification_report(y_test, y_pred)
print(f"accuracy: {accuracy:.2%}")
print(f"分类报告:\n{classification_report}")

# 混淆矩阵可视化
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['普通客户', '潜力客户', '高值客户'],
            yticklabels=['普通客户', '潜力客户', '高值客户'])
plt.title('纯多类别离散特征：客户分群混淆矩阵')
plt.show()