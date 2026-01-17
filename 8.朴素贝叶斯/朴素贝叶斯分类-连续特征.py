import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB  # 纯连续特征/混合特征
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据集-连续特征
data = load_breast_cancer()
X = data.data
y = data.target

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 高斯朴素贝叶斯模型参数
GNB = GaussianNB()

# 模型建立-训练集
GNB.fit(X_train_s, y_train)

# 模型评估预测-测试集
y_pred = GNB.predict(X_test_s)

accuracy = accuracy_score(y_test, y_pred)
classification_report = classification_report(y_test, y_pred,target_names=data.target_names)
print(f"准确率:{accuracy:.2%}")
print(f"分类报告:\n{classification_report}")


# 混淆矩阵可视化
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['恶性', '良性'], yticklabels=['恶性', '良性'])
plt.title('纯连续特征：乳腺癌分类混淆矩阵')
plt.show()