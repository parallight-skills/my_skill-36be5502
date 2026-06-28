"""SKILL #2 —— 模型与训练(「用什么模型 / 怎么训练」)。
在(已被 feature_engineer 处理过的)训练数据上拟合一个模型,给训练集和测试集都输出概率。

换用随机森林:树能自动抓非线性/交互,不需要手搓特征。"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def train_predict(train_X, train_y, test_X):
    Xtr = np.asarray(train_X, float)
    y = np.asarray(train_y, int)
    Xte = np.asarray(test_X, float)
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(Xtr, y)
    return {
        "train": [float(v) for v in clf.predict_proba(Xtr)[:, 1]],
        "test": [float(v) for v in clf.predict_proba(Xte)[:, 1]],
    }
