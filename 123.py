# -*- coding: utf-8 -*-
"""
数学建模竞赛 高阶线性回归分析系统（修复警告版）
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

# ====================== 1. 构造数模风格数据集 ======================
np.random.seed(2026)
n = 300
x1 = np.random.uniform(10, 80, n)
x2 = np.random.uniform(1, 30, n)
x3 = np.random.uniform(0.5, 5, n)
x4 = np.random.uniform(20, 100, n)
x5 = np.random.uniform(50, 200, n)
y = 2.3*x1 - 1.8*x2 + 4.2*x3 + 0.7*x4 - 2.1*x5 + np.random.normal(0, 2.5, n)

data = pd.DataFrame({
    "X1":x1,"X2":x2,"X3":x3,"X4":x4,"X5":x5,"Y":y
})
X = data.drop("Y",axis=1)
y = data["Y"]

# ====================== 2. 数据预处理 + 划分数据集 ======================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# 变量名改为小写，符合PEP8规范
x_train, x_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=2026
)

# ====================== 3. 多重共线性检验(VIF方差膨胀因子) ======================
vif_data = pd.DataFrame()
vif_data["变量"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values,i) for i in range(X.shape[1])]
print("="*60)
print("【多重共线性检验 VIF】")
print(vif_data)
print("判定标准：VIF>10 存在严重共线性\n")

# ====================== 4. 三种回归模型对比 ======================
lr = LinearRegression()
lr.fit(x_train, y_train)

ridge = Ridge(alpha=1.0, random_state=2026)
ridge.fit(x_train, y_train)

lasso = Lasso(alpha=0.5, random_state=2026)
lasso.fit(x_train, y_train)

# ====================== 5. 5折交叉验证 ======================
cv_lr = cross_val_score(lr, X_scaled, y, cv=5, scoring="r2")
cv_ridge = cross_val_score(ridge, X_scaled, y, cv=5, scoring="r2")
cv_lasso = cross_val_score(lasso, X_scaled, y, cv=5, scoring="r2")

print("【5折交叉验证 R²】")
print(f"普通线性回归：均值={cv_lr.mean():.4f} 方差={cv_lr.std():.4f}")
print(f"岭回归：均值={cv_ridge.mean():.4f} 方差={cv_ridge.std():.4f}")
print(f"Lasso回归：均值={cv_lasso.mean():.4f} 方差={cv_lasso.std():.4f}\n")

# ====================== 6. 模型预测 + 全套评价指标 ======================
# 函数参数改名，避免和外部变量名冲突
def eval_model(model, name, train_x, test_x, train_y, test_y):
    yp_train = model.predict(train_x)
    yp_test = model.predict(test_x)
    res = {
        "模型":name,
        "训练集R2":r2_score(train_y, yp_train),
        "测试集R2":r2_score(test_y, yp_test),
        "训练集MSE":mean_squared_error(train_y, yp_train),
        "测试集MSE":mean_squared_error(test_y, yp_test),
        "训练集MAE":mean_absolute_error(train_y, yp_train),
        "测试集MAE":mean_absolute_error(test_y, yp_test)
    }
    return res, yp_test

# 调用时参数补全
res_lr, yp_lr = eval_model(lr, "多元线性回归", x_train, x_test, y_train, y_test)
res_ridge, yp_ridge = eval_model(ridge, "岭回归", x_train, x_test, y_train, y_test)
res_lasso, yp_lasso = eval_model(lasso, "Lasso回归", x_train, x_test, y_train, y_test)

eval_df = pd.DataFrame([res_lr, res_ridge, res_lasso])
print("【模型综合评价指标】")
print(eval_df.round(4))
print("="*60)

# ====================== 7. 显著性检验 ======================
X_sm = sm.add_constant(X)
model_sm = sm.OLS(y, X_sm).fit()
print("【回归显著性检验】")
print(model_sm.summary())

# ====================== 8. 高阶绘图 ======================
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

axes[0,0].scatter(y_test, yp_lr, alpha=0.6, color="#1f77b4")
axes[0,0].plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2)
axes[0,0].set_title("真实值 - 预测值拟合图")
axes[0,0].set_xlabel("真实值")
axes[0,0].set_ylabel("预测值")

residual = y_test - yp_lr
sns.histplot(residual, bins=25, kde=True, ax=axes[0,1], color="#ff7f0e")
axes[0,1].set_title("残差正态分布检验")

corr = data.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=axes[1,0])
axes[1,0].set_title("变量相关性热力矩阵")

axes[1,1].scatter(yp_lr, residual, alpha=0.6, color="#2ca02c")
axes[1,1].axhline(y=0, color="red", linestyle="--")
axes[1,1].set_title("残差波动分析(异方差检验)")
axes[1,1].set_xlabel("预测值")
axes[1,1].set_ylabel("残差")

plt.tight_layout()
plt.show()