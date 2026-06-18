import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

# 创建图片保存目录
figures_dir = 'figures'
os.makedirs(figures_dir, exist_ok=True)

# 1. 加载原始数据并进行特征工程（与 train.py 保持一致）
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
raw_path = os.path.join(project_root, 'raw', 'cancer_reg.csv')
df = pd.read_csv(raw_path)

df['State'] = df['Geography'].apply(lambda x: x.split(', ')[-1] if ', ' in x else x)
df.drop(['Geography', 'binnedInc'], axis=1, inplace=True)

X = df.drop('TARGET_deathRate', axis=1)
y = df['TARGET_deathRate']

# 划分训练集、验证集、测试集（与 train.py 相同的随机种子和比例）
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

# 2. 加载预处理器（已在 train.py 中保存）
preprocessor = joblib.load('models/preprocessor.pkl')
X_train_prep = preprocessor.transform(X_train)  # 注意：只 transform，不 fit

# 获取特征名称
feature_names = preprocessor.get_feature_names_out()

# ========== 线性回归可视化 ==========
lr = joblib.load('models/linear_model.pkl')
y_train_pred = lr.predict(X_train_prep)

# 系数图
coefs = lr.coef_
sorted_idx = np.argsort(np.abs(coefs))[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_coefs = coefs[sorted_idx]
plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_coefs)), sorted_coefs, align='center')
plt.yticks(range(len(sorted_coefs)), sorted_names)
plt.xlabel('Coefficient Value')
plt.title('Top 20 Feature Coefficients (Linear Regression)')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'coefficients.png'), dpi=150)
plt.close()

# 散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_train, y_train_pred, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted (Training Set)')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'pred_vs_true.png'), dpi=150)
plt.close()

# 残差直方图
residuals = y_train - y_train_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'residuals_hist.png'), dpi=150)
plt.close()
print("线性回归图片已生成")

# ========== 决策树可视化 ==========
dt = joblib.load('models/tree_model.pkl')
plt.figure(figsize=(30, 20))
plot_tree(dt, feature_names=feature_names, filled=True, rounded=True, max_depth=3, fontsize=8)
plt.title('Decision Tree Structure (First 3 Levels)')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'decision_tree.png'), dpi=150, bbox_inches='tight')
plt.close()
print("决策树图片已生成")

# ========== CatBoost 特征重要性 ==========
cb = CatBoostRegressor()
cb.load_model('models/catboost_model.cbm')
importance_cb = cb.get_feature_importance()
sorted_idx_cb = np.argsort(importance_cb)[::-1][:20]
sorted_names_cb = [feature_names[i] for i in sorted_idx_cb]
sorted_importance_cb = importance_cb[sorted_idx_cb]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importance_cb)), sorted_importance_cb, align='center', color='skyblue')
plt.yticks(range(len(sorted_importance_cb)), sorted_names_cb)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importance (CatBoost)')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'catboost_importance.png'), dpi=150)
plt.close()
print("CatBoost 特征重要性图已生成")

# ========== XGBoost 特征重要性 ==========
xgb = joblib.load('models/xgboost_model.pkl')
importance_xgb = xgb.feature_importances_
sorted_idx_xgb = np.argsort(importance_xgb)[::-1][:20]
sorted_names_xgb = [feature_names[i] for i in sorted_idx_xgb]
sorted_importance_xgb = importance_xgb[sorted_idx_xgb]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importance_xgb)), sorted_importance_xgb, align='center', color='lightcoral')
plt.yticks(range(len(sorted_importance_xgb)), sorted_names_xgb)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importance (XGBoost)')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'xgboost_importance.png'), dpi=150)
plt.close()
print("XGBoost 特征重要性图已生成")

# 在 visualize.py 中，神经网络学习曲线部分替换为：
if os.path.exists('models/history.pkl'):
    history_dict = joblib.load('models/history.pkl')
    plt.figure(figsize=(12, 4))
    plt.subplot(1,2,1)
    plt.plot(history_dict['loss'], label='Training Loss')
    plt.plot(history_dict['val_loss'], label='Validation Loss')
    # ... 其余绘图代码同前
    plt.savefig('figures/nn_learning_curves.png')
else:
    print("未找到 history.pkl，请先运行 train.py 保存训练历史。")
# ========== 神经网络权重直方图 ==========
try:
    from tensorflow import keras
    nn = keras.models.load_model('models/nn_model.h5', compile=False)
    first_layer_weights = nn.layers[0].get_weights()[0]
    plt.figure(figsize=(10, 6))
    plt.hist(first_layer_weights.flatten(), bins=50, alpha=0.7, color='green')
    plt.xlabel('Weight Value')
    plt.ylabel('Frequency')
    plt.title('Histogram of First Layer Weights (Neural Network)')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'nn_weight_histogram.png'), dpi=150)
    plt.close()
    print("神经网络权重直方图已生成")
except Exception as e:
    print(f"神经网络可视化失败: {e}")

print("所有可视化图片已保存到 figures/ 文件夹")