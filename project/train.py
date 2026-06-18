import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import datetime
from tensorflow.keras.callbacks import TensorBoard,EarlyStopping
from tensorflow.keras.callbacks import Callback
# 创建日志目录（按时间命名）
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

# 训练时加入回调

# 创建必要的目录
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# 获取当前脚本所在目录（假设脚本在 project/ 下）
script_dir = os.path.dirname(os.path.abspath(__file__))
# 项目根目录是脚本目录的上一级（因为 project 在 Test 下）
project_root = os.path.dirname(script_dir)
# 构建 raw 文件的完整路径
raw_path = os.path.join(project_root, 'raw', 'cancer_reg.csv')
df = pd.read_csv(raw_path)


# -------------------- 1. 加载数据 --------------------


# 特征工程：从 Geography 提取 State，删除冗余列
df['State'] = df['Geography'].apply(lambda x: x.split(', ')[-1] if ', ' in x else x)
df.drop(['Geography', 'binnedInc'], axis=1, inplace=True)

X = df.drop('TARGET_deathRate', axis=1)
y = df['TARGET_deathRate']

# -------------------- 2. 划分训练集、验证集、测试集 --------------------
# 先分出测试集（20%），剩余80%用于训练+验证
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 再从剩余中分出验证集（占原始数据的20%），即验证集占 X_temp 的 25%
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")
os.makedirs('models', exist_ok=True)
# 定义数值列和类别列
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()   # 注意是 include
cat_cols = ['State']

# 数值流水线
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# 类别流水线
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 预处理器
preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])
# 保存预处理对象
joblib.dump(preprocessor, 'models/preprocessor.pkl')
# -------------------- 3. 定义并拟合预处理流水线 --------------------
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = ['State']

num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# 只在训练集上拟合
X_train_prep = preprocessor.fit_transform(X_train)
X_val_prep = preprocessor.transform(X_val)
X_test_prep = preprocessor.transform(X_test)

# 保存预处理对象，供 valid.py 和 test.py 使用
joblib.dump(preprocessor, 'models/preprocessor.pkl')

# 保存验证集和测试集（已经预处理，但为保险可保存原始索引）
np.save('data/X_val.npy', X_val_prep)
np.save('data/y_val.npy', y_val.values)
np.save('data/X_test.npy', X_test_prep)
np.save('data/y_test.npy', y_test.values)

# -------------------- 4. 训练并保存所有模型 --------------------
# 获取特征名称（用于后续特征重要性）
num_features = preprocessor.named_transformers_['num'].get_feature_names_out(num_cols)
cat_features = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_cols)
feature_names = np.concatenate([num_features, cat_features])

# 4.1 线性回归
lr = LinearRegression()
lr.fit(X_train_prep, y_train)
joblib.dump(lr, 'models/linear_model.pkl')

# 4.2 决策树
dt = DecisionTreeRegressor(max_depth=5, random_state=42)
dt.fit(X_train_prep, y_train)
joblib.dump(dt, 'models/tree_model.pkl')

# 4.3 CatBoost
cb = CatBoostRegressor(iterations=500, learning_rate=0.1, depth=6, verbose=0, random_seed=42)
cb.fit(X_train_prep, y_train)
cb.save_model('models/catboost_model.cbm')
# 也可以用 joblib 保存，但 CatBoost 有专用方法

# 4.4 XGBoost
xgb = XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=6, random_state=42, verbosity=0)
xgb.fit(X_train_prep, y_train)
joblib.dump(xgb, 'models/xgboost_model.pkl')

# 4.5 神经网络

# ========== 神经网络训练 ==========
print(f"X_train_prep shape: {X_train_prep.shape}")
print(f"X_val_prep shape: {X_val_prep.shape}")

print("\n开始构建神经网络...")
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(X_train_prep.shape[1],), name='hidden1'),
    layers.Dropout(0.2),
    layers.Dense(64, activation='relu', name='hidden2'),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu', name='hidden3'),
    layers.Dense(1, name='output')
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# TensorBoard 回调 (histogram_freq=1 记录权重直方图)
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_cb = TensorBoard(log_dir=log_dir, histogram_freq=1)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

print("开始训练神经网络...")
history = model.fit(
    X_train_prep, y_train,
    validation_data=(X_val_prep, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[tensorboard_cb, early_stop],
    verbose=1
)
model.save('models/nn_model.keras')          # 推荐 .keras 格式
joblib.dump(history.history, 'models/history.pkl')
print("神经网络训练完成")
# ========== 线性回归可视化 ==========
import matplotlib.pyplot as plt
import os

# 创建保存图片的文件夹
figures_dir = 'figures'
os.makedirs(figures_dir, exist_ok=True)

# 获取预处理后的特征名称（重要！因为原始特征经过了 One-Hot 编码和缩放）
feature_names = preprocessor.get_feature_names_out()
# 线性回归模型系数（已经在前面训练好了，变量名为 lr）
coefs = lr.coef_

# 1. 系数条形图（取绝对值最大的20个特征）
sorted_idx = np.argsort(np.abs(coefs))[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_coefs = coefs[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_coefs)), sorted_coefs, align='center')
plt.yticks(range(len(sorted_coefs)), sorted_names)
plt.xlabel('Coefficient Value')
plt.title('Top 20 Feature Coefficients in Linear Regression')
plt.tight_layout()
coef_plot_path = os.path.join(figures_dir, 'coefficients.png')
plt.savefig(coef_plot_path, dpi=150)
plt.close()
print(f"系数图已保存至 {coef_plot_path}")

# 2. 预测值 vs 真实值散点图（使用训练集）
y_train_pred = lr.predict(X_train_prep)
plt.figure(figsize=(8, 8))
plt.scatter(y_train, y_train_pred, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted Values (Training Set)')
plt.tight_layout()
scatter_path = os.path.join(figures_dir, 'pred_vs_true.png')
plt.savefig(scatter_path, dpi=150)
plt.close()
print(f"散点图已保存至 {scatter_path}")

# 3. 残差分布直方图
residuals = y_train - y_train_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals')
plt.tight_layout()
resid_path = os.path.join(figures_dir, 'residuals_hist.png')
plt.savefig(resid_path, dpi=150)
plt.close()
print(f"残差直方图已保存至 {resid_path}")
# ========== 决策树可视化 ==========
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# 获取决策树模型（假设您的 Pipeline 变量名为 dt_pipeline）
dt_model = dt.named_steps['regressor']

# 获取预处理后的特征名称（已经在 preprocessor 中定义）
feature_names = preprocessor.get_feature_names_out()

plt.figure(figsize=(30, 20))
plot_tree(dt_model, 
          feature_names=feature_names, 
          filled=True, 
          rounded=True, 
          max_depth=3,  # 只显示前3层，避免图片过大
          fontsize=8)
plt.title('Decision Tree Structure (First 3 Levels)')
plt.tight_layout()
tree_path = os.path.join(figures_dir, 'decision_tree.png')
plt.savefig(tree_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"决策树图已保存至 {tree_path}")
# ========== CatBoost 特征重要性 ==========
# 获取 CatBoost 模型（假设变量名为 cb）
cb_model = cb.named_steps['regressor']
importance_cb = cb_model.get_feature_importance()
sorted_idx_cb = np.argsort(importance_cb)[::-1][:20]  # 取前20
sorted_names_cb = [feature_names[i] for i in sorted_idx_cb]
sorted_importance_cb = importance_cb[sorted_idx_cb]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importance_cb)), sorted_importance_cb, align='center', color='skyblue')
plt.yticks(range(len(sorted_importance_cb)), sorted_names_cb)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importance (CatBoost)')
plt.tight_layout()
cb_importance_path = os.path.join(figures_dir, 'catboost_importance.png')
plt.savefig(cb_importance_path, dpi=150)
plt.close()
print(f"CatBoost 特征重要性图已保存至 {cb_importance_path}")
# ========== XGBoost 特征重要性 ==========
# 获取 XGBoost 模型（假设变量名为 xgb_model）
xgb_model = xgb.named_steps['regressor']
importance_xgb = xgb_model.feature_importances_
sorted_idx_xgb = np.argsort(importance_xgb)[::-1][:20]
sorted_names_xgb = [feature_names[i] for i in sorted_idx_xgb]
sorted_importance_xgb = importance_xgb[sorted_idx_xgb]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importance_xgb)), sorted_importance_xgb, align='center', color='lightcoral')
plt.yticks(range(len(sorted_importance_xgb)), sorted_names_xgb)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importance (XGBoost)')
plt.tight_layout()
xgb_importance_path = os.path.join(figures_dir, 'xgboost_importance.png')
plt.savefig(xgb_importance_path, dpi=150)
plt.close()
print(f"XGBoost 特征重要性图已保存至 {xgb_importance_path}")
# ========== 神经网络学习曲线 ==========
# 注意：history 变量是在 model.fit() 时返回的，请确保在训练后立即使用
# 如果已经重新运行过，可以重新训练或加载历史记录

# 假设 history 变量存在
if 'history' in locals():
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss (MSE) over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('MAE over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    
    plt.tight_layout()
    learning_curve_path = os.path.join(figures_dir, 'nn_learning_curves.png')
    plt.savefig(learning_curve_path, dpi=150)
    plt.close()
    print(f"神经网络学习曲线已保存至 {learning_curve_path}")
else:
    print("未找到 history 变量，请确保神经网络训练后保存了 history。")

# ========== 神经网络权重直方图 ==========
# 获取第一层的权重
if 'model' in locals():
    first_layer_weights = model.layers[0].get_weights()[0]  # shape (input_dim, 128)
    plt.figure(figsize=(10, 6))
    plt.hist(first_layer_weights.flatten(), bins=50, alpha=0.7, color='green')
    plt.xlabel('Weight Value')
    plt.ylabel('Frequency')
    plt.title('Histogram of First Layer Weights (Neural Network)')
    plt.tight_layout()
    weight_hist_path = os.path.join(figures_dir, 'nn_weight_histogram.png')
    plt.savefig(weight_hist_path, dpi=150)
    plt.close()
    print(f"神经网络权重直方图已保存至 {weight_hist_path}")
else:
    print("未找到 model 变量，请确保神经网络模型已训练并保存。")