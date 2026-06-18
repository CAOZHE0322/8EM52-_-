import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from catboost import CatBoostRegressor
import tensorflow as tf

# 加载测试集
X_test = np.load('data/X_test.npy')
y_test = np.load('data/y_test.npy')

# 读取最佳模型名称
with open('models/best_model.txt', 'r') as f:
    best_model_name = f.read().strip()

# 根据名称加载对应模型
if best_model_name == 'Linear Regression':
    model = joblib.load('models/linear_model.pkl')
elif best_model_name == 'Decision Tree':
    model = joblib.load('models/tree_model.pkl')
elif best_model_name == 'CatBoost':
    model = CatBoostRegressor()
    model.load_model('models/catboost_model.cbm')
elif best_model_name == 'XGBoost':
    model = joblib.load('models/xgboost_model.pkl')
elif best_model_name == 'Neural Network':
    model = tf.keras.models.load_model('models/nn_model.h5')
else:
    raise ValueError("未知模型")

# 预测并计算指标
y_pred = model.predict(X_test)
if len(y_pred.shape) == 2:
    y_pred = y_pred.flatten()

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("最终测试集评估结果:")
print(f"最佳模型: {best_model_name}")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"R²: {r2:.4f}")

# 可选：保存结果到文件
with open('results/test_results.txt', 'w') as f:
    f.write(f"Best model: {best_model_name}\n")
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"MAE: {mae:.2f}\n")
    f.write(f"R²: {r2:.4f}\n")
    