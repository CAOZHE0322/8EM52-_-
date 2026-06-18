import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from catboost import CatBoostRegressor
import tensorflow as tf

# 加载验证集
X_val = np.load('data/X_val.npy')
y_val = np.load('data/y_val.npy')

# 加载模型
lr = joblib.load('models/linear_model.pkl')
dt = joblib.load('models/tree_model.pkl')
cb = CatBoostRegressor()
cb.load_model('models/catboost_model.cbm')
xgb_model = joblib.load('models/xgboost_model.pkl')
nn = tf.keras.models.load_model('models/nn_model.keras')

models = {
    'Linear Regression': lr,
    'Decision Tree': dt,
    'CatBoost': cb,
    'XGBoost': xgb_model,
    'Neural Network': nn
}

# 评估函数
def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    if len(y_pred.shape) == 2:
        y_pred = y_pred.flatten()
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    return rmse, mae, r2

# 计算所有模型在验证集上的指标
results = []
for name, model in models.items():
    rmse, mae, r2 = evaluate_model(model, X_val, y_val)
    results.append([name, rmse, mae, r2])

# 输出表格
df_results = pd.DataFrame(results, columns=['Model', 'RMSE', 'MAE', 'R2'])
print(df_results.to_string(index=False))

# 选出最佳模型（以RMSE最小为准）
best_model_idx = np.argmin(df_results['RMSE'].values)
best_model_name = df_results.iloc[best_model_idx]['Model']
print(f"\n最佳模型: {best_model_name}")

# 保存最佳模型名称供 test.py 使用
with open('models/best_model.txt', 'w') as f:
    f.write(best_model_name)