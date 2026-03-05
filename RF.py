import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler

# ------------------ 自定义MAPE函数 ------------------
def mean_absolute_percentage_error(y_true, y_pred, epsilon=1e-6):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100

# ------------------ 加载数据 ------------------
file_path = "test12.xlsx"  # 替换为你的文件名
data = pd.read_excel(file_path)

# 假设最后一列是目标，其余为特征
X = data.iloc[:, 1:-1].values
y = data.iloc[:, -1].values

# ------------------ 数据划分（8.5:1.5） ------------------
split_idx = int(len(X) * 0.85)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# 可选：对特征进行归一化（建议）
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------ 构建并训练随机森林模型 ------------------
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train_scaled, y_train)

# ------------------ 预测与评估 ------------------
y_pred = model.predict(X_test_scaled)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print("测试集评估指标：")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"MAPE: {mape:.2f}%")

# ------------------ 可视化结果 ------------------
plt.figure(figsize=(10, 6))
plt.plot(y_test, label='True', marker='o', linestyle='-')
plt.plot(y_pred, label='Predict', marker='x', linestyle='--')
plt.ylabel('负荷')
plt.legend()
plt.grid(True)
plt.show()
