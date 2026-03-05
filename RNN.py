import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.optimizers import Adam

# ------------------ 自定义MAPE函数 ------------------
def mean_absolute_percentage_error(y_true, y_pred, epsilon=1e-6):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100

# ------------------ 加载数据 ------------------
file_path = "test12.xlsx"  # 替换为你的文件路径
data = pd.read_excel(file_path)

# 假设最后一列是目标，其余为特征
X = data.iloc[:, 1:-1].values
y = data.iloc[:, -1].values

# ------------------ 数据划分（8.5:1.5） ------------------
split_idx = int(len(X) * 0.85)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# ------------------ 数据归一化 ------------------
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))

# ------------------ RNN要求输入为3D: [samples, time_steps, features] ------------------
X_train_scaled = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_scaled = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# ------------------ 构建并训练RNN模型 ------------------
model = Sequential([
    SimpleRNN(64, input_shape=(X_train_scaled.shape[1], X_train_scaled.shape[2]), return_sequences=False),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

history = model.fit(
    X_train_scaled, y_train_scaled,
    epochs=50, batch_size=32,
    validation_split=0.1,
    verbose=1
)

# ------------------ 预测与反归一化 ------------------
y_pred_scaled = model.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test = scaler_y.inverse_transform(y_test_scaled)

# ------------------ 评估指标 ------------------
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print("测试集评估指标：")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"MAPE: {mape:.2f}%")

# ------------------ 拟合结果可视化 ------------------
plt.figure(figsize=(10, 6))
plt.plot(y_test, label='True', marker='o', linestyle='-')
plt.plot(y_pred, label='Predict', marker='x', linestyle='--')
plt.ylabel('load')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
