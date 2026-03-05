import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from pyswarm import pso  # 粒子群优化器

# ------------------ 自定义MAPE ------------------
def mean_absolute_percentage_error(y_true, y_pred, epsilon=1e-6):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100

# ------------------ 数据加载与处理 ------------------
file_path = r"test12.xlsx"
data = pd.read_excel(file_path)

target_col = data.columns[-1]
feature_cols = data.columns[1:-1]
X = data[feature_cols].values
y = data[target_col].values

# 数据集划分
total_samples = len(y)
train_end = int(total_samples * 0.7)
val_end = int(total_samples * 0.85)

X_train = X[:train_end]
y_train = y[:train_end]

X_val = X[train_end:val_end]
y_val = y[train_end:val_end]

X_test = X[val_end:]
y_test = y[val_end:]

# 数据归一化
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled = scaler_X.transform(X_val)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))

# LSTM 输入形状调整为 3D
X_train_scaled = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_val_scaled = X_val_scaled.reshape((X_val_scaled.shape[0], 1, X_val_scaled.shape[1]))
X_test_scaled = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# ------------------ LSTM 模型构建函数 ------------------
def build_and_train_model(params):
    units = int(params[0])  # LSTM 单元数
    lr = params[1]          # 学习率
    dropout = params[2]     # Dropout 比例

    model = Sequential([
        LSTM(units, input_shape=(X_train_scaled.shape[1], X_train_scaled.shape[2]), return_sequences=False),
        Dense(32, activation='relu'),
        Dropout(dropout),
        Dense(1)
    ])

    model.compile(optimizer=Adam(learning_rate=lr), loss='mse')

    history = model.fit(
        X_train_scaled, y_train_scaled,
        validation_data=(X_val_scaled, y_val_scaled),
        epochs=30,
        batch_size=32,
        verbose=0
    )

    val_pred = model.predict(X_val_scaled)
    val_pred = scaler_y.inverse_transform(val_pred)
    y_val_true = scaler_y.inverse_transform(y_val_scaled)

    return mean_squared_error(y_val_true, val_pred)  # PSO目标函数最小化MSE

# ------------------ PSO优化超参数 ------------------
lb = [10, 0.0001, 0.2]  # [最小单元数, 最小学习率, 最小Dropout]
ub = [100, 0.01, 0.5]   # [最大单元数, 最大学习率, 最大Dropout]

# 使用粒子群算法优化
best_params, best_score = pso(build_and_train_model, lb, ub, swarmsize=10, maxiter=10)
best_units = int(best_params[0])
best_lr = best_params[1]
best_dropout = best_params[2]

print(f"最佳参数：units={best_units}, lr={best_lr}, dropout={best_dropout}")

# ------------------ 使用最佳参数训练最终模型 ------------------
model = Sequential([
    LSTM(best_units, input_shape=(X_train_scaled.shape[1], X_train_scaled.shape[2]), return_sequences=False),
    Dense(32, activation='relu'),
    Dropout(best_dropout),
    Dense(1)
])
model.compile(optimizer=Adam(learning_rate=best_lr), loss='mse')

history = model.fit(
    X_train_scaled, y_train_scaled,
    validation_data=(X_val_scaled, y_val_scaled),
    epochs=50,
    batch_size=32,
    verbose=1
)

# ------------------ 测试集预测与评估 ------------------
y_pred_scaled = model.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test = scaler_y.inverse_transform(y_test_scaled)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print("测试集评估指标:")
print(f"RMSE: {rmse}")
print(f"MAE: {mae}")
print(f"MAPE: {mape:.2f}%")

# ------------------ 可视化结果 ------------------
plt.figure(figsize=(10, 6))
plt.plot(y_test, label='True', linestyle='-')
plt.plot(y_pred, label='Predicted', linestyle='--')
plt.title('Test Set Prediction')
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Curve')
plt.legend()
plt.grid()
plt.show()
