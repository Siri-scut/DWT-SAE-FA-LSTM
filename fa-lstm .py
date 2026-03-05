import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ------------------ 萤火虫算法优化器 ------------------
class FireflyAlgorithm:
    def __init__(self, obj_func, dim, lb, ub, n_fireflies=20, max_iter=50, alpha=0.2, beta0=1, gamma=1):
        self.obj_func = obj_func
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.n_fireflies = n_fireflies
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta0 = beta0
        self.gamma = gamma

    def optimize(self):
        fireflies = np.random.uniform(self.lb, self.ub, (self.n_fireflies, self.dim))
        fitness = np.array([self.obj_func(f) for f in fireflies])
        best_idx = np.argmin(fitness)
        best_firefly = fireflies[best_idx]
        best_score = fitness[best_idx]

        for t in range(self.max_iter):
            for i in range(self.n_fireflies):
                for j in range(self.n_fireflies):
                    if fitness[j] < fitness[i]:
                        r = np.linalg.norm(fireflies[i] - fireflies[j])
                        beta = self.beta0 * np.exp(-self.gamma * r ** 2)
                        fireflies[i] = fireflies[i] + beta * (fireflies[j] - fireflies[i]) + \
                                       self.alpha * (np.random.rand(self.dim) - 0.5)
                        fireflies[i] = np.clip(fireflies[i], self.lb, self.ub)
                        fitness[i] = self.obj_func(fireflies[i])

            best_idx = np.argmin(fitness)
            if fitness[best_idx] < best_score:
                best_firefly = fireflies[best_idx]
                best_score = fitness[best_idx]
        return best_firefly, best_score

# ------------------ 评估指标 ------------------
def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return rmse, mae, mape

# ------------------ 数据加载与划分 ------------------
# 加载数据
data = pd.read_excel('test12.xlsx', header=0)
X = data.iloc[:, 1:-1].values
y = data.iloc[:, -1].values

# 顺序划分数据集：70%训练集，15%验证集，15%测试集
n_total = len(X)
n_train = int(n_total * 0.70)
n_val = int(n_total * 0.15)
n_test = n_total - n_train - n_val

X_train = X[:n_train]
y_train = y[:n_train]

X_val = X[n_train:n_train + n_val]
y_val = y[n_train:n_train + n_val]

X_test = X[n_train + n_val:]
y_test = y[n_train + n_val:]

# ------------------ 数据归一化 ------------------
x_scaler = StandardScaler()
X_train = x_scaler.fit_transform(X_train)
X_val = x_scaler.transform(X_val)
X_test = x_scaler.transform(X_test)

y_scaler = StandardScaler()
y_train = y_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
y_val = y_scaler.transform(y_val.reshape(-1, 1)).flatten()
y_test = y_scaler.transform(y_test.reshape(-1, 1)).flatten()

# 调整为LSTM三维输入：[samples, time_steps, features]
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_val = X_val.reshape((X_val.shape[0], 1, X_val.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# ------------------ 目标函数 ------------------
def objective_function(params):
    units = int(params[0])
    learning_rate = params[1]
    dropout_rate = params[2]

    model = Sequential()
    model.add(LSTM(units, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1))

    optimizer = Adam(learning_rate=learning_rate)
    model.compile(loss='mse', optimizer=optimizer)

    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_val, y_val), verbose=0,
              callbacks=[early_stopping])

    preds = model.predict(X_val).flatten()
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    return rmse

# ------------------ 萤火虫优化超参数 ------------------
fa = FireflyAlgorithm(
    obj_func=objective_function,
    dim=3,
    lb=np.array([10, 0.0001, 0.2]),
    ub=np.array([100, 0.01, 0.5]),
    n_fireflies=5,
    max_iter=10
)

best_params, best_score = fa.optimize()
best_units = int(best_params[0])
best_learning_rate = best_params[1]
best_dropout_rate = best_params[2]

print("最佳参数:")
print(f"units: {best_units}, learning_rate: {best_learning_rate:.5f}, dropout_rate: {best_dropout_rate:.2f}")

# ------------------ 使用最佳参数训练最终模型 ------------------
# 合并训练集和验证集
X_full_train = np.vstack((X_train, X_val))
y_full_train = np.hstack((y_train, y_val))

model = Sequential()
model.add(LSTM(best_units, input_shape=(X_full_train.shape[1], X_full_train.shape[2])))
model.add(Dropout(best_dropout_rate))
model.add(Dense(1))

optimizer = Adam(learning_rate=best_learning_rate)
model.compile(loss='mse', optimizer=optimizer)

early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

model.fit(X_full_train, y_full_train, epochs=50, batch_size=32, validation_data=(X_val, y_val), verbose=0,
          callbacks=[early_stopping])

# ------------------ 测试集预测与评估 ------------------
y_pred = model.predict(X_test).flatten()
y_pred_inv = y_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
y_test_inv = y_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

rmse, mae, mape = calculate_metrics(y_test_inv, y_pred_inv)
print(f"测试集RMSE: {rmse:.4f}")
print(f"测试集MAE: {mae:.4f}")
print(f"测试集MAPE: {mape:.2f}%")

# ------------------ 拟合图（仅修改保存的dpi） ------------------
plt.figure(figsize=(10, 6))  # 保持原始尺寸
# 保持原始配色和样式
plt.plot(y_test_inv, label='True', marker='o', color='#4682B4', linestyle='-', linewidth=2)
plt.plot(y_pred_inv, label='Predicted', marker='x', color='#ADD8E6', linestyle='--', linewidth=2)
plt.title('LSTM Prediction vs True Value (Test Set)')
plt.xlabel('Sample Index')
plt.ylabel('Target Value')
plt.legend()
plt.grid()
plt.tight_layout()

# 保存图片：仅添加dpi=1000参数，其他保持不变
plt.savefig(
    'lstm_prediction_vs_true.jpg',  # 保存路径可根据需要修改
    dpi=1000,  # 仅修改此处为1000 dpi
    format='jpg'
)

plt.show()