import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from sklearn.preprocessing import MinMaxScaler

# ----------------------- Step 1: 读取并预处理负荷数据 -----------------------
# 假设Excel文件名为 "load_data.xlsx"，列名为 "load"
df = pd.read_excel("xj1(1)dwt.xlsx")
original_data = df['Residual'].values.reshape(-1, 1)  # 替换列名为你自己的

# 归一化数据
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(original_data)

# ----------------------- Step 2: 添加高斯噪声 -----------------------
noise_factor = 0.1
noisy_data = data_scaled + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=data_scaled.shape)
noisy_data = np.clip(noisy_data, 0., 1.)  # 保证数据在 [0, 1]

# ----------------------- Step 3: 构建自动编码器模型 -----------------------
input_dim = data_scaled.shape[1]
input_layer = Input(shape=(input_dim,))
encoded = Dense(32, activation='relu')(input_layer)
encoded = Dense(16, activation='relu')(encoded)
decoded = Dense(32, activation='relu')(encoded)
output_layer = Dense(input_dim, activation='sigmoid')(decoded)

autoencoder = Model(inputs=input_layer, outputs=output_layer)
autoencoder.compile(optimizer='adam', loss='mse')

# ----------------------- Step 4: 模型训练 -----------------------
autoencoder.fit(noisy_data, data_scaled, epochs=100, batch_size=32, shuffle=True, verbose=1)

# ----------------------- Step 5: 去噪处理 -----------------------
denoised_data = autoencoder.predict(noisy_data)
denoised_data = scaler.inverse_transform(denoised_data)

# ----------------------- Step 6: 保存结果到Excel -----------------------
result_df = pd.DataFrame({
    'Denoised': denoised_data.flatten()
})

result_df.to_excel("xj1ae.xlsx", index=False)
print("去噪完成，文件已保存")
