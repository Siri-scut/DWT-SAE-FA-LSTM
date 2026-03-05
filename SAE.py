import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.regularizers import l1

# 读取 Excel 文件，假设其中包含 IMF 和原始信号数据
file_path = r"p2dwt.xlsx"

# 加载数据
df = pd.read_excel(file_path)

# 指定需要去噪的列
target_columns = ['Residual']  # 替换为您需要去噪的列名
u = df[target_columns].values.T  # 转置为 (K, N)，K 是指定列的数量，N 是信号长度

# SAE 模型定义
def build_autoencoder(input_dim):
    input_layer = Input(shape=(input_dim,))
    # 更深的编码器，并增加 L1 正则化
    encoded = Dense(64, activation='relu')(input_layer)
    encoded = Dense(32, activation='relu')(encoded)
    encoded = Dense(4, activation='relu', activity_regularizer=l1(1e-4))(encoded)  # 更强降维
    # 解码器
    decoded = Dense(32, activation='relu')(encoded)
    decoded = Dense(64, activation='relu')(decoded)
    decoded = Dense(input_dim, activation='linear')(decoded)
    # 构建模型
    autoencoder = Model(input_layer, decoded)
    encoder = Model(input_layer, encoded)
    return autoencoder, encoder

# 训练参数
epochs = 100  # 增加训练次数
batch_size = 128

# 对指定列应用自编码器去噪
denoised_imfs = []
for i, imf in enumerate(u):
    # 归一化到 [-1, 1]
    imf_mean = np.mean(imf)
    imf_range = np.max(imf) - np.min(imf)
    imf_norm = (imf - imf_mean) / imf_range

    # 构建自编码器
    input_dim = imf_norm.shape[0]
    autoencoder, encoder = build_autoencoder(input_dim)

    # 编译模型
    autoencoder.compile(optimizer='adam', loss='mse')

    # 训练自编码器
    autoencoder.fit(imf_norm.reshape(1, -1), imf_norm.reshape(1, -1),
                    epochs=epochs, batch_size=batch_size, verbose=0)

    # 使用自编码器进行去噪
    denoised = autoencoder.predict(imf_norm.reshape(1, -1)).flatten()

    # 反归一化回原始范围
    denoised = denoised * imf_range + imf_mean
    denoised_imfs.append(denoised)

# 转换为 NumPy 数组
denoised_imfs = np.array(denoised_imfs)

# 将去噪后的 IMF 添加到原始数据后面
denoised_columns = [f'Denoised_{col}' for col in target_columns]
denoised_data = pd.DataFrame(denoised_imfs.T, columns=denoised_columns)

# 将 Denoised 列插入到对应的原始列之前
for denoised_col, target_col in zip(denoised_columns, target_columns):
    col_index = df.columns.get_loc(target_col)  # 找到原始列的位置
    df.insert(col_index, denoised_col, denoised_data[denoised_col])  # 插入去噪列到原始列前面

# 保存去噪结果到 Excel
output_path = r"p2sae.xlsx"
df.to_excel(output_path, index=False)
print(f"去噪结果已保存到 {output_path}")

# 可视化指定列的原始和去噪后的对比（保持原图尺寸）
original_figsize = (12, len(target_columns) * 6)  # 保留原图尺寸设置
plt.figure(figsize=original_figsize, dpi=100)  # 绘图时用默认dpi确保显示比例正常

for i, col in enumerate(target_columns):
    plt.subplot(len(target_columns), 1, i + 1)
    plt.plot(df[col], label=f'Original {col}', color='#696969', linewidth=1.5)
    plt.plot(denoised_imfs[i], label=f'Denoised {col}', color='#08519C', linewidth=1.5)
    plt.plot(df[col] - denoised_imfs[i], label=f'Difference {col}', color='#FFB64D', linestyle='--', linewidth=1.2)
    plt.legend(loc='upper right')
    plt.grid()

plt.tight_layout()

# 保存为1000 dpi的JPG文件（保持原图尺寸，仅提高分辨率）
output_image_path = r"saefj.jpg"
plt.savefig(
    output_image_path,
    dpi=1000,  # 分辨率设置为1000 dpi
    format='jpg',
    bbox_inches='tight'  # 保留完整内容，无多余空白
)

# 显示图表（按原图尺寸显示）
plt.show()
