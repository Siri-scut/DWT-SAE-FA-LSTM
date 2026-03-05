import numpy as np
import pandas as pd
from PyEMD import EMD
import matplotlib.pyplot as plt

# ------------------------ Step 1: 读取数据 ------------------------
# 假设你的时间序列在一个Excel文件的某一列（例如：'load_data.xlsx'中的'series'列）
df = pd.read_excel("reversed_ssec.xlsx")  # 确保文件和脚本在同一目录，或给出绝对路径
signal = df['load'].values  # 替换成你实际的数据列名

# ------------------------ Step 2: 执行EMD分解 ------------------------
emd = EMD()
imfs = emd.emd(signal)

# ------------------------ Step 3: 将IMF保存到Excel ------------------------
# 将每个 IMF 分量组织成 DataFrame
imf_df = pd.DataFrame(imfs.T)  # 每一列是一个IMF
imf_df.columns = [f'IMF_{i+1}' for i in range(imf_df.shape[1])]

# 保存为新的 Excel 文件
imf_df.to_excel("decomposed_imfs.xlsx", index=False)

print("IMF分解完成并保存至 'decomposed_imfs.xlsx' 文件。")

# ------------------------ Step 4: 可选 - 绘图查看IMF ------------------------
plt.figure(figsize=(10, 8))
n_imfs = imfs.shape[0]
for i in range(n_imfs):
    plt.subplot(n_imfs, 1, i+1)
    plt.plot(imfs[i], 'g')
    plt.title(f'IMF {i+1}')
    plt.tight_layout()
plt.show()
