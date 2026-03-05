import numpy as np
import pandas as pd
import pywt
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'Times New Roman'

# 加载股指数据
file_path = r"p2.xlsx"  # 替换为您的文件路径
data = pd.read_excel(file_path)

# 假设第一列为日期，最后一列为收盘价
dates = pd.to_datetime(data.iloc[:, 0])
close_prices = data.iloc[:, -1].values

# 使用离散小波变换（DWT）提取低频分量和高频分量
def dwt_decompose(signal, wavelet, level):
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    low_freq = coeffs[0]  # 低频分量
    high_freqs = coeffs[1:]  # 高频分量
    return low_freq, high_freqs

# 重构低频和高频分量
def reconstruct_signal(low_freq, high_freqs, wavelet):
    low_reconstructed = pywt.waverec([low_freq] + [np.zeros_like(hf) for hf in high_freqs], wavelet)
    high_reconstructed = pywt.waverec([np.zeros_like(low_freq)] + high_freqs, wavelet)
    return low_reconstructed[:len(close_prices)], high_reconstructed[:len(close_prices)]

# 参数设置
wavelet = 'db4'  # 小波基函数
max_level = pywt.dwt_max_level(len(close_prices), pywt.Wavelet(wavelet).dec_len)
level = min(3, max_level)  # 设置分解层数

# 小波分解
low_freq, high_freqs = dwt_decompose(close_prices, wavelet, level)

# 重构低频和高频分量
trend, residual = reconstruct_signal(low_freq, high_freqs, wavelet)

# 保存低频和高频数据到Excel文件
low_high_data = pd.DataFrame({
    'Date': dates,
    'Trend': trend,
    'Residual': residual
})
output_data_path = r"p2dwt.xlsx"
low_high_data.to_excel(output_data_path, index=False)

# 优化可视化部分（保持原图尺寸比例不变）
original_figsize = (16, 12)  # 原图尺寸（英寸）
plt.figure(figsize=original_figsize, dpi=120)  # 保持原图显示尺寸和清晰度

# 原始数据
plt.subplot(3, 1, 1)
plt.plot(dates, close_prices, label="Original Data", color="blue", linewidth=2)
plt.fill_between(dates, close_prices, color="blue", alpha=0.1)
plt.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.7)
plt.legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.62, 1), ncol=3)
plt.gca().set_xticklabels([])

# 趋势（低频分量）
plt.subplot(3, 1, 2)
plt.plot(dates, trend, label="Trend (Low-Frequency Component)", color="green", linewidth=2)
plt.scatter(dates[::len(dates)//10], trend[::len(dates)//10], color="darkgreen", s=20, alpha=0.8)
plt.fill_between(dates, trend, color="green", alpha=0.1)
plt.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.7)
plt.legend(fontsize=12, loc='upper center', bbox_to_anchor=(0.5, 1), ncol=3)
plt.gca().set_xticklabels([])

# 残差（高频分量）
plt.subplot(3, 1, 3)
plt.plot(dates, residual, label="Residual (High-Frequency Component)", color="red", linewidth=2)
plt.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.8, label="Zero Line")
plt.fill_between(dates, residual, where=residual > 0, color="red", alpha=0.3, label="Positive Residuals")
plt.fill_between(dates, residual, where=residual < 0, color="blue", alpha=0.3, label="Negative Residuals")
plt.xticks(fontsize=13)
plt.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.7)
plt.legend(fontsize=12, loc='upper center', bbox_to_anchor=(0.5, 1), ncol=4)

# 调整布局
plt.tight_layout()

# 保存为1000 dpi的JPG文件（保持原图尺寸比例，仅提高分辨率）
output_image_path = r"dwtfj.jpg"
plt.savefig(
    output_image_path,
    dpi=1000,  # 分辨率提升至1000 dpi
    format='jpg',
    bbox_inches='tight'  # 保留原图内容布局
)

# 显示图表（按原图尺寸显示）
plt.show()
