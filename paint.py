import pandas as pd
import matplotlib.pyplot as plt

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']

# 读取文件
excel_file = pd.ExcelFile('new2.xlsx')

# 获取指定工作表中的数据
df = excel_file.parse('Sheet1')

# 定义特征及其对应的英文名称和单位
features_info = {
    '气压（pa）': ('Pressure', 'pa'),
    '相对湿度（%）': ('Relative Humidity', '%'),
    '10米风速': ('10m Wind Speed', 'm/s'),
    '10米风向': ('10m Wind Direction', '°'),
    '湿度': ('Humidity', 'g/m³'),
    '辐照强度': ('Irradiance Intensity', 'W/m²'),
    '100米风速': ('100m Wind Speed', 'm/s'),
    '100米风向': ('100m Wind Direction', '°'),
    '出力': ('Output', 'KW')
}

# 遍历每个特征绘制趋势图
for feature, (feature_en, unit) in features_info.items():
    plt.figure(figsize=(12, 6))
    plt.plot(df['date'], df[feature], label=feature_en)

    # 添加英文标题和标签
    plt.title(f'{feature_en} Trend Chart')
    plt.xlabel('Date')
    plt.ylabel(f'{feature_en} ({unit})')
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)

    # 显示图形
    plt.show()