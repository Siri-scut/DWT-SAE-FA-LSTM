import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller

# 读取文件
excel_file = pd.ExcelFile('p2.xlsx')

# 获取指定工作表中的数据
df = excel_file.parse('Sheet1')

# 排除日期列
columns_to_analyze = df.columns[1:]

# 计算基本统计量
stats = df[columns_to_analyze].agg(['std','mean','max','min','skew','kurt','median']).T.reset_index(names='特征')

# 进行 ADF 检验并获取 p 值
adf_p_values = []
for col in columns_to_analyze:
    result = adfuller(df[col])
    adf_p_values.append(result[1])

# 添加 ADF 检验结果
stats['ADF检验p值'] = adf_p_values
stats['是否平稳'] = stats['ADF检验p值'] < 0.05

# 设置输出格式以显示全量数据
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

# 输出结果
print(stats[['特征','std','mean','max','min','skew','kurt','median','ADF检验p值','是否平稳']])