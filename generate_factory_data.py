#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模拟机械加工厂区用电负荷数据生成器

生成特征：
  - 工作日 vs 休息日用电模式差异
  - 设备启停冲击负荷
  - 峰谷电价时段
  - 季节性趋势
  - 天气影响（温度）
  - 随机噪声

输出：factory_load_data.csv
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ============================================================
# 参数配置
# ============================================================
np.random.seed(42)

START_DATE = "2022-01-01"
END_DATE = "2024-12-31"
BASE_LOAD_KW = 800       # 基础负荷 kW

# 工作日月度用电曲线（24小时，相对于基础负荷的倍率）
# 模拟真实的工厂模式：早班(8-12)、午休(12-14)、晚班(14-17)、加班(18-20)、夜班低(21-7)
WORKDAY_PATTERN = np.array([
    0.45, 0.40, 0.38, 0.36, 0.38, 0.45, 0.55,   # 0-6: 夜班+晨间
    0.75, 1.10, 1.30, 1.35, 1.25, 0.85, 0.65,   # 7-13: 早班+午休
    1.20, 1.40, 1.45, 1.35, 1.10, 0.80, 0.60,   # 14-20: 晚班+加班
    0.55, 0.50, 0.48, 0.46,                      # 21-23: 夜班
])

# 休息日：低负荷，只有基础照明+空调+少量值班设备
WEEKEND_PATTERN = np.array([
    0.20, 0.18, 0.16, 0.15, 0.15, 0.16, 0.20,
    0.30, 0.35, 0.38, 0.40, 0.38, 0.30, 0.25,
    0.28, 0.32, 0.35, 0.33, 0.30, 0.25, 0.22,
    0.20, 0.18, 0.16, 0.15,
])

# 设备冲击：随机启停引起瞬时负荷波动
SURGE_PROB = 0.08        # 每小时发生冲击的概率
SURGE_MAGNITUDE = 150    # 冲击幅度 kW
SURGE_DURATION = 2       # 持续小时数

# 季节系数（夏季制冷+冬季制暖）
SEASON_FACTOR = {
    1: 1.05, 2: 1.03, 3: 0.95, 4: 0.90,
    5: 0.92, 6: 1.08, 7: 1.18, 8: 1.20,
    9: 1.05, 10: 0.95, 11: 1.02, 12: 1.08,
}

# 中国法定节假日（简化版，2022-2024）
HOLIDAYS = {
    # 2022
    "2022-01-01", "2022-01-02", "2022-01-03",  # 元旦
    "2022-01-31", "2022-02-01", "2022-02-02", "2022-02-03", "2022-02-04", "2022-02-05", "2022-02-06",  # 春节
    "2022-04-03", "2022-04-04", "2022-04-05",  # 清明
    "2022-04-30", "2022-05-01", "2022-05-02", "2022-05-03", "2022-05-04",  # 劳动节
    "2022-06-03", "2022-06-04", "2022-06-05",  # 端午
    "2022-09-10", "2022-09-11", "2022-09-12",  # 中秋
    "2022-10-01", "2022-10-02", "2022-10-03", "2022-10-04", "2022-10-05", "2022-10-06", "2022-10-07",  # 国庆
    # 2023
    "2023-01-01", "2023-01-02",  # 元旦
    "2023-01-21", "2023-01-22", "2023-01-23", "2023-01-24", "2023-01-25", "2023-01-26", "2023-01-27",  # 春节
    "2023-04-05",  # 清明
    "2023-04-29", "2023-04-30", "2023-05-01", "2023-05-02", "2023-05-03",  # 劳动节
    "2023-06-22", "2023-06-23", "2023-06-24",  # 端午
    "2023-09-29", "2023-09-30",  # 中秋+国庆
    "2023-10-01", "2023-10-02", "2023-10-03", "2023-10-04", "2023-10-05", "2023-10-06",
    # 2024
    "2024-01-01",  # 元旦
    "2024-02-10", "2024-02-11", "2024-02-12", "2024-02-13", "2024-02-14", "2024-02-15", "2024-02-16", "2024-02-17",  # 春节
    "2024-04-04", "2024-04-05", "2024-04-06",  # 清明
    "2024-05-01", "2024-05-02", "2024-05-03", "2024-05-04", "2024-05-05",  # 劳动节
    "2024-06-08", "2024-06-09", "2024-06-10",  # 端午
    "2024-09-15", "2024-09-16", "2024-09-17",  # 中秋
    "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-05", "2024-10-06", "2024-10-07",  # 国庆
}


def is_holiday(d):
    return d.strftime("%Y-%m-%d") in HOLIDAYS


def simulate_temperature(d):
    """模拟温度（北京地区参考）"""
    doy = d.timetuple().tm_yday
    # 年周期正弦波
    base = 12 + 15 * np.sin(2 * np.pi * (doy - 110) / 365)
    # 日周期波动
    hour_effect = 3 * np.sin(2 * np.pi * (d.hour - 4) / 24)
    # 随机噪声
    noise = np.random.normal(0, 2.5)
    return round(base + hour_effect + noise, 1)


def get_peak_period(hour):
    """峰谷时段划分（参考一般工业电价）"""
    if 8 <= hour < 11 or 18 <= hour < 21:
        return "peak"
    elif 11 <= hour < 16:
        return "flat"
    else:
        return "valley"


# ============================================================
# 生成数据
# ============================================================
print("正在生成模拟数据...")

records = []
current_date = datetime.strptime(START_DATE, "%Y-%m-%d")
end_date = datetime.strptime(END_DATE, "%Y-%m-%d")

# 跟踪设备冲击状态
surge_remaining = 0
surge_magnitude = 0

while current_date <= end_date:
    month = current_date.month
    weekday = current_date.weekday()  # 0=周一, 6=周日

    # 判断是否工作日
    is_workday = (weekday < 6) and not is_holiday(current_date)

    for hour in range(24):
        # 基础负荷
        if is_workday:
            load = BASE_LOAD_KW * WORKDAY_PATTERN[hour]
        else:
            load = BASE_LOAD_KW * WEEKEND_PATTERN[hour]

        # 季节调整
        load *= SEASON_FACTOR[month]

        # 设备冲击
        if surge_remaining > 0:
            load += surge_magnitude * (surge_remaining / SURGE_DURATION)
            surge_remaining -= 1
        elif np.random.random() < SURGE_PROB:
            surge_magnitude = np.random.uniform(0.5, 1.5) * SURGE_MAGNITUDE
            surge_remaining = SURGE_DURATION
            load += surge_magnitude

        # 随机噪声（±5%）
        load *= np.random.uniform(0.95, 1.05)

        # 温度
        temp = simulate_temperature(current_date.replace(hour=hour))

        # 峰谷时段
        peak = get_peak_period(hour)

        records.append({
            "datetime": current_date.strftime("%Y-%m-%d") + f" {hour:02d}:00:00",
            "year": current_date.year,
            "month": month,
            "day": current_date.day,
            "hour": hour,
            "weekday": weekday,
            "is_workday": int(is_workday),
            "is_holiday": int(is_holiday(current_date)),
            "load_kw": round(load, 2),
            "temperature_c": temp,
            "peak_period": peak,
        })

    current_date += timedelta(days=1)

# ============================================================
# 保存
# ============================================================
df = pd.DataFrame(records)
output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_load_data.csv")
df.to_csv(output, index=False, encoding="utf-8-sig")

print(f"✅ 数据已生成：{output}")
print(f"   时间范围：{START_DATE} ~ {END_DATE}")
print(f"   总记录数：{len(df):,} 条")
print(f"   工作日：{df['is_workday'].sum():,} 条")
print(f"   休息日：{len(df) - df['is_workday'].sum():,} 条")
print(f"\n数据列：{list(df.columns)}")
print(f"\n前 5 行预览：")
print(df.head(10).to_string())
print(f"\n统计摘要：")
print(df[["load_kw", "temperature_c"]].describe())
