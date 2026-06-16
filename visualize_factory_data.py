#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可视化工厂用电数据"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_load_data.csv"), encoding="utf-8-sig")
df["datetime"] = pd.to_datetime(df["datetime"])

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("机械加工厂区用电负荷模拟数据概览", fontsize=20, fontweight="bold", y=0.98)

# --- 图1: 一周工作日vs休息日 ---
ax1 = axes[0, 0]
# 找第一周数据
week1 = df[(df["datetime"] >= "2022-01-03") & (df["datetime"] < "2022-01-10")]
for day_offset in range(7):
    day_data = week1[week1["datetime"].dt.day == (3 + day_offset)]
    if len(day_data) == 0:
        continue
    hours = day_data["hour"].values
    loads = day_data["load_kw"].values
    is_wd = day_data["is_workday"].values[0]
    label = f"周{['一','二','三','四','五','六','日'][day_offset]}"
    color = "#2980B9" if is_wd else "#E76F51"
    style = "-" if is_wd else "--"
    ax1.plot(hours, loads, style, color=color, linewidth=2, label=label, marker="o", markersize=3)

ax1.set_xlabel("小时", fontsize=12)
ax1.set_ylabel("负荷 (kW)", fontsize=12)
ax1.set_title("一周逐时负荷曲线（2022年1月第一周）", fontsize=14, fontweight="bold")
ax1.legend(loc="upper left", fontsize=9)
ax1.grid(True, alpha=0.3)

# --- 图2: 全年日负荷 ---
ax2 = axes[0, 1]
daily = df.groupby(df["datetime"].dt.date)["load_kw"].agg(["mean", "max", "min"])
dates = list(daily.index)
ax2.fill_between(range(len(dates)), daily["min"], daily["max"], alpha=0.3, color="#2980B9", label="日负荷范围")
ax2.plot(range(len(dates)), daily["mean"], color="#E76F51", linewidth=0.8, label="日均负荷")
ax2.set_xlabel("日期", fontsize=12)
ax2.set_ylabel("负荷 (kW)", fontsize=12)
ax2.set_title(f"日均负荷趋势 ({df['year'].min()}-{df['year'].max()})", fontsize=14, fontweight="bold")
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# --- 图3: 温度 vs 负荷 ---
ax3 = axes[1, 0]
# 每小时随机采样以减少密度
sample = df.sample(3000)
colors = sample["peak_period"].map({"peak": "#E76F51", "flat": "#F39C12", "valley": "#2980B9"})
ax3.scatter(sample["temperature_c"], sample["load_kw"], c=colors, alpha=0.4, s=10)
ax3.set_xlabel("温度 (℃)", fontsize=12)
ax3.set_ylabel("负荷 (kW)", fontsize=12)
ax3.set_title("温度-负荷散点图（按峰谷时段着色）", fontsize=14, fontweight="bold")
# 自定义图例
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#E76F51", label="峰时段 (8-11, 18-21)"),
    Patch(facecolor="#F39C12", label="平时段 (11-16)"),
    Patch(facecolor="#2980B9", label="谷时段 (21-8)"),
]
ax3.legend(handles=legend_elements, fontsize=9)
ax3.grid(True, alpha=0.3)

# --- 图4: 一周中的负荷分布 ---
ax4 = axes[1, 1]
weekday_loads = [df[df["weekday"] == i]["load_kw"].values for i in range(7)]
bp = ax4.boxplot(weekday_loads, labels=["周一", "周二", "周三", "周四", "周五", "周六", "周日"],
                 patch_artist=True, showfliers=False)
colors_box = ["#2980B9"]*5 + ["#E76F51"]*2
for patch, c in zip(bp["boxes"], colors_box):
    patch.set_facecolor(c)
    patch.set_alpha(0.6)
ax4.set_xlabel("星期", fontsize=12)
ax4.set_ylabel("负荷 (kW)", fontsize=12)
ax4.set_title("各星期负荷分布（箱线图）", fontsize=14, fontweight="bold")
ax4.grid(True, alpha=0.3, axis="y")

plt.tight_layout(rect=[0, 0, 1, 0.96])
output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_load_visualization.png")
plt.savefig(output, dpi=150, bbox_inches="tight")
print(f"✅ 图表已保存：{output}")
