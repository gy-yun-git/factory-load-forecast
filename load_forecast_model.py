#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械加工厂区用电负荷预测 — LSTM vs TCN 对比模型

算法对比：
  LSTM: 长短期记忆网络（循环架构，串行建模时序依赖）
  TCN:  时序卷积网络（卷积架构，膨胀因果卷积 + 残差连接，并行计算）

流程：加载数据 → 特征工程 → 训练 → 评估 → 对比图表
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Input,
    Conv1D, BatchNormalization, Activation, Add, GlobalAveragePooling1D,
)
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# --- 缓存路径配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_MODEL_TCN = os.path.join(BASE_DIR, "tcn_model.h5")
CACHE_MODEL_LSTM = os.path.join(BASE_DIR, "lstm_model.h5")
CACHE_SCALER_X = os.path.join(BASE_DIR, "scaler_X.pkl")
CACHE_SCALER_Y = os.path.join(BASE_DIR, "scaler_y.pkl")
FORCE_RETRAIN = "--retrain" in sys.argv

print("=" * 65)
print("  机械加工厂区用电负荷预测 — LSTM vs TCN 对比")
print("=" * 65)

# ============================================================
# 1. 加载数据
# ============================================================
print("\n" + "=" * 60)
print("1. 加载数据")
print("=" * 60)

df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_load_data.csv"), encoding="utf-8-sig")
df["datetime"] = pd.to_datetime(df["datetime"])
print(f"   原始数据：{len(df):,} 条")

# ============================================================
# 2. 特征工程
# ============================================================
print("\n" + "=" * 60)
print("2. 特征工程")
print("=" * 60)

# 时间循环特征（sin/cos 编码，避免 0→23 的断点问题）
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)

# 峰谷时段编码
peak_map = {"peak": 0, "flat": 1, "valley": 2}
df["peak_encoded"] = df["peak_period"].map(peak_map)

# 是否休息日（工作=1 休息=0 的反向）
df["is_rest"] = 1 - df["is_workday"]

# 过去 24h / 168h(7天) 的负荷（滞后特征）
df["lag_24h"] = df["load_kw"].shift(24)
df["lag_168h"] = df["load_kw"].shift(168)
# 过去 24 小时的均值和标准差
df["rolling_mean_24h"] = df["load_kw"].shift(1).rolling(24).mean()
df["rolling_std_24h"] = df["load_kw"].shift(1).rolling(24).std()

# 丢掉因 shift/rolling 产生的 NaN
df = df.dropna().reset_index(drop=True)
print(f"   特征工程后：{len(df):,} 条")

# ============================================================
# 3. 特征和目标
# ============================================================
# 特征列
feature_cols = [
    "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos",
    "is_workday", "is_holiday", "is_rest",
    "temperature_c",
    "peak_encoded",
    "lag_24h", "lag_168h",
    "rolling_mean_24h", "rolling_std_24h",
]
target_col = "load_kw"

X = df[feature_cols].values
y = df[target_col].values

# 时间序列：用时间顺序划分（不是随机打乱）
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
test_datetime = df["datetime"].iloc[split_idx:].values

print(f"\n   训练集：{len(X_train):,} 条")
print(f"   测试集：{len(X_test):,} 条")
print(f"   特征数：{len(feature_cols)} 个")

# 标准化（LSTM 和 TCN 都需要）
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

# ============================================================
# 4. 滑动窗口（两个模型共用）
# ============================================================
SEQ_LEN = 168  # 7天 × 24小时

def create_sequences(X, y, seq_len):
    """滑动窗口：把表格数据变成序列数据"""
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

print("\n" + "=" * 60)
print("3. 创建序列数据（共用于 LSTM 和 TCN）")
print("=" * 60)
print(f"   序列长度：{SEQ_LEN} 小时 (7天)")
print(f"   输入形状：(样本数, {SEQ_LEN}, {len(feature_cols)})")

X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, SEQ_LEN)
X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, SEQ_LEN)

print(f"   训练序列：{len(X_train_seq):,} 个")
print(f"   测试序列：{len(X_test_seq):,} 个")

# ============================================================
# 4. 检查缓存 / 加载或训练模型
# ============================================================
cached = all(os.path.exists(f) for f in [
    CACHE_MODEL_TCN, CACHE_MODEL_LSTM, CACHE_SCALER_X, CACHE_SCALER_Y])

LOAD_FROM_CACHE = cached and not FORCE_RETRAIN

if LOAD_FROM_CACHE:
    print("\n" + "=" * 60)
    print("4. 加载缓存模型")
    print("=" * 60)

    t0 = time.time()
    from tensorflow.keras.models import load_model
    tcn_model = load_model(CACHE_MODEL_TCN, compile=False)
    lstm_model = load_model(CACHE_MODEL_LSTM, compile=False)
    with open(CACHE_SCALER_X, 'rb') as f:
        scaler_X = pickle.load(f)
    with open(CACHE_SCALER_Y, 'rb') as f:
        scaler_y = pickle.load(f)
    load_time = time.time() - t0

    print(f"   ✅ 模型 & 标准化器加载完成（{load_time:.1f} 秒）")
    print(f"   下次如需重新训练：python load_forecast_model.py --retrain")

    # 直接跳到预测评估
    y_pred_tcn_scaled = tcn_model.predict(X_test_seq, verbose=0).ravel()
    y_pred_tcn = scaler_y.inverse_transform(y_pred_tcn_scaled.reshape(-1, 1)).ravel()
    y_test_tcn = y_test[SEQ_LEN:]

    mae_tcn = mean_absolute_error(y_test_tcn, y_pred_tcn)
    rmse_tcn = np.sqrt(mean_squared_error(y_test_tcn, y_pred_tcn))
    r2_tcn = r2_score(y_test_tcn, y_pred_tcn)

    y_pred_lstm_scaled = lstm_model.predict(X_test_seq, verbose=0).ravel()
    y_pred_lstm = scaler_y.inverse_transform(y_pred_lstm_scaled.reshape(-1, 1)).ravel()
    y_test_lstm = y_test[SEQ_LEN:]

    mae_lstm = mean_absolute_error(y_test_lstm, y_pred_lstm)
    rmse_lstm = np.sqrt(mean_squared_error(y_test_lstm, y_pred_lstm))
    r2_lstm = r2_score(y_test_lstm, y_pred_lstm)

    tcn_train_time = load_time  # 仅为显示占位
    lstm_train_time = load_time

else:
    if FORCE_RETRAIN:
        print("\n⚠️  --retrain 已指定，将重新训练模型")
    elif not cached:
        print(f"\n   未找到完整缓存 → 开始训练")

if not LOAD_FROM_CACHE:
    # ============================================================
    # 5. TCN 模型
    # ============================================================
    print("\n" + "=" * 60)
    print("4. TCN 模型训练")
    print("=" * 60)

    # --- TCN 核心组件：残差块 ---
    def residual_block(x, filters, kernel_size, dilation_rate):
        """
        残差块（TCN 的核心单元）
        - 两层膨胀因果卷积
        - 残差连接（输入直接加到输出，防止梯度消失）
        - 因果卷积（只看过去，不"窥探"未来）
        """
        shortcut = x
        if x.shape[-1] != filters:
            shortcut = Conv1D(filters, 1, padding='same')(x)

        # 第一层膨胀因果卷积
        out = Conv1D(filters, kernel_size, padding='causal',
                     dilation_rate=dilation_rate)(x)
        out = BatchNormalization()(out)
        out = Activation('relu')(out)

        # 第二层膨胀因果卷积
        out = Conv1D(filters, kernel_size, padding='causal',
                     dilation_rate=dilation_rate)(out)
        out = BatchNormalization()(out)
        out = Activation('relu')(out)

        # 残差连接
        out = Add()([shortcut, out])
        return Activation('relu')(out)

    # --- 构建 TCN ---
    def build_tcn(seq_len, n_features, filters=64, kernel_size=3, num_blocks=4):
        """
        构建 TCN 模型

        膨胀率设计：
          block 0: dilation = 1  (感受野 = 3)
          block 1: dilation = 2  (感受野 = 7)
          block 2: dilation = 4  (感受野 = 15)
          block 3: dilation = 8  (感受野 = 31)
          总感受野 ≈ 31 小时，足够捕捉日/周模式
        """
        inputs = Input(shape=(seq_len, n_features))
        x = inputs

        for i in range(num_blocks):
            dilation_rate = 2 ** i
            x = residual_block(x, filters, kernel_size, dilation_rate)

        x = GlobalAveragePooling1D()(x)
        x = Dense(32, activation='relu')(x)
        x = Dropout(0.2)(x)
        outputs = Dense(1)(x)

        return Model(inputs, outputs)

    # 训练 TCN
    tcn_model = build_tcn(SEQ_LEN, len(feature_cols), filters=64, kernel_size=3, num_blocks=4)
    tcn_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    tcn_model.summary()

    early_stop_tcn = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)

    t0 = time.time()
    history_tcn = tcn_model.fit(
        X_train_seq, y_train_seq,
        validation_split=0.1,
        epochs=5,
        batch_size=64,
        callbacks=[early_stop_tcn],
        verbose=1,
    )
    tcn_train_time = time.time() - t0

    # 预测
    y_pred_tcn_scaled = tcn_model.predict(X_test_seq, verbose=0).ravel()
    y_pred_tcn = scaler_y.inverse_transform(y_pred_tcn_scaled.reshape(-1, 1)).ravel()
    y_test_tcn = y_test[SEQ_LEN:]  # TCN 的测试集减少 SEQ_LEN 行

    mae_tcn = mean_absolute_error(y_test_tcn, y_pred_tcn)
    rmse_tcn = np.sqrt(mean_squared_error(y_test_tcn, y_pred_tcn))
    r2_tcn = r2_score(y_test_tcn, y_pred_tcn)

    print(f"\n   TCN 训练时间：{tcn_train_time:.1f} 秒")
    print(f"   MAE:  {mae_tcn:.2f} kW")
    print(f"   RMSE: {rmse_tcn:.2f} kW")
    print(f"   R2:   {r2_tcn:.4f}")

    # ============================================================
    # 6. LSTM 模型
    # ============================================================
    print("\n" + "=" * 60)
    print("5. LSTM 模型训练")
    print("=" * 60)

    # 构建 LSTM（与 TCN 使用相同的序列数据）
    lstm_model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, len(feature_cols))),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1),
    ])

    lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    lstm_model.summary()

    early_stop_lstm = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)

    t0 = time.time()
    history_lstm = lstm_model.fit(
        X_train_seq, y_train_seq,
        validation_split=0.1,
        epochs=5,
        batch_size=64,
        callbacks=[early_stop_lstm],
        verbose=1,
    )
    lstm_train_time = time.time() - t0

    # 预测
    y_pred_lstm_scaled = lstm_model.predict(X_test_seq, verbose=0).ravel()
    y_pred_lstm = scaler_y.inverse_transform(y_pred_lstm_scaled.reshape(-1, 1)).ravel()
    y_test_lstm = y_test[SEQ_LEN:]

    mae_lstm = mean_absolute_error(y_test_lstm, y_pred_lstm)
    rmse_lstm = np.sqrt(mean_squared_error(y_test_lstm, y_pred_lstm))
    r2_lstm = r2_score(y_test_lstm, y_pred_lstm)

    print(f"\n   LSTM 训练时间：{lstm_train_time:.1f} 秒")
    print(f"   MAE:  {mae_lstm:.2f} kW")
    print(f"   RMSE: {rmse_lstm:.2f} kW")
    print(f"   R2:   {r2_lstm:.4f}")

    # --- 保存模型和标准化器 ---
    tcn_model.save(CACHE_MODEL_TCN)
    lstm_model.save(CACHE_MODEL_LSTM)
    with open(CACHE_SCALER_X, 'wb') as f:
        pickle.dump(scaler_X, f)
    with open(CACHE_SCALER_Y, 'wb') as f:
        pickle.dump(scaler_y, f)
    print(f"\n   💾 模型已保存至: {BASE_DIR}/")
    print(f"      下次运行将直接加载缓存（使用 --retrain 可强制重训）")

# ============================================================
# 7. 结果对比
# ============================================================
print("\n" + "=" * 60)
print("6. 结果对比汇总")
print("=" * 60)

print(f"\n   {'指标':<20} {'TCN':<18} {'LSTM':<18}")
print(f"   {'-'*56}")
print(f"   {'MAE (kW)':<20} {mae_tcn:<18.2f} {mae_lstm:<18.2f}")
print(f"   {'RMSE (kW)':<20} {rmse_tcn:<18.2f} {rmse_lstm:<18.2f}")
print(f"   {'R2':<20} {r2_tcn:<18.4f} {r2_lstm:<18.4f}")
print(f"   {'训练时间 (秒)':<20} {tcn_train_time:<18.1f} {lstm_train_time:<18.1f}")

# 判断优胜者
better = "TCN" if rmse_tcn < rmse_lstm else "LSTM"
print(f"\n   >>> {better} 在测试集上 RMSE 更低 <<<")

# 速度对比
faster = "TCN" if tcn_train_time < lstm_train_time else "LSTM"
print(f"   >>> {faster} 训练速度更快 <<<")

# ============================================================
# 8. 可视化对比
# ============================================================
print("\n" + "=" * 60)
print("7. 生成对比图表")
print("=" * 60)

# 取最后 168 小时（一周）用于画图
plot_len = min(168, len(y_test_tcn))
plot_true = y_test_tcn[-plot_len:]
plot_tcn = y_pred_tcn[-plot_len:]
plot_lstm = y_pred_lstm[-plot_len:]
plot_time = test_datetime[SEQ_LEN:][-plot_len:]

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("机械加工厂区用电负荷预测 — TCN vs LSTM 对比",
             fontsize=18, fontweight="bold")

# ---- 图1: 预测 vs 真实 (3天) ----
ax1 = axes[0, 0]
show_len = min(72, plot_len)
hours = list(range(show_len))
ax1.plot(hours, plot_true[:show_len], 'k-', linewidth=2, label="真实值", alpha=0.8)
ax1.plot(hours, plot_tcn[:show_len], '#E76F51', linewidth=1.5,
         label=f"TCN (RMSE={rmse_tcn:.1f})", alpha=0.85)
ax1.plot(hours, plot_lstm[:show_len], '#2980B9', linewidth=1.5,
         label=f"LSTM (RMSE={rmse_lstm:.1f})", alpha=0.85)
ax1.set_xlabel("小时", fontsize=12)
ax1.set_ylabel("负荷 (kW)", fontsize=12)
ax1.set_title("3天逐时预测对比", fontsize=14, fontweight="bold")
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# ---- 图2: 散点图 - 预测值 vs 真实值 ----
ax2 = axes[0, 1]
ax2.scatter(y_test_tcn, y_pred_tcn, alpha=0.3, s=8, c="#E76F51", label="TCN")
ax2.scatter(y_test_lstm, y_pred_lstm, alpha=0.3, s=8, c="#2980B9", label="LSTM")
# 对角线（完美预测线）
lims = [min(y_test_tcn.min(), y_test_lstm.min()),
        max(y_test_tcn.max(), y_test_lstm.max())]
ax2.plot(lims, lims, 'k--', linewidth=1, alpha=0.5, label="完美预测")
ax2.set_xlabel("真实负荷 (kW)", fontsize=12)
ax2.set_ylabel("预测负荷 (kW)", fontsize=12)
ax2.set_title(f"预测值 vs 真实值 (R²: TCN={r2_tcn:.3f}, LSTM={r2_lstm:.3f})",
              fontsize=14, fontweight="bold")
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# ---- 图3: 误差分布直方图 ----
ax3 = axes[1, 0]
errors_tcn = y_pred_tcn - y_test_tcn
errors_lstm = y_pred_lstm - y_test_lstm
ax3.hist(errors_tcn, bins=50, alpha=0.5, color="#E76F51",
         label=f"TCN (均值={errors_tcn.mean():.1f}kW, σ={errors_tcn.std():.1f})")
ax3.hist(errors_lstm, bins=50, alpha=0.5, color="#2980B9",
         label=f"LSTM (均值={errors_lstm.mean():.1f}kW, σ={errors_lstm.std():.1f})")
ax3.axvline(x=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
ax3.set_xlabel("预测误差 (kW)", fontsize=12)
ax3.set_ylabel("频次", fontsize=12)
ax3.set_title("误差分布对比", fontsize=14, fontweight="bold")
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, axis='y')

# ---- 图4: 指标对比柱状图 ----
ax4 = axes[1, 1]
metrics = ["MAE\n(kW)", "RMSE\n(kW)"]
tcn_metrics = [mae_tcn, rmse_tcn]
lstm_metrics = [mae_lstm, rmse_lstm]
x = np.arange(len(metrics))
width = 0.35
bars1 = ax4.bar(x - width/2, tcn_metrics, width, label="TCN",
                color="#E76F51", alpha=0.85)
bars2 = ax4.bar(x + width/2, lstm_metrics, width, label="LSTM",
                color="#2980B9", alpha=0.85)

# 在柱子上标数值
for bar in bars1:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{bar.get_height():.1f}', ha='center', va='bottom',
             fontsize=11, fontweight='bold')
for bar in bars2:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{bar.get_height():.1f}', ha='center', va='bottom',
             fontsize=11, fontweight='bold')

ax4.set_ylabel("误差 (kW)", fontsize=12)
ax4.set_title("模型性能对比", fontsize=14, fontweight="bold")
ax4.set_xticks(x)
ax4.set_xticklabels(metrics)
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout(rect=[0, 0, 1, 0.95])
output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_comparison.png")
plt.savefig(output, dpi=150, bbox_inches="tight")
print(f"   OK 图表已保存：{output}")

# ============================================================
# 9. 输出完整报告
# ============================================================
print("\n" + "=" * 60)
print("DONE! LSTM vs TCN 对比实验完成")
print("=" * 60)
print(f"""
   最终结果:
   ┌──────────────────┬─────────────┬─────────────┐
   │       指标       │     TCN     │    LSTM     │
   ├──────────────────┼─────────────┼─────────────┤
   │   MAE (kW)       │   {mae_tcn:7.2f}   │   {mae_lstm:7.2f}   │
   │   RMSE (kW)      │   {rmse_tcn:7.2f}   │   {rmse_lstm:7.2f}   │
   │   R2             │   {r2_tcn:7.4f}   │   {r2_lstm:7.4f}   │
   │   训练时间 (秒)   │   {tcn_train_time:7.1f}   │   {lstm_train_time:7.1f}   │
   └──────────────────┴─────────────┴─────────────┘
""")
