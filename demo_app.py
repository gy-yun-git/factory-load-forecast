#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械加工厂区用电负荷预测 Demo — LSTM vs TCN
运行方式：streamlit run demo_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import time
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.models import Sequential, Model, load_model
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

# 页面配置
st.set_page_config(page_title="负荷预测 Demo", page_icon="⚡", layout="wide")
st.title("⚡ 机械加工厂区用电负荷预测 — LSTM vs TCN 对比")
st.markdown("---")

# ============================================================
# 侧边栏：数据加载 + 模型选择
# ============================================================
with st.sidebar:
    st.header("📂 数据设置")
    data_file = st.file_uploader("上传负荷数据 (CSV)", type=["csv"],
        help="需要包含 datetime, load_kw, temperature_c, is_workday, is_holiday, peak_period, hour, weekday 列")

    use_demo = st.checkbox("使用内置模拟数据", value=True,
        help="如果没有数据文件，使用预生成的模拟数据")

    force_retrain = st.checkbox("🔄 强制重新训练", value=False,
        help="勾选后将忽略缓存模型，重新训练（仅在使用模拟数据时生效）")

    st.markdown("---")
    st.header("🔧 模型设置")
    model_choice = st.selectbox("选择预测模型", ["两个都跑！", "LSTM", "TCN"])

    st.markdown("---")
    st.header("⚙️ 训练设置")
    epochs = st.slider("训练轮数 (epochs)", 5, 50, 5, step=5,
        help="轮数越多精度越高，但训练时间更长")

    st.markdown("---")
    st.header("📊 预测设置")
    pred_hours = st.slider("预测时长 (小时)", 24, 168, 72, step=24,
        help="展示最近多少小时的预测结果")

    run_btn = st.button("🚀 开始预测", type="primary", use_container_width=True)

# ============================================================
# 加载数据
# ============================================================
@st.cache_data
def load_data(use_demo, uploaded_file):
    if use_demo:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_load_data.csv")
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except:
            st.error("找不到模拟数据文件，请上传 CSV 数据")
            return None
    elif uploaded_file:
        df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    else:
        return None

    df["datetime"] = pd.to_datetime(df["datetime"])
    return df

# ============================================================
# 特征工程
# ============================================================
def feature_engineering(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)

    peak_map = {"peak": 0, "flat": 1, "valley": 2}
    if "peak_period" in df.columns:
        df["peak_encoded"] = df["peak_period"].map(peak_map)
    else:
        df["peak_encoded"] = 1

    df["is_rest"] = 1 - df["is_workday"]
    df["lag_24h"] = df["load_kw"].shift(24)
    df["lag_168h"] = df["load_kw"].shift(168)
    df["rolling_mean_24h"] = df["load_kw"].shift(1).rolling(24).mean()
    df["rolling_std_24h"] = df["load_kw"].shift(1).rolling(24).std()

    df = df.dropna().reset_index(drop=True)
    return df

# 特征列
FEATURE_COLS = [
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "is_workday", "is_holiday", "is_rest",
    "temperature_c", "peak_encoded",
    "lag_24h", "lag_168h",
    "rolling_mean_24h", "rolling_std_24h",
]
SEQ_LEN = 168

# ============================================================
# TCN 模型构建
# ============================================================
def residual_block(x, filters, kernel_size, dilation_rate):
    """残差块（TCN 核心单元）"""
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = Conv1D(filters, 1, padding='same')(x)

    out = Conv1D(filters, kernel_size, padding='causal',
                 dilation_rate=dilation_rate)(x)
    out = BatchNormalization()(out)
    out = Activation('relu')(out)
    out = Conv1D(filters, kernel_size, padding='causal',
                 dilation_rate=dilation_rate)(out)
    out = BatchNormalization()(out)
    out = Activation('relu')(out)

    out = Add()([shortcut, out])
    return Activation('relu')(out)


def build_tcn(seq_len, n_features, filters=64, kernel_size=3, num_blocks=4):
    """构建 TCN 模型"""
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


# ============================================================
# Streamlit 训练进度回调
# ============================================================
class StreamlitProgressCallback(tf.keras.callbacks.Callback):
    """实时显示训练进度的 Keras 回调"""
    def __init__(self, total_epochs, model_name):
        super().__init__()
        self.total_epochs = total_epochs
        self.model_name = model_name
        self.progress_bar = st.progress(0, text=f"{model_name}: 准备训练...")
        self.status_area = st.empty()

    def on_epoch_end(self, epoch, logs=None):
        progress = (epoch + 1) / self.total_epochs
        loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)
        mae = logs.get('mae', 0)
        text = (f"{self.model_name} — 第 {epoch+1}/{self.total_epochs} 轮 | "
                f"loss: {loss:.4f} | val_loss: {val_loss:.4f} | mae: {mae:.4f}")
        self.progress_bar.progress(progress, text=text)

    def on_train_end(self, logs=None):
        self.progress_bar.empty()
        self.status_area.empty()


# ============================================================
# 初始化 session state
# ============================================================
if 'trained' not in st.session_state:
    st.session_state.trained = False
    st.session_state.results = None
    st.session_state.y_test = None

# ============================================================
# 主界面 - 训练
# ============================================================
if run_btn:
    with st.spinner("正在加载和处理数据..."):
        df = load_data(use_demo, data_file)

    if df is None:
        st.error("请上传数据文件或使用内置模拟数据")
    else:
        with st.spinner("正在进行特征工程..."):
            df_fe = feature_engineering(df)
            X = df_fe[FEATURE_COLS].values
            y = df_fe["load_kw"].values

            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            scaler_X = StandardScaler()
            scaler_y = StandardScaler()
            X_train_scaled = scaler_X.fit_transform(X_train)
            X_test_scaled = scaler_X.transform(X_test)
            y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
            y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

            # 创建序列数据
            X_train_seq, y_train_seq = [], []
            X_test_seq, y_test_seq = [], []
            for i in range(len(X_train_scaled) - SEQ_LEN):
                X_train_seq.append(X_train_scaled[i:i+SEQ_LEN])
                y_train_seq.append(y_train_scaled[i+SEQ_LEN])
            for i in range(len(X_test_scaled) - SEQ_LEN):
                X_test_seq.append(X_test_scaled[i:i+SEQ_LEN])
                y_test_seq.append(y_test_scaled[i+SEQ_LEN])
            X_train_seq = np.array(X_train_seq)
            X_test_seq = np.array(X_test_seq)
            y_train_seq = np.array(y_train_seq)
            y_test_seq = np.array(y_test_seq)

        # --- 检查缓存模型 ---
        cached_available = all(os.path.exists(f) for f in [
            CACHE_MODEL_TCN, CACHE_MODEL_LSTM, CACHE_SCALER_X, CACHE_SCALER_Y])

        LOAD_FROM_CACHE = use_demo and cached_available and not force_retrain

        if LOAD_FROM_CACHE:
            st.success("加载中...")
            # 加载模型和标准化器
            tcn_model = load_model(CACHE_MODEL_TCN, compile=False)
            lstm_model = load_model(CACHE_MODEL_LSTM, compile=False)
            with open(CACHE_SCALER_X, 'rb') as f:
                scaler_X = pickle.load(f)
            with open(CACHE_SCALER_Y, 'rb') as f:
                scaler_y = pickle.load(f)

            results = {}
            if model_choice in ["TCN", "两个都跑！"]:
                y_pred_tcn_scaled = tcn_model.predict(X_test_seq, verbose=0).ravel()
                y_pred_tcn = scaler_y.inverse_transform(
                    y_pred_tcn_scaled.reshape(-1, 1)).ravel()
                y_test_tcn = y_test[SEQ_LEN:]
                results["TCN"] = {
                    "pred": y_pred_tcn,
                    "mae": mean_absolute_error(y_test_tcn, y_pred_tcn),
                    "rmse": np.sqrt(mean_squared_error(y_test_tcn, y_pred_tcn)),
                    "r2": r2_score(y_test_tcn, y_pred_tcn),
                    "y_true": y_test_tcn,
                }

            if model_choice in ["LSTM", "两个都跑！"]:
                y_pred_lstm_scaled = lstm_model.predict(X_test_seq, verbose=0).ravel()
                y_pred_lstm = scaler_y.inverse_transform(
                    y_pred_lstm_scaled.reshape(-1, 1)).ravel()
                y_test_lstm = y_test[SEQ_LEN:]
                results["LSTM"] = {
                    "pred": y_pred_lstm,
                    "mae": mean_absolute_error(y_test_lstm, y_pred_lstm),
                    "rmse": np.sqrt(mean_squared_error(y_test_lstm, y_pred_lstm)),
                    "r2": r2_score(y_test_lstm, y_pred_lstm),
                    "y_true": y_test_lstm,
                }

            # 保存结果
            st.session_state.trained = True
            st.session_state.results = results
            st.session_state.y_test = y_test

        # --- 数据概览 ---
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📅 数据总量", f"{len(df):,} 条")
        col2.metric("📊 训练序列", f"{len(X_train_seq):,} 条")
        col3.metric("🧪 测试序列", f"{len(X_test_seq):,} 条")
        col4.metric("🔢 特征数", f"{len(FEATURE_COLS)} 个")

        if not LOAD_FROM_CACHE:
            # --- 模型训练 ---
            results = {}

            if model_choice in ["TCN", "两个都跑！"]:
                st.markdown(f"###  TCN 训练中 ({epochs} 轮)")
                tcn_model = build_tcn(SEQ_LEN, len(FEATURE_COLS))
                tcn_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

                es = EarlyStopping(monitor='val_loss', patience=10,
                                   restore_best_weights=True, verbose=0)
                tcn_cb = StreamlitProgressCallback(epochs, "TCN")
                tcn_model.fit(X_train_seq, y_train_seq,
                              validation_split=0.1, epochs=epochs, batch_size=64,
                              callbacks=[es, tcn_cb], verbose=0)

                y_pred_tcn_scaled = tcn_model.predict(X_test_seq, verbose=0).ravel()
                y_pred_tcn = scaler_y.inverse_transform(
                    y_pred_tcn_scaled.reshape(-1, 1)).ravel()
                y_test_tcn = y_test[SEQ_LEN:]

                mae_tcn = mean_absolute_error(y_test_tcn, y_pred_tcn)
                rmse_tcn = np.sqrt(mean_squared_error(y_test_tcn, y_pred_tcn))
                r2_tcn = r2_score(y_test_tcn, y_pred_tcn)
                results["TCN"] = {
                    "pred": y_pred_tcn, "mae": mae_tcn,
                    "rmse": rmse_tcn, "r2": r2_tcn,
                    "y_true": y_test_tcn,
                }

            if model_choice in ["LSTM", "两个都跑！"]:
                st.markdown(f"###  LSTM 训练中 ({epochs} 轮)")
                lstm_model = Sequential([
                    LSTM(64, return_sequences=True,
                         input_shape=(SEQ_LEN, len(FEATURE_COLS))),
                    Dropout(0.2),
                    LSTM(32, return_sequences=False),
                    Dropout(0.2),
                    Dense(16, activation='relu'),
                    Dense(1),
                ])
                lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

                es = EarlyStopping(monitor='val_loss', patience=10,
                                   restore_best_weights=True, verbose=0)
                lstm_cb = StreamlitProgressCallback(epochs, "LSTM")
                lstm_model.fit(X_train_seq, y_train_seq,
                               validation_split=0.1, epochs=epochs, batch_size=64,
                               callbacks=[es, lstm_cb], verbose=0)

                y_pred_lstm_scaled = lstm_model.predict(X_test_seq, verbose=0).ravel()
                y_pred_lstm = scaler_y.inverse_transform(
                    y_pred_lstm_scaled.reshape(-1, 1)).ravel()
                y_test_lstm = y_test[SEQ_LEN:]

                mae_lstm = mean_absolute_error(y_test_lstm, y_pred_lstm)
                rmse_lstm = np.sqrt(mean_squared_error(y_test_lstm, y_pred_lstm))
                r2_lstm = r2_score(y_test_lstm, y_pred_lstm)
                results["LSTM"] = {
                    "pred": y_pred_lstm, "mae": mae_lstm,
                    "rmse": rmse_lstm, "r2": r2_lstm,
                    "y_true": y_test_lstm,
                }

            # --- 缓存模型 ---
            if use_demo:
                if model_choice in ["TCN", "两个都跑！"]:
                    tcn_model.save(CACHE_MODEL_TCN)
                if model_choice in ["LSTM", "两个都跑！"]:
                    lstm_model.save(CACHE_MODEL_LSTM)
                with open(CACHE_SCALER_X, 'wb') as f:
                    pickle.dump(scaler_X, f)
                with open(CACHE_SCALER_Y, 'wb') as f:
                    pickle.dump(scaler_y, f)
                st.info(" 模型已缓存 ")

            # 保存结果到 session_state
            st.session_state.trained = True
            st.session_state.results = results
            st.session_state.y_test = y_test

# ============================================================
# 结果展示（任何时候只要有缓存结果就显示）
# ============================================================
if st.session_state.trained and st.session_state.results:
    results = st.session_state.results
    y_test = st.session_state.y_test

    st.markdown("---")
    st.header("📈 预测结果对比")

    # 指标对比表
    if len(results) == 2:
        tcn = results["TCN"]
        lstm = results["LSTM"]
        better_mae = "TCN ✅" if tcn["mae"] < lstm["mae"] else "LSTM ✅"
        better_rmse = "TCN ✅" if tcn["rmse"] < lstm["rmse"] else "LSTM ✅"
        better_r2 = "TCN ✅" if tcn["r2"] > lstm["r2"] else "LSTM ✅"

        comp_df = pd.DataFrame({
            "指标": ["MAE (kW) ↓", "RMSE (kW) ↓", "R² ↑"],
            "TCN": [f"{tcn['mae']:.1f}", f"{tcn['rmse']:.1f}", f"{tcn['r2']:.4f}"],
            "LSTM": [f"{lstm['mae']:.1f}", f"{lstm['rmse']:.1f}", f"{lstm['r2']:.4f}"],
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.caption(f"🏆 MAE: {better_mae}  |  RMSE: {better_rmse}  |  R²: {better_r2}")
    elif len(results) == 1:
        model_name = list(results.keys())[0]
        m = results[model_name]
        st.dataframe(pd.DataFrame({
            "指标": ["MAE (kW)", "RMSE (kW)", "R²"],
            model_name: [f"{m['mae']:.1f}", f"{m['rmse']:.1f}", f"{m['r2']:.4f}"],
        }), use_container_width=True, hide_index=True)

    # 画图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 图1：预测 vs 真实曲线
    ax1 = axes[0]
    show_len = min(pred_hours, len(y_test) - SEQ_LEN)
    x_range = list(range(show_len))

    ax1.plot(x_range, y_test[SEQ_LEN:SEQ_LEN+show_len],
             'k-', linewidth=2, label="真实值", alpha=0.8)

    if "TCN" in results:
        tcn_pred_aligned = results["TCN"]["pred"][:show_len]
        ax1.plot(x_range, tcn_pred_aligned, '#E76F51', linewidth=1.5,
                 label=f"TCN  (RMSE={results['TCN']['rmse']:.0f})", alpha=0.85)
    if "LSTM" in results:
        lstm_pred_show = results["LSTM"]["pred"][:show_len]
        ax1.plot(x_range, lstm_pred_show, '#2980B9', linewidth=1.5,
                 label=f"LSTM  (RMSE={results['LSTM']['rmse']:.0f})", alpha=0.85)

    ax1.set_xlabel("小时", fontsize=12)
    ax1.set_ylabel("负荷 (kW)", fontsize=12)
    ax1.set_title(f"预测 vs 真实 ({show_len} 小时)", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # 图2：误差对比柱状图（按指标分组，同色对比）
    ax2 = axes[1]
    has_tcn = "TCN" in results
    has_lstm = "LSTM" in results
    both = has_tcn and has_lstm

    if both:
        metrics = ["MAE (kW)", "RMSE (kW)"]
        x_pos = np.arange(len(metrics))
        width = 0.3
        tcn_vals = [results["TCN"]["mae"], results["TCN"]["rmse"]]
        lstm_vals = [results["LSTM"]["mae"], results["LSTM"]["rmse"]]

        bars_tcn = ax2.bar(x_pos - width/2, tcn_vals, width, label="TCN",
                           color="#E76F51", alpha=0.85)
        bars_lstm = ax2.bar(x_pos + width/2, lstm_vals, width, label="LSTM",
                            color="#2980B9", alpha=0.85)

        for bar in bars_tcn:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f'{bar.get_height():.1f}', ha='center', va='bottom',
                     fontsize=11, fontweight='bold', color="#E76F51")
        for bar in bars_lstm:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f'{bar.get_height():.1f}', ha='center', va='bottom',
                     fontsize=11, fontweight='bold', color="#2980B9")
        ax2.set_title("TCN vs LSTM 指标对比", fontsize=14, fontweight="bold")
    else:
        # 单模型
        model_name = list(results.keys())[0]
        m = results[model_name]
        metrics = ["MAE (kW)", "RMSE (kW)"]
        vals = [m["mae"], m["rmse"]]
        color = "#E76F51" if model_name == "TCN" else "#2980B9"
        bars = ax2.bar(metrics, vals, color=color, alpha=0.85, label=model_name)
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f'{bar.get_height():.1f}', ha='center', va='bottom',
                     fontsize=11, fontweight='bold')
        ax2.set_title(f"{model_name} 模型性能", fontsize=14, fontweight="bold")

    ax2.set_ylabel("误差 (kW)", fontsize=12)
    ax2.set_xticks(np.arange(len(metrics)))
    ax2.set_xticklabels(metrics)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')

    st.pyplot(fig)

    # 详细指标
    st.subheader("📊 详细指标")
    detail_cols = st.columns(len(results))
    for i, (name, res) in enumerate(results.items()):
        with detail_cols[i]:
            st.markdown(f"**{name}**")
            st.metric("MAE", f"{res['mae']:.1f} kW")
            st.metric("RMSE", f"{res['rmse']:.1f} kW")
            st.metric("R2", f"{res['r2']:.4f}")



else:
    # 未点击运行时的欢迎界面
    st.info("👈 在左侧边栏选择模型和设置，然后点击「开始预测」按钮")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📋 系统功能")
        st.markdown("""
        - 📂 支持上传自定义 CSV 数据
        - 🔥 **TCN** 时序卷积网络（并行计算、梯度稳定）
        - 🧠 **LSTM** 长短期记忆网络（循环架构、门控机制）
        - 📊 预测 vs 真实曲线对比
        - 📈 多维度误差分析（MAE / RMSE / R2）
        """)

    with col2:
        st.subheader("⚙️ 技术栈")
        st.markdown("""
        - **语言**: Python 3
        - **框架**: Streamlit (Web) + TensorFlow (DL)
        - **数据处理**: Pandas + NumPy
        - **可视化**: Matplotlib
        - **特征**: 时序循环编码 + 滞后特征 + 滚动统计
        - **对比**: LSTM (循环架构) vs TCN (卷积架构)
        """)
