#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成开题答辩 PPT — LSTM vs TCN 用电负荷预测
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
import os

# 颜色定义
DARK_BG = RGBColor(0x1A, 0x1A, 0x2E)      # 深蓝黑背景
ACCENT = RGBColor(0xE7, 0x6F, 0x51)        # 橙色强调
BLUE = RGBColor(0x29, 0x80, 0xB9)          # 蓝色
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xCC, 0xCC, 0xCC)
DARK_GRAY = RGBColor(0x66, 0x66, 0x66)
TABLE_HEADER = RGBColor(0x2C, 0x3E, 0x50)

RESULT_DIR = os.path.dirname(os.path.abspath(__file__))
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# ============================================================
# 辅助函数
# ============================================================
def add_bg(slide, color=DARK_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=WHITE, bold=False, alignment=PP_ALIGN.LEFT, font_name="Microsoft YaHei"):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return tf

def add_title(slide, text, top=0.3):
    add_text_box(slide, 0.8, top, 11.5, 0.8, text, font_size=36, bold=True, color=WHITE)

def add_subtitle(slide, text, top=1.1):
    add_text_box(slide, 0.8, top, 11.5, 0.5, text, font_size=20, color=LIGHT_GRAY)

def add_body(slide, lines, top=1.6, left=0.8, font_size=16, width=11.5, line_spacing=1.5):
    """添加多行正文"""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, (text, is_bold) in enumerate(lines):
        p = tf.paragraphs[i] if i == 0 else tf.add_paragraph()
        p.text = text
        p.font.size = Pt(font_size)
        p.font.color.rgb = WHITE
        p.font.bold = is_bold
        p.font.name = "Microsoft YaHei"
        p.space_after = Pt(font_size * (line_spacing - 1))
    return tf

def add_accent_line(slide, top=1.05):
    """添加橙色装饰线"""
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE.RECTANGLE
        Inches(0.8), Inches(top), Inches(1.2), Inches(0.04))
    shape.fill.solid()
    shape.fill.fore_color.rgb = ACCENT
    shape.line.fill.background()

def add_table(slide, headers, rows, left, top, width, height, col_widths=None):
    """添加表格"""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top),
                                         Inches(width), Inches(height))
    table = table_shape.table

    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    # 表头
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = h
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(13)
            p.font.bold = True
            p.font.color.rgb = WHITE
            p.font.name = "Microsoft YaHei"
            p.alignment = PP_ALIGN.CENTER
        cell.fill.solid()
        cell.fill.fore_color.rgb = TABLE_HEADER

    # 数据行
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r + 1, c)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(12)
                p.font.color.rgb = WHITE
                p.font.name = "Microsoft YaHei"
                p.alignment = PP_ALIGN.CENTER
            cell.fill.solid()
            bg_color = RGBColor(0x2C, 0x3E, 0x50) if r % 2 == 0 else RGBColor(0x34, 0x49, 0x5E)
            cell.fill.fore_color.rgb = bg_color

    return table

def add_image_safe(slide, path, left, top, width, height=None):
    """安全添加图片"""
    if not os.path.exists(path):
        add_text_box(slide, left, top, width, 0.5,
                     f"[图片未找到: {os.path.basename(path)}]",
                     font_size=14, color=DARK_GRAY)
        return
    if height:
        slide.shapes.add_picture(path, Inches(left), Inches(top), Inches(width), Inches(height))
    else:
        slide.shapes.add_picture(path, Inches(left), Inches(top), Inches(width))

# ============================================================
# 第1页: 封面
# ============================================================
slide1 = prs.slides.add_slide(prs.slide_layouts[6])  # 空白
add_bg(slide1)

add_text_box(slide1, 0.8, 1.8, 11.5, 1.2,
             "基于机器学习的\n机械加工厂区用电负荷分析与预测",
             font_size=42, bold=True, color=WHITE, alignment=PP_ALIGN.LEFT)

add_accent_line(slide1, top=3.4)

add_text_box(slide1, 0.8, 3.8, 11.5, 0.6,
             "LSTM（长短期记忆网络） vs  TCN（时序卷积网络）对比研究",
             font_size=24, color=ACCENT, bold=True)

add_text_box(slide1, 0.8, 5.5, 11.5, 0.5,
             "答辩人：XXX    |    指导教师：XXX    |    2026年6月",
             font_size=18, color=LIGHT_GRAY)

# 底部装饰
shape = slide1.shapes.add_shape(1, Inches(0), Inches(7.2), Inches(13.333), Inches(0.3))
shape.fill.solid()
shape.fill.fore_color.rgb = ACCENT
shape.line.fill.background()

# ============================================================
# 第2页: 研究背景与意义
# ============================================================
slide2 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide2)
add_title(slide2, "一、研究背景与意义")
add_accent_line(slide2)

# 左侧 - 背景
lines_bg = [
    ("▎研究背景", True),
    ("● 制造业用电占全社会用电量 50% 以上，机械加工厂是高耗能场景", False),
    ("● 电价峰谷差可达 3-4 倍，不合理的用电安排导致成本大幅增加", False),
    ("● 传统工厂靠经验排班，缺乏数据驱动的负荷预测手段", False),
    ("● 智能电网 + 工业物联网推广，采集了大量用电数据但未充分利用", False),
    ("", False),
    ("▎研究意义", True),
    ("● 提前预测用电负荷 → 指导生产排程优化，实现削峰填谷", False),
    ("● 精确预测误差每降低 1% → 可节约数万元的电力成本", False),
    ("● 对比 LSTM vs TCN — 为工厂选择预测方案提供实证依据", False),
]
add_body(slide2, lines_bg, top=1.6, font_size=15, width=11.5)

# ============================================================
# 第3页: 研究现状
# ============================================================
slide3 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide3)
add_title(slide3, "二、国内外研究现状")
add_accent_line(slide3)

# 左栏 - 传统方法
add_text_box(slide3, 0.8, 1.8, 5.3, 0.5, "传统方法", font_size=22, bold=True, color=ACCENT)
lines_traditional = [
    ("ARIMA / SARIMA — 经典统计时序", False),
    ("  ✗ 假设数据线性、平稳，工厂负荷不满足", False),
    ("  ✗ 无法融合温度、工作日等外生变量", False),
    ("SVR（支持向量回归）", False),
    ("  ✗ 核方法小样本好，但大数据下训练慢", False),
    ("  ✗ 时序建模能力弱", False),
    ("XGBoost / 随机森林", False),
    ("  ✗ 需要大量人工特征工程", False),
    ("  ✗ 不能直接建模时间依赖性", False),
]
add_body(slide3, lines_traditional, top=2.5, left=0.8, font_size=13, width=5.3)

# 右栏 - 深度学习方法
add_text_box(slide3, 7.0, 1.8, 5.3, 0.5, "深度学习方法", font_size=22, bold=True, color=BLUE)
lines_dl = [
    ("LSTM（长短期记忆网络）", True),
    ("  ✓ 门控机制，擅长捕捉长时序依赖", False),
    ("  ✓ 可融合多维度外生特征", False),
    ("  ✓ 负荷预测领域最主流的深度学习模型", False),
    ("", False),
    ("TCN（时序卷积网络）", True),
    ("  ✓ 膨胀因果卷积 + 残差连接", False),
    ("  ✓ 并行计算，训练速度远超 LSTM", False),
    ("  ✓ 梯度稳定，无 RNN 的梯度消失问题", False),
    ("  ✓ 近年时序预测新方向，对比研究较少", False),
]
add_body(slide3, lines_dl, top=2.5, left=7.0, font_size=13, width=5.3)

# 底部结论
add_text_box(slide3, 0.8, 6.2, 11.5, 0.5,
             "👉 引出问题：LSTM 和 TCN 两种主流深度学习方法，在工厂用电负荷预测场景下谁更优？",
             font_size=18, bold=True, color=ACCENT)

# ============================================================
# 第4页: 数据介绍
# ============================================================
slide4 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide4)
add_title(slide4, "三、数据介绍")
add_accent_line(slide4)

# 左侧文字
lines_data = [
    ("▎数据来源：模拟机械加工厂区 2022-2024 年用电记录", True),
    ("", False),
    ("● 时间范围：2022-01-01 ~ 2024-12-31（3年）", False),
    ("● 数据粒度：逐小时，共 26,304 条", False),
    ("● 核心特征：", False),
    ("    - 时间特征：年/月/日/时/星期/工作日/节假日", False),
    ("    - 气象特征：环境温度 (-13 ~ +37°C)", False),
    ("    - 电价特征：峰(peak) / 平(flat) / 谷(valley) 时段", False),
    ("● 目标变量：load_kw（用电负荷，103~1642 kW）", False),
    ("● 数据质量：无缺失值，波动真实（含设备启停冲击）", False),
    ("", False),
    ("▎关键统计", True),
    ("● 均值 607 kW | 日最大负荷均值 1079 kW", False),
    ("● 工作日负荷 (705 kW) ≈ 非工作日 (234 kW) × 3", False),
    ("● 夏季最高 (694 kW) / 秋季最低 (544 kW)", False),
]
add_body(slide4, lines_data, top=1.5, left=0.8, font_size=14, width=5.5)

# 右侧数据分析图
add_image_safe(slide4, f"{RESULT_DIR}/factory_load_visualization.png",
               left=7.0, top=1.5, width=5.8, height=4.0)

# ============================================================
# 第5页: LSTM 算法原理
# ============================================================
slide5 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide5)
add_title(slide5, "四、LSTM — 长短期记忆网络")
add_accent_line(slide5)
add_subtitle(slide5, "循环架构 · 门控机制 · 串行时序建模")

# 左栏
lines_lstm = [
    ("▎核心思想", True),
    ("通过三个门（输入门、遗忘门、输出门）控制信息流，", False),
    ("选择性记忆/遗忘，解决长序列的梯度消失问题。", False),
    ("", False),
    ("▎三个门控公式", True),
    ("遗忘门：fₜ = σ(W_f · [h_{t-1}, x_t] + b_f)", False),
    ("  决定丢弃多少旧信息", False),
    ("输入门：iₜ = σ(W_i · [h_{t-1}, x_t] + b_i)", False),
    ("  决定写入多少新信息", False),
    ("输出门：oₜ = σ(W_o · [h_{t-1}, x_t] + b_o)", False),
    ("  决定输出多少信息", False),
    ("", False),
    ("▎在负荷预测中的应用", True),
    ("● 输入：过去168h（7天）的用电模式 + 温度 + 日历特征", False),
    ("● 记忆体学习工厂的日/周用电规律", False),
    ("● 输出：下一个小时的预测负荷", False),
]
add_body(slide5, lines_lstm, top=1.7, left=0.8, font_size=14, width=5.8)

# 右栏 - 架构特点
add_text_box(slide5, 7.3, 1.7, 5.5, 0.5, "▎架构特点", font_size=20, bold=True, color=WHITE)

add_table(slide5,
          ["特性", "LSTM", "说明"],
          [
              ["训练方式", "串行 (t→t+1)", "无法并行加速"],
              ["参数量", "中等 (~50K)", "门控结构 = 4×全连接"],
              ["长序列", "理论无限长", "实际受梯度流限制"],
              ["训练速度", "较慢", "时间步逐一计算"],
              ["过拟合风险", "中等", "Dropout + 正则化"],
              ["可解释性", "较低", "黑盒模型"],
          ],
          left=7.0, top=2.4, width=5.5, height=3.5,
          col_widths=[1.5, 1.8, 2.2])

# 底部补充
add_text_box(slide5, 1.0, 6.5, 11, 0.5,
             "Python 实现：TensorFlow/Keras  —  tensorflow.keras.layers.LSTM",
             font_size=14, color=DARK_GRAY)

# ============================================================
# 第6页: TCN 算法原理
# ============================================================
slide6 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide6)
add_title(slide6, "五、TCN — 时序卷积网络")
add_accent_line(slide6)
add_subtitle(slide6, "卷积架构 · 膨胀因果卷积 · 残差连接 · 并行计算")

lines_tcn = [
    ("▎两大核心机制", True),
    ("", False),
    ("1. 因果卷积 (Causal Convolution)", True),
    ('   ● 卷积核只向前看：时刻 t 的输出只依赖 t 及之前的数据', False),
    ('   ● 与普通卷积不同：不会偷看未来，保证预测的因果性', False),
    ("", False),
    ("2. 膨胀卷积 (Dilated Convolution)", True),
    ("   ● 膨胀率 d = 1, 2, 4, 8 ... 指数增长", False),
    ("   ● 感受野 = (k-1) × Σd + 1 ≈ 31小时（用4层就够）", False),
    ('   ● 相当于用很少的层数看到很远的历史', False),
    ("", False),
    ("3. 残差连接 (Residual Connection)", True),
    ("   ● 输入直接加到输出：output = Conv(input) + input", False),
    ("   ● 防止深层网络的梯度消失，让模型更好训练", False),
]
add_body(slide6, lines_tcn, top=1.7, left=0.8, font_size=16, width=5.8)

# 右栏：对比表
add_text_box(slide6, 7.3, 1.7, 5.5, 0.5, "▎LSTM vs TCN 对比", font_size=20, bold=True, color=WHITE)

add_table(slide6,
          ["维度", "LSTM (循环)", "TCN (卷积)"],
          [
              ["计算方式", "串行 (逐时间步)", "并行 (整序列)"],
              ["训练速度", "较慢", "快 2-10×"],
              ["梯度问题", "可能消失", "残差解决，极稳定"],
              ["感受野", "理论无限", "可精确控制"],
              ["参数量", "~50K", "~80K"],
              ["长序列", "中间状态可能遗忘", "膨胀扩展感受野"],
              ["适用场景", "强周期模式", "局部 + 全局模式"],
          ],
          left=7.0, top=2.4, width=5.5, height=3.8,
          col_widths=[1.4, 2.0, 2.1])

add_text_box(slide6, 1.0, 6.5, 11, 0.5,
             "Python 实现：TensorFlow/Keras  —  Conv1D (causal padding) + residual blocks",
             font_size=14, color=DARK_GRAY)

# ============================================================
# 第7页: 技术方案
# ============================================================
slide7 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide7)
add_title(slide7, "六、技术方案与特征工程")
add_accent_line(slide7)

# 流程图文字
add_text_box(slide7, 0.8, 1.7, 11.5, 0.5, "▎技术流程", font_size=22, bold=True, color=WHITE)

flow_steps = """
 数据加载  →  特征工程  →  标准化 + 滑动窗口  →  模型训练  →  评估 + 可视化
    │              │                │                  │              │
  CSV读取     时间循环编码     7天×24h=168步    TCN / LSTM    MAE/RMSE/R²
              滞后特征(24/168h)  80%训练 20%测试   30 epochs    四合一对比图
              滚动统计特征                          早停机制
"""

add_text_box(slide7, 0.8, 2.4, 11.5, 1.8, flow_steps, font_size=13, color=LIGHT_GRAY)

# 特征工程详情
add_text_box(slide7, 0.8, 3.9, 11.5, 0.5, "▎特征工程（13个特征 → 168步序列）", font_size=22, bold=True, color=WHITE)

add_table(slide7,
          ["类别", "特征名", "编码方式", "作用"],
          [
              ["时间循环", "hour_sin, hour_cos", "sin/cos 循环编码", "避免 0/23 断裂"],
              ["时间循环", "weekday_sin, weekday_cos", "sin/cos 循环编码", "捕捉周期性"],
              ["日历", "is_workday, is_holiday, is_rest", "0/1 布尔", "工作日模式"],
              ["气象", "temperature_c", "连续值", "温度-空调负荷"],
              ["电价", "peak_encoded", "0/1/2 编码", "峰谷用电行为"],
              ["滞后", "lag_24h, lag_168h", "shift 滞后", "昨日/上周同期"],
              ["滚动", "rolling_mean_24h, rolling_std_24h", "24h窗口统计", "近期趋势+波动"],
          ],
          left=0.8, top=4.5, width=11.5, height=2.7,
          col_widths=[1.8, 3.2, 2.8, 3.7])

add_text_box(slide7, 1.0, 7.0, 5, 0.3,
             "⚠ 时间序列严格按时间顺序划分，绝不随机打乱！",
             font_size=13, bold=True, color=ACCENT)

# ============================================================
# 第8页: 实验结果
# ============================================================
slide8 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide8)
add_title(slide8, "七、实验结果对比")
add_accent_line(slide8)

# 结果汇总表
add_text_box(slide8, 0.8, 1.7, 5.5, 0.5, "▎模型性能汇总", font_size=20, bold=True, color=WHITE)

add_table(slide8,
          ["指标", "TCN", "LSTM", "优胜"],
          [
              ["MAE (kW)", "50.80", "51.20", "TCN ↓"],
              ["RMSE (kW)", "74.78", "68.34", "LSTM ↓"],
              ["R²", "0.9583", "0.9652", "LSTM ↑"],
              ["训练时间", "~5,030 秒", "~1,076 秒", "LSTM 快"],
          ],
          left=0.8, top=2.4, width=5.5, height=2.5,
          col_widths=[1.3, 1.3, 1.3, 1.6])

# 分析
lines_result = [
    ("▎结果分析", True),
    ("● LSTM RMSE 低 6.4 kW → 在捕捉工厂日/周周期性用电模式上更精准", False),
    ("● TCN MAE 略低 → 对极端尖峰负荷的偏差更小", False),
    ("● 两个模型 R² 均 > 0.95 → 深度学习整体效果优秀", False),
    ("", False),
    ("▎结论", True),
    ("● 精度优先 → 选 LSTM（门控机制适合强时序模式）", False),
    ("● 训练速度 → LSTM 快 4.7 倍（参数量仅 TCN 的 1/3），TCN 梯度更稳定", False),
    ("● 工厂场景推荐：LSTM 为主预测模型，TCN 为快速校验模型", False),
]
add_body(slide8, lines_result, top=2.4, left=7.0, font_size=15, width=5.5)

# 底部贴对比图
add_image_safe(slide8, f"{RESULT_DIR}/model_comparison.png",
               left=0.8, top=5.1, width=11.5, height=2.2)

# ============================================================
# 第9页: 预期成果与进度
# ============================================================
slide9 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide9)
add_title(slide9, "八、预期成果与进度安排")
add_accent_line(slide9)

lines_outcome = [
    ("▎预期成果", True),
    ("1. 完成 LSTM 和 TCN 两种深度学习模型的用电负荷预测实现", False),
    ("2. 系统对比两种模型在精度、速度、可解释性上的差异", False),
    ("3. 为机械加工厂区提供数据驱动的用电预测与优化建议", False),
    ("4. 产出可复现的 Python 代码 + 可视化结果 + 论文", False),
    ("", False),
    ("▎创新点", True),
    ("● 首次在工厂用电场景下系统对比 TCN vs LSTM", False),
    ("● 融合电价峰谷时段作为特征，提升预测精度", False),
    ('● 从「精度 + 速度 + 稳定性」三个维度给出选型建议', False),
]
add_body(slide9, lines_outcome, top=1.6, left=0.8, font_size=16, width=11.5)

# 进度表
add_text_box(slide9, 0.8, 4.5, 5.5, 0.5, "▎进度安排", font_size=20, bold=True, color=WHITE)

add_table(slide9,
          ["阶段", "时间", "任务"],
          [
              ["1. 文献调研", "第1-2周", "LSTM/TCN 论文 + 负荷预测综述"],
              ["2. 数据处理", "第3周", "特征工程 + 数据探索可视化"],
              ["3. 模型实现", "第4-6周", "LSTM + TCN 编码、训练、调参"],
              ["4. 实验对比", "第7-8周", "多维度对比实验 + 消融实验"],
              ["5. 论文撰写", "第9-12周", "论文 + PPT + 答辩准备"],
          ],
          left=0.8, top=5.1, width=8.0, height=2.2,
          col_widths=[2.0, 2.0, 4.0])

# ============================================================
# 第10页: 致谢
# ============================================================
slide10 = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide10)

add_text_box(slide10, 0.8, 2.5, 11.5, 1.0,
             "感谢聆听  敬请指导",
             font_size=48, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)

add_accent_line(slide10)
# 把线居中不好调，就这样

add_text_box(slide10, 0.8, 4.2, 11.5, 0.6,
             "基于机器学习的机械加工厂区用电负荷分析与预测",
             font_size=22, color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

add_text_box(slide10, 0.8, 5.0, 11.5, 0.5,
             "LSTM vs TCN 对比研究    |    答辩人：XXX",
             font_size=18, color=DARK_GRAY, alignment=PP_ALIGN.CENTER)

# 底部装饰
shape = slide10.shapes.add_shape(1, Inches(0), Inches(7.2), Inches(13.333), Inches(0.3))
shape.fill.solid()
shape.fill.fore_color.rgb = ACCENT
shape.line.fill.background()

# ============================================================
# 保存
# ============================================================
output_path = f"{RESULT_DIR}/开题答辩_LSTM_vs_TCN.pptx"
prs.save(output_path)
print(f"[OK] PPT saved: {output_path}")
print(f"     Total slides: {len(prs.slides)}")
print(f"     Format: 16:9 widescreen")
