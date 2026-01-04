import streamlit as st
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from typing import Optional, Dict, Any
import time

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入项目模块
from src.fire_detection.data.processor import FireDataProcessor
from src.fire_detection.data.split import grouped_split_and_scale, grouped_sequence_split_and_scale
from src.fire_detection.models.dnn import FireDNNClassifier
from src.fire_detection.models.transformer import FireTransformerClassifier
from src.fire_detection.training.trainer import SupervisedTrainer, TrainConfig
from src.fire_detection.utils.paths import load_synthetic_csv, save_json, plot_confusion_matrix
from src.fire_detection.evaluation.metrics import compute_classification_metrics
from src.fire_detection.synth.generator import FireDataSyntheticGenerator

# 设置页面配置
st.set_page_config(
    page_title='火灾检测实验室',
    layout='wide',
    initial_sidebar_state='expanded'
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        margin-bottom: 1rem;
    }
    .method-card {
        background-color: #F8F9FA;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #FF6B6B;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #E8F4F8;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 1rem;
    }
    .success-message {
        background-color: #D4EDDA;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #28A745;
    }
</style>
""", unsafe_allow_html=True)

# 缓存数据加载
@st.cache_data
def load_fire_data():
    """加载火灾数据"""
    try:
        processor = FireDataProcessor()
        data = processor.load_and_process_data()
        return data, processor
    except Exception as e:
        st.error(f"数据加载失败: {e}")
        return None, None

# 侧边栏导航
def create_sidebar():
    """创建侧边栏导航"""
    st.sidebar.markdown("# 火灾检测实验室")
    st.sidebar.markdown("---")
    
    pages = {
        "项目概览": "overview",
        "数据探索": "data_exploration", 
        "数据合成": "data_synthesis",
        "模型训练": "model_training",
        "模型评估": "model_evaluation",
        "对比分析": "comparison_analysis",
        "系统设置": "settings"
    }
    
    selected_page = st.sidebar.radio("选择功能模块", list(pages.keys()))
    return pages[selected_page]

def show_overview():
    """显示项目概览页面"""
    st.markdown('<h1 class="main-header">火灾检测数据合成与分类系统</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>4种合成方法</h3>
            <p>分布映射、模板匹配、时间序列增强、TGAN生成</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>2种模型架构</h3>
            <p>深度神经网络(DNN)、Transformer序列模型</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>全面评估</h3>
            <p>多维度指标、可视化对比、消融实验</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("## 🎯 项目特性")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 数据处理功能
        - **自动数据加载**: 支持多种数据路径配置
        - **智能预处理**: 特征标准化、标签编码
        - **分组划分**: 基于文件源的严格分组
        - **数据可视化**: 多维度数据探索和分析
        """)
        
        st.markdown("""
        ### 数据合成算法
        - **方法1**: 分布拟合 + 滑动窗口增强
        - **方法2**: 增强模板匹配算法
        - **方法3**: 优化时间序列增强
        - **方法4**: TGAN时间序列生成对抗网络
        """)
    
    with col2:
        st.markdown("""
        ### 模型架构
        - **DNN分类器**: 多层全连接神经网络
        - **Transformer**: 基于注意力机制的序列模型
        - **自动超参数**: 智能学习率调度和早停
        - **类别平衡**: 加权损失函数处理不平衡数据
        """)
        
        st.markdown("""
        ### 评估体系
        - **多种指标**: 准确率、精确率、召回率、F1-score
        - **混淆矩阵**: 详细的分类性能可视化
        - **ROC曲线**: 模型性能曲线分析
        - **对比实验**: 原始数据 vs 合成数据增强
        """)
    
    st.markdown("## 快速开始")
    
    st.info("""
    使用建议:
    1. 首先在 数据探索 页面查看数据分布和质量
    2. 在 数据合成 页面生成合成数据并对比效果
    3. 使用 模型训练 页面训练不同模型架构
    4. 在 模型评估 页面查看详细的性能指标
    5. 通过 对比分析 页面进行消融实验和方法对比
    """)

def show_data_exploration():
    """显示数据探索页面"""
    st.markdown('<h2 class="sub-header">数据探索与分析</h2>', unsafe_allow_html=True)
    
    # 加载数据
    data, processor = load_fire_data()
    
    if data is None:
        st.error("❌ 无法加载数据，请检查数据目录配置")
        return
    
    st.success("✅ 数据加载成功")
    
    # 数据基本信息
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("样本总数", len(data['labels']))
    with col2:
        st.metric("特征维度", data['features'].shape[1])
    with col3:
        st.metric("类别数量", len(np.unique(data['labels'])))
    with col4:
        st.metric("数据文件", len(np.unique(data['groups'])))
    
    # 类别分布
    st.markdown("### 📊 类别分布分析")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 类别分布饼图
        labels, counts = np.unique(data['original_labels'], return_counts=True)
        fig_pie = px.pie(values=counts, names=[f"状态{int(l)}" for l in labels], 
                        title="数据类别分布")
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # 类别分布条形图
        df_dist = pd.DataFrame({
            '状态': [f"状态{int(l)}" for l in labels],
            '样本数量': counts,
            '比例(%)': counts / counts.sum() * 100
        })
        fig_bar = px.bar(df_dist, x='状态', y='样本数量', 
                        title="类别样本数量", text='样本数量')
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # 特征分布
    st.markdown("### 📈 特征分布分析")
    
    features_df = pd.DataFrame(data['original_features'], 
                              columns=['eCO2', 'TVOC', 'MQ139', 'Temperature'])
    features_df['Status'] = data['original_labels']
    
    # 特征选择
    selected_features = st.multiselect(
        "选择要分析的特征", 
        ['eCO2', 'TVOC', 'MQ139', 'Temperature'],
        default=['eCO2', 'TVOC']
    )
    
    if selected_features:
        col1, col2 = st.columns(2)
        
        with col1:
            # 特征分布直方图
            for feature in selected_features:
                fig_hist = px.histogram(features_df, x=feature, color='Status',
                                      title=f"{feature} 分布直方图", 
                                      marginal="box")
                st.plotly_chart(fig_hist, use_container_width=True)
        
        with col2:
            # 特征相关性热图
            corr_matrix = features_df[selected_features].corr()
            fig_heatmap = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                                  title="特征相关性矩阵")
            st.plotly_chart(fig_heatmap, use_container_width=True)

def show_data_synthesis():
    """显示数据合成页面"""
    st.markdown('<h2 class="sub-header">数据合成实验室</h2>', unsafe_allow_html=True)
    
    # 方法介绍
    st.markdown("### 合成方法详解")
    
    methods_info = {
        "方法1: 分布拟合 + 滑动窗口": {
            "description": """
            **核心思想**: 通过统计分布拟合和滑动窗口技术生成合成数据
            
            **算法步骤**:
            1. 对每个特征拟合不同的概率分布（Weibull、对数正态、正态分布）
            2. 使用分位数函数生成新的数值序列
            3. 应用滑动窗口平滑技术减少噪声
            4. 局部标准差约束保持数据真实性
            
            **适用场景**: 适合具有明确统计特性的传感器数据
            """,
            "advantages": ["保持原始数据的统计特性", "计算效率高", "参数可控"],
            "parameters": {"分布类型": ["Weibull", "LogNormal", "Normal"], "窗口大小": 10, "噪声比例": 0.01}
        },
        "方法2: 增强模板匹配": {
            "description": """
            **核心思想**: 基于多尺度分解和智能重建的模板匹配算法
            
            **算法步骤**:
            1. 多尺度时间序列分解（长期趋势、中期变化、短期波动）
            2. 基于历史模式的智能趋势重建
            3. AR模型驱动的短期波动生成
            4. 统计匹配确保数据一致性
            
            **适用场景**: 适合具有复杂时间模式的火灾演化数据
            """,
            "advantages": ["保持时间序列特性", "适应复杂模式", "智能重建算法"],
            "parameters": {"长期窗口": 100, "中期窗口": 20, "AR系数": 0.5}
        },
        "方法3: 优化时间序列增强": {
            "description": """
            **核心思想**: 基于多窗口趋势分析和动量机制的序列增强
            
            **算法步骤**:
            1. 多窗口移动平均提取不同尺度趋势
            2. 残差分析识别数据变化模式
            3. 动量机制保持序列连续性
            4. 局部噪声注入增加数据多样性
            
            **适用场景**: 适合需要保持时间连续性的传感器序列
            """,
            "advantages": ["优秀的时间连续性", "自适应噪声控制", "轻量级算法"],
            "parameters": {"窗口尺寸": [3, 7, 15], "动量系数": 0.2, "噪声系数": 0.6}
        },
        "方法4: TGAN时间序列生成": {
            "description": """
            **核心思想**: 基于LSTM-GAN架构的深度生成模型
            
            **算法步骤**:
            1. LSTM生成器学习时间序列的长期依赖关系
            2. LSTM判别器区分真实和生成序列
            3. 对抗训练优化生成质量
            4. 统计匹配后处理确保数据一致性
            
            **适用场景**: 适合复杂的多变量时间序列生成任务
            """,
            "advantages": ["强大的表达能力", "学习复杂模式", "高质量生成"],
            "parameters": {"序列长度": 50, "隐藏维度": 128, "训练轮次": 200, "学习率": 0.0002}
        }
    }
    
    # 展示方法详情
    for method_name, info in methods_info.items():
        with st.expander(f"📖 {method_name}", expanded=False):
            st.markdown(info["description"])
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**优势特点**:")
                for adv in info["advantages"]:
                    st.markdown(f"- ✅ {adv}")
            
            with col2:
                st.markdown("**关键参数**:")
                for param, value in info["parameters"].items():
                    st.markdown(f"- 🔧 {param}: `{value}`")
    
    # 合成数据生成界面
    st.markdown("### 生成合成数据")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_methods = st.multiselect(
            "选择合成方法",
            ["method1", "method2", "method3", "method4"],
            default=["method1"],
            format_func=lambda x: {
                "method1": "方法1: 分布拟合+滑动窗口",
                "method2": "方法2: 增强模板匹配", 
                "method3": "方法3: 优化时间序列增强",
                "method4": "方法4: TGAN时间序列生成"
            }[x]
        )
    
    with col2:
        generate_btn = st.button("开始生成", type="primary")
        show_comparison = st.checkbox("生成对比图", value=True)
    
    if generate_btn and selected_methods:
        # 生成进度条
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # 初始化生成器
            generator = FireDataSyntheticGenerator()
            generator.load_data()
            
            for i, method in enumerate(selected_methods):
                status_text.text(f"正在执行 {method}...")
                progress_bar.progress((i + 0.5) / len(selected_methods))
                
                # 执行对应方法
                if method == "method1":
                    generator.method1_distribution_mapping()
                elif method == "method2":
                    generator.method2_template_matching()
                elif method == "method3":
                    generator.method3_time_series_enhancement()
                elif method == "method4":
                    generator.method4_tgan_synthesis()
                
                # 保存结果
                generator.save_synthetic_data(method)
                progress_bar.progress((i + 1) / len(selected_methods))
            
            status_text.text("✅ 生成完成！")
            st.success(f"成功生成 {len(selected_methods)} 种合成数据")
            
            # 显示对比图
            if show_comparison:
                generator.create_comparison_plot()
                generator.evaluate_results()
                
                # 显示生成的图片
                import glob
                plot_files = glob.glob("outputs/*散点图对比*.png")
                if plot_files:
                    st.markdown("### 合成数据质量对比")
                    st.image(plot_files[0], caption="合成数据散点图对比", use_column_width=True)
        
        except Exception as e:
            st.error(f"生成过程中出现错误: {e}")

def show_model_training():
    """显示模型训练页面"""
    st.markdown('<h2 class="sub-header">模型训练中心</h2>', unsafe_allow_html=True)
    
    # 模型选择
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox(
            "选择模型架构",
            ["DNN", "Transformer"],
            help="DNN适合表格数据，Transformer适合序列数据"
        )
    
    with col2:
        synthetic_method = st.selectbox(
            "选择合成数据扩增",
            ["none", "method1", "method2", "method3", "method4"],
            format_func=lambda x: {
                "none": "仅使用原始数据",
                "method1": "方法1: 分布拟合+滑动窗口",
                "method2": "方法2: 增强模板匹配",
                "method3": "方法3: 优化时间序列增强", 
                "method4": "方法4: TGAN时间序列生成"
            }[x]
        )
    
    # 训练参数配置
    st.markdown("### 训练参数配置")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        epochs = st.slider("训练轮次", 10, 500, 100, 10)
        batch_size = st.selectbox("批次大小", [16, 32, 64, 128], index=1)
    
    with col2:
        learning_rate = st.select_slider(
            "学习率", 
            options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
            value=1e-3,
            format_func=lambda x: f"{x:.1e}"
        )
        
        if model_type == "Transformer":
            seq_length = st.slider("序列长度", 5, 50, 10)
    
    with col3:
        early_stopping = st.checkbox("早停机制", value=True)
        save_model = st.checkbox("保存最佳模型", value=True)
    
    # 训练按钮
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("开始训练", type="primary", use_container_width=True):
            run_training_pipeline(
                model_type=model_type,
                synthetic_method=synthetic_method,
                epochs=epochs,
                learning_rate=learning_rate,
                batch_size=batch_size,
                seq_length=(seq_length if model_type == "Transformer" else None),
                early_stopping=early_stopping,
                save_model=save_model,
            )

def show_model_evaluation():
    """显示模型评估页面"""
    st.markdown('<h2 class="sub-header">模型评估与分析</h2>', unsafe_allow_html=True)

    import glob, json

    metrics_files = glob.glob("outputs/metrics_*.json")
    if not metrics_files:
        st.warning("⚠️ 未找到评估结果文件，请先在“模型训练”中训练模型以生成指标文件。")
        return

    st.success(f"✅ 找到 {len(metrics_files)} 个评估结果")

    selected_files = st.multiselect(
        "选择要分析的模型结果",
        metrics_files,
        default=metrics_files[:2] if len(metrics_files) >= 2 else metrics_files,
        format_func=lambda x: os.path.basename(x).replace('metrics_', '').replace('.json', '')
    )

    if not selected_files:
        st.info("请选择至少一个结果文件")
        return

    results = []
    for path in selected_files:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            data['file_name'] = os.path.basename(path).replace('metrics_', '').replace('.json', '')
            results.append(data)

    # 指标对比表
    st.markdown("### 指标对比表")
    table_df = pd.DataFrame([
        {
            '模型': r['file_name'],
            '准确率': f"{r.get('accuracy', 0):.3f}",
            '精确率': f"{r.get('precision_macro', 0):.3f}",
            '召回率': f"{r.get('recall_macro', 0):.3f}",
            'F1-Score': f"{r.get('f1_macro', 0):.3f}"
        }
        for r in results
    ])
    st.dataframe(table_df, use_container_width=True)

    # 雷达图
    st.markdown("### 指标雷达图")
    fig = go.Figure()
    for r in results:
        fig.add_trace(go.Scatterpolar(
            r=[r.get('accuracy', 0), r.get('precision_macro', 0), r.get('recall_macro', 0), r.get('f1_macro', 0)],
            theta=['准确率', '精确率', '召回率', 'F1-Score'],
            fill='toself',
            name=r['file_name']
        ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

    # 条形图
    st.markdown("### 指标条形图")
    bar_df = pd.DataFrame([
        {
            '模型': r['file_name'],
            '准确率': r.get('accuracy', 0),
            '精确率': r.get('precision_macro', 0),
            '召回率': r.get('recall_macro', 0),
            'F1-Score': r.get('f1_macro', 0)
        }
        for r in results
    ])
    st.plotly_chart(
        px.bar(bar_df.melt(id_vars=['模型'], var_name='指标', value_name='数值'), x='指标', y='数值', color='模型', barmode='group', title='各指标对比'),
        use_container_width=True
    )

    # 混淆矩阵与分类报告
    st.markdown("### 混淆矩阵与分类报告")
    cols = st.columns(len(results))
    for i, r in enumerate(results):
        with cols[i]:
            if 'confusion_matrix' in r:
                cm = np.array(r['confusion_matrix'])
                fig_cm, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_title(r['file_name'])
                st.pyplot(fig_cm)
            if 'classification_report' in r:
                with st.expander(f"📄 {r['file_name']} 分类报告"):
                    st.text(r['classification_report'])

def show_comparison_analysis():
    """显示对比分析页面"""
    st.markdown('<h2 class="sub-header">对比分析与消融实验</h2>', unsafe_allow_html=True)

    st.markdown("### 消融实验配置")
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_models = st.multiselect("选择模型", ["DNN", "Transformer"], default=["DNN", "Transformer"]) 
    with col2:
        selected_methods = st.multiselect(
            "选择合成方法",
            ["none", "method1", "method2", "method3", "method4"],
            default=["none", "method1", "method4"]
        )
    with col3:
        epochs = st.slider("每次实验训练轮次", 10, 200, 50, 10)

    if st.button("运行消融实验", type="primary"):
        run_ablation(selected_models, selected_methods, epochs)

    # 读取历史结果进行汇总分析
    st.markdown("### 历史结果对比分析")
    import glob, json
    files = glob.glob("outputs/metrics_*.json")
    if not files:
        st.info("暂无历史结果，请先运行训练/实验。")
        return

    all_rows = []
    for p in files:
        try:
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
                name = os.path.basename(p).replace('metrics_', '').replace('.json', '')
                parts = name.split('_')
                all_rows.append({
                    '模型': parts[0] if parts else 'unknown',
                    '方法': parts[1] if len(parts) > 1 else 'none',
                    '准确率': data.get('accuracy', 0),
                    '精确率': data.get('precision_macro', 0),
                    '召回率': data.get('recall_macro', 0),
                    'F1-Score': data.get('f1_macro', 0)
                })
        except Exception:
            pass

    if not all_rows:
        st.info("历史结果文件无法解析。")
        return

    df = pd.DataFrame(all_rows)
    st.dataframe(df.sort_values('F1-Score', ascending=False), use_container_width=True)

    # 方法效果对比
    st.markdown("#### 方法效果对比")
    by_method = df.groupby('方法')[['准确率', '精确率', '召回率', 'F1-Score']].mean().reset_index()
    st.plotly_chart(
        px.bar(by_method.melt(id_vars=['方法'], var_name='指标', value_name='分数'), x='方法', y='分数', color='指标', barmode='group', title='不同方法的平均性能'),
        use_container_width=True
    )

    # 模型对比
    st.markdown("#### 模型架构对比")
    by_model = df.groupby('模型')[['准确率', '精确率', '召回率', 'F1-Score']].mean().reset_index()
    st.plotly_chart(
        px.bar(by_model.melt(id_vars=['模型'], var_name='指标', value_name='分数'), x='模型', y='分数', color='指标', barmode='group', title='不同模型的平均性能'),
        use_container_width=True
    )

    # 热力图
    st.markdown("#### 性能热力图")
    try:
        pivot_acc = df.pivot_table(values='准确率', index='模型', columns='方法', aggfunc='mean')
        pivot_f1 = df.pivot_table(values='F1-Score', index='模型', columns='方法', aggfunc='mean')
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(px.imshow(pivot_acc.values, x=pivot_acc.columns, y=pivot_acc.index, text_auto='.3f', title='准确率热力图'), use_container_width=True)
        with col2:
            st.plotly_chart(px.imshow(pivot_f1.values, x=pivot_f1.columns, y=pivot_f1.index, text_auto='.3f', title='F1-Score热力图'), use_container_width=True)
    except Exception:
        pass

    # 最佳组合
    st.markdown("#### 最佳配置推荐")
    if len(df) > 0 and df['准确率'].max() > 0:
        best_acc = df.loc[df['准确率'].idxmax()]
        best_f1 = df.loc[df['F1-Score'].idxmax()]
        c1, c2 = st.columns(2)
        with c1:
            st.success(f"最高准确率: 模型={best_acc['模型']}, 方法={best_acc['方法']}, 值={best_acc['准确率']:.3f}")
        with c2:
            st.success(f"最高F1: 模型={best_f1['模型']}, 方法={best_f1['方法']}, 值={best_f1['F1-Score']:.3f}")
    else:
        st.warning("暂无有效的实验结果用于推荐最佳配置")

def run_ablation(models, methods, epochs):
    """运行消融实验"""
    total = len(models) * len(methods)
    if total == 0:
        st.error("请选择至少一个模型与一个方法")
        return
    
    progress = st.progress(0)
    status = st.empty()
    results_summary = []
    done = 0
    
    st.markdown("### 📋 实验进度")
    results_table = st.empty()
    
    for m in models:
        for meth in methods:
            status.text(f"🔬 运行实验: {m} + {meth} ({done+1}/{total})")
            
            try:
                result = train_and_evaluate(
                    model_type=m,
                    synthetic_method=meth,
                    epochs=epochs,
                    learning_rate=1e-3,
                    batch_size=32,
                    seq_length=10 if m == 'Transformer' else None,
                    early_stopping=True,
                    save_model=True,
                    silent=True,
                )
                
                if result is not None:
                    metrics, _, _ = result
                    results_summary.append({
                        '模型': m,
                        '方法': meth,
                        '准确率': f"{metrics.get('accuracy', 0):.3f}",
                        'F1-Score': f"{metrics.get('f1_macro', 0):.3f}",
                        '状态': '✅ 成功'
                    })
                else:
                    results_summary.append({
                        '模型': m,
                        '方法': meth,
                        '准确率': '0.000',
                        'F1-Score': '0.000',
                        '状态': '❌ 失败'
                    })
                    
            except Exception as e:
                results_summary.append({
                    '模型': m,
                    '方法': meth,
                    '准确率': '0.000',
                    'F1-Score': '0.000',
                    '状态': f'❌ 错误: {str(e)[:30]}'
                })
            
            done += 1
            progress.progress(done / total)
            
            # 实时更新结果表
            if results_summary:
                results_table.dataframe(
                    pd.DataFrame(results_summary), 
                    use_container_width=True
                )
    
    status.text("✅ 消融实验完成")
    
    # 最终结果汇总
    if results_summary:
        st.markdown("### 📊 实验结果汇总")
        final_df = pd.DataFrame(results_summary)
        st.dataframe(final_df, use_container_width=True)
        
        # 成功率统计
        success_count = len([r for r in results_summary if r['状态'] == '✅ 成功'])
        st.info(f"实验成功率: {success_count}/{total} ({success_count/total*100:.1f}%)")
    else:
        st.error("所有实验都失败了，请检查数据和配置")

def run_training_pipeline(model_type, synthetic_method, epochs, learning_rate, batch_size, seq_length, early_stopping, save_model):
    res = train_and_evaluate(
        model_type=model_type,
        synthetic_method=synthetic_method,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        seq_length=seq_length,
        early_stopping=early_stopping,
        save_model=save_model,
        silent=False,
    )
    if res is None:
        return
    metrics, model_path, metrics_filename = res
    # 展示结果
    st.markdown("### 📈 训练结果")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("准确率", f"{metrics.get('accuracy', 0):.3f}")
    with c2:
        st.metric("精确率", f"{metrics.get('precision_macro', 0):.3f}")
    with c3:
        st.metric("召回率", f"{metrics.get('recall_macro', 0):.3f}")
    with c4:
        st.metric("F1-Score", f"{metrics.get('f1_macro', 0):.3f}")
    if 'confusion_matrix' in metrics:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(np.array(metrics['confusion_matrix']), annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title('混淆矩阵')
        st.pyplot(fig)
    if 'classification_report' in metrics:
        st.markdown("### 📋 分类报告")
        st.text(metrics['classification_report'])
    if model_path:
        st.success(f"💾 模型已保存: {model_path}")
    if metrics_filename:
        st.success(f"📊 指标已保存: outputs/{metrics_filename}")

def train_and_evaluate(model_type: str, synthetic_method: str, epochs: int, learning_rate: float, batch_size: int, seq_length: Optional[int], early_stopping: bool, save_model: bool, silent: bool=False):
    """训练和评估模型"""
    try:
        if not silent:
            p = st.progress(0)
            s = st.empty()
            s.text("加载数据...")

        processor = FireDataProcessor()
        data = processor.load_and_process_data()
        X, y, groups = data['features'], data['labels'], data['groups']

        if not silent:
            st.info(f"原始数据: {len(X)} 个样本, {len(np.unique(y))} 个类别")
            p.progress(0.2)
            s.text("加载合成数据...")

        extra_pair = (None, None)
        if synthetic_method != 'none':
            Xs, ys = load_synthetic_csv(synthetic_method)
            if Xs is not None:
                extra_pair = (Xs, ys)
                if not silent:
                    st.info(f"合成数据: {len(Xs)} 个样本")
            else:
                if not silent:
                    st.warning(f"未找到合成数据文件: {synthetic_method}")

        if not silent:
            p.progress(0.35)
            s.text("划分与标准化...")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if model_type == 'DNN':
            tl, vl, tel, (X_test, y_test), _ = grouped_split_and_scale(
                X, y, groups, batch_size=batch_size,
                extra_train_features=extra_pair[0],
                extra_train_labels=extra_pair[1],
                extra_max_ratio=0.3
            )
            model = FireDNNClassifier(input_dim=4, hidden_dims=[128, 64, 32], num_classes=len(np.unique(y)))
            X_test_tensor = torch.FloatTensor(X_test).to(device)
        else:
            seq_len = seq_length or 10
            tl, vl, tel, (X_test, y_test), _ = grouped_sequence_split_and_scale(
                X, y, groups, seq_length=seq_len, batch_size=batch_size,
                extra_train_features=extra_pair[0],
                extra_train_labels=extra_pair[1],
                extra_max_ratio=0.3
            )
            model = FireTransformerClassifier(input_dim=4, d_model=64, num_heads=8, num_layers=3, d_ff=128, num_classes=len(np.unique(y)))
            X_test_tensor = torch.FloatTensor(X_test).to(device)

        if len(X_test) == 0 or len(y_test) == 0:
            if not silent:
                st.error("测试集为空，请检查数据划分设置")
            return None

        train_size = sum(len(batch[0]) for batch in tl)
        val_size = sum(len(batch[0]) for batch in vl) if vl else 0
        test_size = len(X_test)

        if not silent:
            st.info(f"数据划分 - 训练: {train_size}, 验证: {val_size}, 测试: {test_size}")
            p.progress(0.55)
            s.text("训练中...")

        # 基于训练集标签计算类别权重，避免信息泄漏
        train_labels = []
        for batch in tl:
            train_labels.extend(batch[1].numpy())
        train_labels = np.array(train_labels)
        
        class_counts = np.bincount(train_labels)
        class_weights = (class_counts.sum() / (len(class_counts) * np.maximum(class_counts, 1))).astype(np.float32)

        trainer = SupervisedTrainer(model, device)
        # 修复早停参数传递，确保传入整数而不是None
        early_stopping_patience = 10 if early_stopping else 10000  # 禁用早停时设为极大值
        cfg = TrainConfig(num_epochs=epochs, learning_rate=learning_rate, class_weights=class_weights, early_stopping_patience=early_stopping_patience)
        _ = trainer.train(tl, vl, cfg)

        if not silent:
            p.progress(0.8)
            s.text("评估中...")

        model.eval()
        with torch.no_grad():
            logits = model(X_test_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

        if len(preds) == 0:
            if not silent:
                st.error("模型预测结果为空")
            return None

        if not silent:
            st.info(f"预测结果 - 预测类别: {np.unique(preds).tolist()}, 真实类别: {np.unique(y_test).tolist()}")

        metrics = compute_classification_metrics(y_test, preds, probs)

        if not silent and metrics.get('accuracy', 0) == 0:
            st.warning("模型准确率为0，可能存在以下问题：")
            st.text(f"- 预测值分布: {np.bincount(preds)}")
            st.text(f"- 真实值分布: {np.bincount(y_test)}")
            st.text(f"- 预测概率范围: [{probs.min():.3f}, {probs.max():.3f}]")

        metrics_filename = f"metrics_{model_type.lower()}_{synthetic_method}.json"
        save_json(metrics_filename, metrics)

        model_path = None
        if save_model:
            model_path = f"outputs/best_{model_type.lower()}_model_{synthetic_method}.pth"
            torch.save(model.state_dict(), model_path)

        if not silent:
            p.progress(1.0)
            s.text("完成")

        return metrics, model_path, metrics_filename
    except Exception as e:
        # 改进错误处理，打印异常信息便于调试
        if not silent:
            st.error(f"训练过程中出现错误: {str(e)}")
        print(f"训练错误: {e}")
        return None

def show_settings():
    """显示系统设置页面"""
    st.markdown('<h2 class="sub-header">系统设置</h2>', unsafe_allow_html=True)
    
    # 数据路径配置
    st.markdown("### 数据路径配置")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**当前数据目录搜索顺序**:")
        search_paths = [
            "环境变量 DATA_DIR",
            "data/raw/Indoor Laboratory Fire Dataset",
            "Indoor Laboratory Fire Dataset"
        ]
        
        for i, path in enumerate(search_paths, 1):
            st.text(f"{i}. {path}")
    
    with col2:
        st.markdown("**数据目录状态检查**:")
        
        # 检查各个路径
        env_data_dir = os.getenv("DATA_DIR")
        if env_data_dir:
            exists = os.path.exists(env_data_dir)
            st.text(f"🌍 环境变量: {'✅' if exists else '❌'} {env_data_dir}")
        else:
            st.text("🌍 环境变量: 未设置")
        
        standard_path = "data/raw/Indoor Laboratory Fire Dataset"
        exists = os.path.exists(standard_path)
        st.text(f"📂 标准路径: {'✅' if exists else '❌'} {standard_path}")
        
        legacy_path = "Indoor Laboratory Fire Dataset"
        exists = os.path.exists(legacy_path)
        st.text(f"📁 旧版路径: {'✅' if exists else '❌'} {legacy_path}")
    
    # 输出目录和结果文件管理
        st.markdown("### 输出管理")
    
    output_dir = "outputs"
    output_exists = os.path.exists(output_dir)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.text(f"输出目录: {output_dir}")
        st.text(f"状态: {'✅ 存在' if output_exists else '❌ 不存在'}")
        
        if not output_exists:
            if st.button("🔧 创建输出目录"):
                os.makedirs(output_dir)
                st.success("✅ 输出目录创建成功")
                st.experimental_rerun()
    
    with col2:
        if output_exists:
            import glob
            
            # 统计文件类型
            metrics_files = glob.glob("outputs/metrics_*.json")
            model_files = glob.glob("outputs/best_*.pth") + glob.glob("outputs/*_model*.pth")
            csv_files = glob.glob("outputs/*.csv")
            image_files = glob.glob("outputs/*.png") + glob.glob("outputs/*.jpg")
            
            st.text(f"📊 指标文件: {len(metrics_files)}")
            st.text(f"🤖 模型文件: {len(model_files)}")
            st.text(f"📄 CSV文件: {len(csv_files)}")
            st.text(f"🖼️ 图像文件: {len(image_files)}")
    
    # 指标文件诊断
    st.markdown("### 指标文件诊断")
    
    if st.button("🔍 诊断指标文件"):
        diagnose_metrics_files()
    
    # 清理工具
    st.markdown("### 清理工具")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🗑️ 清理缓存"):
            st.cache_data.clear()
            st.success("✅ 缓存已清理")
    
    with col2:
        if st.button("📁 清理输出目录"):
            if output_exists:
                import shutil
                shutil.rmtree(output_dir)
                os.makedirs(output_dir)
                st.success("✅ 输出目录已清理")
            else:
                st.info("输出目录不存在")
    
    with col3:
        if st.button("🔄 重置应用"):
            st.experimental_rerun()

def diagnose_metrics_files():
    """诊断指标文件"""
    import glob
    import json
    
    metrics_files = glob.glob("outputs/metrics_*.json")
    
    if not metrics_files:
        st.info("未找到指标文件")
        return
    
    st.markdown("#### 📋 指标文件诊断结果")
    
    diagnosis_results = []
    
    for file_path in metrics_files:
        file_name = os.path.basename(file_path)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 检查关键指标
            accuracy = data.get('accuracy', 0)
            f1_macro = data.get('f1_macro', 0)
            precision_macro = data.get('precision_macro', 0)
            recall_macro = data.get('recall_macro', 0)
            
            # 诊断状态
            if accuracy == 0 and f1_macro == 0:
                status = "❌ 所有指标为0"
                issue = "可能的训练失败"
            elif accuracy > 0.9:
                status = "✅ 优秀"
                issue = "无问题"
            elif accuracy > 0.7:
                status = "🟡 良好"  
                issue = "性能可接受"
            elif accuracy > 0.5:
                status = "🟠 一般"
                issue = "性能有待提升"
            else:
                status = "🔴 较差"
                issue = "性能很差，需要调优"
            
            diagnosis_results.append({
                '文件名': file_name,
                '准确率': f"{accuracy:.3f}",
                'F1-Score': f"{f1_macro:.3f}",
                '精确率': f"{precision_macro:.3f}",
                '召回率': f"{recall_macro:.3f}",
                '状态': status,
                '诊断': issue
            })
            
        except Exception as e:
            diagnosis_results.append({
                '文件名': file_name,
                '准确率': 'N/A',
                'F1-Score': 'N/A', 
                '精确率': 'N/A',
                '召回率': 'N/A',
                '状态': '❌ 解析失败',
                '诊断': f"文件损坏: {str(e)[:30]}"
            })
    
    if diagnosis_results:
        df = pd.DataFrame(diagnosis_results)
        st.dataframe(df, use_container_width=True)
        
        # 统计汇总
        good_count = len([r for r in diagnosis_results if '✅' in r['状态']])
        bad_count = len([r for r in diagnosis_results if '❌' in r['状态']])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("总文件数", len(diagnosis_results))
        with col2:
            st.metric("正常文件", good_count)
        with col3:
            st.metric("异常文件", bad_count)
        
        if bad_count > 0:
            st.warning(f"发现 {bad_count} 个问题文件，建议重新训练相关模型")

# 主应用
def main():
    """主应用函数"""
    
    # 侧边栏导航
    current_page = create_sidebar()
    
    # 根据选择显示不同页面
    if current_page == "overview":
        show_overview()
    elif current_page == "data_exploration":
        show_data_exploration()
    elif current_page == "data_synthesis":
        show_data_synthesis()
    elif current_page == "model_training":
        show_model_training()
    elif current_page == "model_evaluation":
        show_model_evaluation()
    elif current_page == "comparison_analysis":
        show_comparison_analysis()
    elif current_page == "settings":
        show_settings()
    
    # 页脚
    st.markdown("---")
    st.markdown("🔥 **火灾检测实验室** | 基于深度学习的数据合成与分类系统")

if __name__ == "__main__":
    main()
