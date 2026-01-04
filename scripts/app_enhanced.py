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
    page_icon='🔥',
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
    st.sidebar.markdown("# 🔥 火灾检测实验室")
    st.sidebar.markdown("---")
    
    pages = {
        "📊 项目概览": "overview",
        "🔍 数据探索": "data_exploration", 
        "🧪 数据合成": "data_synthesis",
        "🤖 模型训练": "model_training",
        "📈 模型评估": "model_evaluation",
        "🔬 对比分析": "comparison_analysis",
        "⚙️ 系统设置": "settings"
    }
    
    selected_page = st.sidebar.radio("选择功能模块", list(pages.keys()))
    return pages[selected_page]

def show_overview():
    """显示项目概览页面"""
    st.markdown('<h1 class="main-header">🔥 火灾检测数据合成与分类系统</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🔬 4种合成方法</h3>
            <p>分布映射、模板匹配、时间序列增强、TGAN生成</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 2种模型架构</h3>
            <p>深度神经网络(DNN)、Transformer序列模型</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 全面评估</h3>
            <p>多维度指标、可视化对比、消融实验</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("## 🎯 项目特性")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📋 数据处理功能
        - **自动数据加载**: 支持多种数据路径配置
        - **智能预处理**: 特征标准化、标签编码
        - **分组划分**: 基于文件源的严格分组
        - **数据可视化**: 多维度数据探索和分析
        """)
        
        st.markdown("""
        ### 🧬 数据合成算法
        - **方法1**: 分布拟合 + 滑动窗口增强
        - **方法2**: 增强模板匹配算法
        - **方法3**: 优化时间序列增强
        - **方法4**: TGAN时间序列生成对抗网络
        """)
    
    with col2:
        st.markdown("""
        ### 🤖 模型架构
        - **DNN分类器**: 多层全连接神经网络
        - **Transformer**: 基于注意力机制的序列模型
        - **自动超参数**: 智能学习率调度和早停
        - **类别平衡**: 加权损失函数处理不平衡数据
        """)
        
        st.markdown("""
        ### 📊 评估体系
        - **多种指标**: 准确率、精确率、召回率、F1-score
        - **混淆矩阵**: 详细的分类性能可视化
        - **ROC曲线**: 模型性能曲线分析
        - **对比实验**: 原始数据 vs 合成数据增强
        """)
    
    st.markdown("## 🚀 快速开始")
    
    st.info("""
    💡 **使用建议**:
    1. 首先在 **数据探索** 页面查看数据分布和质量
    2. 在 **数据合成** 页面生成合成数据并对比效果
    3. 使用 **模型训练** 页面训练不同模型架构
    4. 在 **模型评估** 页面查看详细的性能指标
    5. 通过 **对比分析** 页面进行消融实验和方法对比
    """)

def show_data_exploration():
    """显示数据探索页面"""
    st.markdown('<h2 class="sub-header">🔍 数据探索与分析</h2>', unsafe_allow_html=True)
    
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
    st.markdown('<h2 class="sub-header">🧪 数据合成实验室</h2>', unsafe_allow_html=True)
    
    # 方法介绍
    st.markdown("### 📚 合成方法详解")
    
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
    st.markdown("### 🚀 生成合成数据")
    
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
        generate_btn = st.button("🔬 开始生成", type="primary")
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
                    st.markdown("### 📊 合成数据质量对比")
                    st.image(plot_files[0], caption="合成数据散点图对比", use_column_width=True)
        
        except Exception as e:
            st.error(f"生成过程中出现错误: {e}")

def show_model_training():
    """显示模型训练页面"""
    st.markdown('<h2 class="sub-header">🤖 模型训练中心</h2>', unsafe_allow_html=True)
    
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
    st.markdown("### ⚙️ 训练参数配置")
    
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
        if st.button("🚀 开始训练", type="primary", use_container_width=True):
            st.info("训练功能请参考原版 app.py 中的 run_experiment 函数实现")

def show_model_evaluation():
    """显示模型评估页面"""
    st.markdown('<h2 class="sub-header">📈 模型评估与分析</h2>', unsafe_allow_html=True)
    st.info("评估功能正在开发中，敬请期待！")

def show_comparison_analysis():
    """显示对比分析页面"""
    st.markdown('<h2 class="sub-header">🔬 对比分析与消融实验</h2>', unsafe_allow_html=True)
    st.info("对比分析功能正在开发中，敬请期待！")

def show_settings():
    """显示系统设置页面"""
    st.markdown('<h2 class="sub-header">⚙️ 系统设置</h2>', unsafe_allow_html=True)
    
    # 数据路径配置
    st.markdown("### 📁 数据路径配置")
    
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
