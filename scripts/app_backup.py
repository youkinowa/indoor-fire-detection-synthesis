import streamlit as st
import numpy as np
import torch
import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.fire_detection.data.processor import FireDataProcessor
from src.fire_detection.data.split import grouped_split_and_scale, grouped_sequence_split_and_scale
from src.fire_detection.models.dnn import FireDNNClassifier
from src.fire_detection.models.transformer import FireTransformerClassifier
from src.fire_detection.training.trainer import SupervisedTrainer, TrainConfig
from src.fire_detection.utils.paths import load_synthetic_csv, save_json, plot_confusion_matrix
from src.fire_detection.evaluation.metrics import compute_classification_metrics


st.set_page_config(page_title='Fire Detection Lab', layout='wide')
st.title('火灾检测实验室')

with st.sidebar:
    st.header('配置')
    model_choice = st.selectbox('模型', ['DNN', 'Transformer'])
    extra_choice = st.selectbox('合成数据扩增', ['none', 'method1', 'method2', 'method3', 'method4'])
    epochs = st.slider('训练轮次', 10, 200, 100, 10)
    lr = st.select_slider('学习率', options=[1e-2, 5e-3, 1e-3, 5e-4, 1e-4], value=1e-3)
    run_btn = st.button('开始训练与评估')
    st.divider()
    st.subheader('合成数据')
    synth_method = st.selectbox('生成方法', ['method1', 'method2', 'method3', 'method4'])
    gen_btn = st.button('生成并保存合成数据')

st.markdown('本界面用于快速运行实验、查看模型指标与混淆矩阵，并可选择不同的合成数据进行扩增。')

def run_experiment(model_type: str, extra: str, epochs: int, lr: float):
    data = FireDataProcessor().load_and_process_data()
    X, y, groups = data['features'], data['labels'], data['groups']
    extra_pair = (None, None)
    if extra != 'none':
        Xs, ys = load_synthetic_csv(extra)
        if Xs is not None:
            extra_pair = (Xs, ys)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if model_type == 'DNN':
        tl, vl, tel, (X_test, y_test), _ = grouped_split_and_scale(X, y, groups, extra_train_features=extra_pair[0], extra_train_labels=extra_pair[1])
        model = FireDNNClassifier(input_dim=4, hidden_dims=[128, 64, 32], num_classes=len(np.unique(y)))
    else:
        tl, vl, tel, (X_test, y_test), _ = grouped_sequence_split_and_scale(X, y, groups, seq_length=10, extra_train_features=extra_pair[0], extra_train_labels=extra_pair[1])
        model = FireTransformerClassifier(input_dim=4, d_model=64, num_heads=8, num_layers=3, d_ff=128, num_classes=len(np.unique(y)))

    # 基于训练集标签计算类别权重，避免信息泄漏
    train_labels = []
    for batch in tl:
        train_labels.extend(batch[1].numpy())
    train_labels = np.array(train_labels)
    
    class_counts = np.bincount(train_labels)
    class_weights = (class_counts.sum() / (len(class_counts) * np.maximum(class_counts, 1))).astype(np.float32)

    trainer = SupervisedTrainer(model, device)
    trainer.train(tl, vl, TrainConfig(num_epochs=epochs, learning_rate=lr, class_weights=class_weights))

    with torch.no_grad():
        logits = model(torch.FloatTensor(X_test).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

    metrics = compute_classification_metrics(y_test, preds, probs)
    return metrics


if run_btn:
    with st.spinner('运行中...'):
        res = run_experiment(model_choice, extra_choice, epochs, lr)
    st.success('完成！')
    st.subheader('评估指标')
    st.json({k: v for k, v in res.items() if k != 'confusion_matrix' and k != 'classification_report'})
    st.text(res.get('classification_report', ''))
    cm = res.get('confusion_matrix')
    if cm is not None:
        path = plot_confusion_matrix(cm, [str(i) for i in range(cm.shape[0])], 'ui_confusion_matrix.png')
        st.image(path)

if 'gen_btn' in locals() and gen_btn:
    from scripts.generate import main as gen_main
    with st.spinner('生成合成数据中...'):
        # 临时覆盖命令行参数
        import sys
        sys.argv = ['generate.py', '--methods', synth_method]
        gen_main()
    st.success(f'合成数据已生成: {synth_method}。可在扩增选项中选择该方法进行训练。')

st.caption('提示：如需保存某次实验结果，可在 outputs/ 中查看 UI 导出的混淆矩阵与脚本保存的 metrics JSON。')


