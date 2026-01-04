import argparse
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
from src.fire_detection.utils.paths import load_synthetic_csv, save_json


def run_dnn(features, labels, groups, extra=None, name='DNN'):
    X_extra, y_extra = (extra or (None, None))
    tl, vl, tel, (X_test, y_test), _ = grouped_split_and_scale(features, labels, groups, extra_train_features=X_extra, extra_train_labels=y_extra)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FireDNNClassifier(input_dim=4, hidden_dims=[128, 64, 32], num_classes=len(np.unique(labels)))
    
    # 基于训练集标签计算类别权重，避免信息泄漏
    train_labels = []
    for batch in tl:
        train_labels.extend(batch[1].numpy())
    train_labels = np.array(train_labels)
    
    class_counts = np.bincount(train_labels)
    class_weights = (class_counts.sum() / (len(class_counts) * np.maximum(class_counts, 1))).astype(np.float32)
    
    trainer = SupervisedTrainer(model, device)
    trainer.train(tl, vl, TrainConfig(num_epochs=100, learning_rate=1e-3, class_weights=class_weights))

    with torch.no_grad():
        logits = model(torch.FloatTensor(X_test).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
    metrics = {
        'accuracy': float((preds == y_test).mean()),
    }
    return metrics


def run_transformer(features, labels, groups, extra=None, name='Transformer'):
    X_extra, y_extra = (extra or (None, None))
    
    seq_len = 10
    tl, vl, tel, (X_test, y_test), _ = grouped_sequence_split_and_scale(features, labels, groups, seq_length=seq_len, extra_train_features=X_extra, extra_train_labels=y_extra)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FireTransformerClassifier(input_dim=4, d_model=64, num_heads=8, num_layers=3, d_ff=128, num_classes=len(np.unique(labels)))
    
    # 基于训练集标签计算类别权重，避免信息泄漏
    train_labels = []
    for batch in tl:
        train_labels.extend(batch[1].numpy())
    train_labels = np.array(train_labels)
    
    class_counts = np.bincount(train_labels)
    class_weights = (class_counts.sum() / (len(class_counts) * np.maximum(class_counts, 1))).astype(np.float32)
    
    trainer = SupervisedTrainer(model, device)
    trainer.train(tl, vl, TrainConfig(num_epochs=100, learning_rate=1e-3, class_weights=class_weights))

    with torch.no_grad():
        logits = model(torch.FloatTensor(X_test).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
    metrics = {
        'accuracy': float((preds == y_test).mean()),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['dnn', 'transformer', 'both'], default='both')
    parser.add_argument('--extra', choices=['none', 'method1', 'method2', 'method3', 'method4'], default='none')
    args = parser.parse_args()

    data = FireDataProcessor().load_and_process_data()
    X, y, groups = data['features'], data['labels'], data['groups']

    extra = None
    if args.extra != 'none':
        Xs, ys = load_synthetic_csv(args.extra)
        if Xs is not None:
            extra = (Xs, ys)

    results = {}
    if args.model in ('dnn', 'both'):
        results['DNN'] = run_dnn(X, y, groups, extra=extra, name='DNN+' + args.extra)
    if args.model in ('transformer', 'both'):
        results['Transformer'] = run_transformer(X, y, groups, extra=extra, name='Transformer+' + args.extra)

    out = save_json('ablation_results.json', results)
    print('Ablation saved to:', out)


if __name__ == '__main__':
    main()


