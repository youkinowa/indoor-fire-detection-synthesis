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
from src.fire_detection.data.split import (
    grouped_split_and_scale,
    grouped_sequence_split_and_scale,
)
from src.fire_detection.models.dnn import FireDNNClassifier
from src.fire_detection.models.transformer import FireTransformerClassifier
from src.fire_detection.training.trainer import SupervisedTrainer, TrainConfig
from src.fire_detection.utils.paths import load_synthetic_csv


def main():
    parser = argparse.ArgumentParser(description='Train fire detection models with optional synthetic augmentation.')
    parser.add_argument('--model', choices=['dnn', 'transformer'], default='dnn')
    parser.add_argument('--extra', choices=['none', 'method1', 'method2', 'method3', 'method4'], default='none')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seq-length', type=int, default=10)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = FireDataProcessor().load_and_process_data()
    X, y, groups = data['features'], data['labels'], data['groups']

    X_extra, y_extra = (None, None)
    if args.extra != 'none':
        tmp = load_synthetic_csv(args.extra)
        if tmp[0] is not None:
            X_extra, y_extra = tmp

    if args.model == 'dnn':
        tl, vl, tel, (X_test, y_test), _ = grouped_split_and_scale(
            X, y, groups, batch_size=args.batch_size,
            extra_train_features=X_extra, extra_train_labels=y_extra
        )
        model = FireDNNClassifier(input_dim=4, hidden_dims=[128, 64, 32], num_classes=len(np.unique(y)))
    else:
        tl, vl, tel, (X_test, y_test), _ = grouped_sequence_split_and_scale(
            X, y, groups, seq_length=args.seq_length, batch_size=args.batch_size,
            extra_train_features=X_extra, extra_train_labels=y_extra
        )
        model = FireTransformerClassifier(input_dim=4, d_model=64, num_heads=8, num_layers=3, d_ff=128, num_classes=len(np.unique(y)))

    # 基于训练集标签计算类别权重，避免信息泄漏
    train_labels = []
    for batch in tl:
        train_labels.extend(batch[1].numpy())
    train_labels = np.array(train_labels)
    
    class_counts = np.bincount(train_labels)
    class_weights = (class_counts.sum() / (len(class_counts) * np.maximum(class_counts, 1))).astype(np.float32)
    cfg = TrainConfig(num_epochs=args.epochs, learning_rate=args.lr, class_weights=class_weights)

    trainer = SupervisedTrainer(model, device)
    trainer.train(tl, vl, cfg)

    # quick evaluation
    with torch.no_grad():
        logits = model(torch.FloatTensor(X_test).to(device))
        preds = torch.softmax(logits, dim=1).argmax(dim=1).cpu().numpy()
    acc = float((preds == y_test).mean())
    print(f'Finished. Test accuracy = {acc:.4f}')


if __name__ == '__main__':
    main()


