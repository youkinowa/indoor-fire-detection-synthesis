import os
import json
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = os.path.join(os.getcwd(), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_output_path(filename: str) -> str:
    return os.path.join(OUTPUT_DIR, filename)


def save_json(filename: str, data: dict):
    path = get_output_path(filename)
    serializable = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            serializable[k] = v.tolist()
        else:
            serializable[k] = v
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    return path


def load_synthetic_csv(method_name: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load synthetic CSV by method name. Search in CWD and outputs/.

    Returns (features, labels) or (None, None) if not found.
    """
    # Support both English and Chinese file names
    cn = f'合成火灾数据_{method_name}.csv'
    en = f'synthetic_fire_data_{method_name}.csv'
    candidates = [
        cn, en,
        get_output_path(cn), get_output_path(en),
    ]
    for p in candidates:
        if os.path.exists(p):
            df = pd.read_csv(p)
            features = df[['eCO2', 'TVOC', 'MQ139', 'Temperature']].values
            labels = df['Status'].values if 'Status' in df.columns else np.ones(len(features))
            return features, labels
    return None, None


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], filename: str) -> str:
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    out = get_output_path(filename)
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    return out


