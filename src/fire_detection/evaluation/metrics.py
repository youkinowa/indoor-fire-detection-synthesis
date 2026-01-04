import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    matthews_corrcoef
)


def compute_classification_metrics(y_true, y_pred, y_prob=None):
    """计算分类指标"""
    # 确保输入是numpy数组
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # 基本检查
    if len(y_true) == 0 or len(y_pred) == 0:
        return {
            'accuracy': 0.0,
            'precision_macro': 0.0,
            'precision_weighted': 0.0,
            'recall_macro': 0.0,
            'recall_weighted': 0.0,
            'f1_macro': 0.0,
            'f1_weighted': 0.0,
            'roc_auc_ovr': None,
            'mcc': None,
            'confusion_matrix': np.array([[0]]),
            'classification_report': "Empty predictions"
        }
    
    # 计算基本指标
    accuracy = accuracy_score(y_true, y_pred)
    
    # 计算macro和weighted平均的指标
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # ROC AUC（多分类）
    try:
        if y_prob is not None and y_prob.shape[1] > 2:
            roc_auc_ovr = roc_auc_score(y_true, y_prob, multi_class='ovr')
        elif y_prob is not None and y_prob.shape[1] == 2:
            roc_auc_ovr = roc_auc_score(y_true, y_prob[:, 1])
        else:
            roc_auc_ovr = None
    except Exception as e:
        print(f"ROC AUC计算失败: {e}")
        roc_auc_ovr = None
    
    # Matthews相关系数
    try:
        mcc = matthews_corrcoef(y_true, y_pred)
    except Exception as e:
        print(f"MCC计算失败: {e}")
        mcc = None
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    
    # 分类报告
    try:
        class_report = classification_report(y_true, y_pred)
    except Exception as e:
        class_report = f"分类报告生成失败: {e}"
    
    return {
        'accuracy': float(accuracy),
        'precision_macro': float(precision_macro),
        'precision_weighted': float(precision_weighted),
        'recall_macro': float(recall_macro), 
        'recall_weighted': float(recall_weighted),
        'f1_macro': float(f1_macro),
        'f1_weighted': float(f1_weighted),
        'roc_auc_ovr': float(roc_auc_ovr) if roc_auc_ovr is not None else None,
        'mcc': float(mcc) if mcc is not None else None,
        'confusion_matrix': cm.tolist(),  # 转换为list以便JSON序列化
        'classification_report': class_report
    }


