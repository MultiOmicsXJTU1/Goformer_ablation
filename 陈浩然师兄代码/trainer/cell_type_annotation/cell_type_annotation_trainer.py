from typing import Union, Any, Optional, Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from transformers import Trainer


def compute_metrics(pred):
    """
    计算细胞类型注释指标
    """
    logits, labels = pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average='macro')
    weighted_f1 = f1_score(labels, predictions, average='weighted')
    macro_precision = precision_score(labels, predictions, average='macro')
    weighted_precision = precision_score(labels, predictions, average='weighted')
    macro_recall = recall_score(labels, predictions, average='macro')
    weighted_recall = recall_score(labels, predictions, average='weighted')

    return {
        'accuracy': acc,
        'f1_macro': macro_f1,
        'f1_weighted': weighted_f1,
        'precision_macro': macro_precision,
        'precision_weighted': weighted_precision,
        'recall_macro': macro_recall,
        'recall_weighted': weighted_recall
    }


class CellTypeAnnotationTrainer(Trainer):
    """
    训练器
    """

    def compute_loss(
            self,
            model: nn.Module,
            inputs: dict[str, Union[torch.Tensor, Any]],
            return_outputs: bool = False,
            num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        gene_expr = inputs['gene_expr']
        label = inputs['label']
        logits = model(gene_expr)
        loss_fn = nn.CrossEntropyLoss()

        loss = loss_fn(logits, label)

        return (loss, {'loss': loss, 'logits': logits}) if return_outputs else loss
