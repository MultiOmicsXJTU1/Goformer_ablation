from typing import Union, Any, Optional

import torch
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from torch import nn
from transformers import Trainer


def compute_metrics(pred):
    """
    计算基因插补指标
    """
    logits, labels = pred
    mask = labels > 0
    predictions = logits[mask]
    labels = labels[mask]

    mae = mean_absolute_error(labels, predictions)
    rmse = root_mean_squared_error(labels, predictions)
    pearson = pearsonr(labels, predictions)[0]

    return {
        'mae': mae,
        'rmse': rmse,
        'pearson': pearson
    }


class GeneImputationTrainer(Trainer):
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
        mask = inputs['mask']
        logits = model(gene_expr)
        loss_fn = nn.MSELoss()

        loss = loss_fn(logits[mask], label[mask])

        return (loss, {'loss': loss, 'logits': logits}) if return_outputs else loss
