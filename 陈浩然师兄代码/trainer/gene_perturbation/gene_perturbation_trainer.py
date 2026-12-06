from typing import Union, Any, Optional

import numpy as np
import torch
from scipy.stats import pearsonr
from torch import nn
from transformers import Trainer


def compute_metrics(ctrl_mean, pred):
    """
    计算基因扰动指标
    """
    logits, (labels, pert_id) = pred
    predictions = logits

    unique_pert_id, group_pert_indices = np.unique(pert_id, axis=0, return_inverse=True)
    group_pearson = []
    group_pearson_delta = [] if ctrl_mean is not None else None
    for i in range(len(unique_pert_id)):
        group_indices = np.where(group_pert_indices == i)[0]
        group_labels = labels[group_indices]
        group_predictions = predictions[group_indices]
        group_pearson.append(pearsonr(group_labels.mean(axis=0), group_predictions.mean(axis=0))[0])
        if ctrl_mean is not None:
            group_labels -= ctrl_mean
            group_predictions -= ctrl_mean
            group_pearson_delta.append(pearsonr(group_labels.mean(axis=0), group_predictions.mean(axis=0))[0])
    pearson = np.mean(np.array(group_pearson))
    pearson_delta = np.mean(np.array(group_pearson_delta)) if group_pearson_delta else None

    return {
        'pearson': pearson
    } if pearson_delta is None else {
        'pearson': pearson,
        'pearson_delta': pearson_delta
    }


class GenePerturbationTrainer(Trainer):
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
        pert_id = inputs['pert_id']
        label = inputs['label'][0]
        mask_id = inputs['mask_id']
        logits = model(gene_expr, pert_id)[:, mask_id]
        loss_fn = nn.MSELoss()

        loss = loss_fn(logits, label)

        return (loss, {'loss': loss, 'logits': logits}) if return_outputs else loss
