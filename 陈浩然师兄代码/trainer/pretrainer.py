from typing import Union, Any, Optional, Dict

import torch
import torch.distributed as dist
from torch import nn
from transformers import Trainer


class GoPreTrainer(Trainer):
    """
    预训练器
    """

    def __init__(self, *args, type="all", **kwargs):
        if type not in ("all", "mse", "cl"):
            raise ValueError(f"Unknown loss type: {type}")
        super().__init__(*args, **kwargs)
        self.loss_type = type

    def compute_loss(
            self,
            model: nn.Module,
            inputs: dict[str, Union[torch.Tensor, Any]],
            return_outputs: bool = False,
            num_items_in_batch: Optional[torch.Tensor] = None,
            type: Optional[str] = None,
    ):
        type = self.loss_type if type is None else type
        if type not in ("all", "mse", "cl"):
            raise ValueError(f"Unknown loss type: {type}")
        gene_expr = inputs['gene_expr']
        mask_expr = inputs['mask_expr']
        mask_expr_k = inputs['mask_expr_k']
        mask = inputs['mask']
        gene_pred, cl_logits = model(mask_expr, mask_expr_k)
        cl_labels = torch.zeros(cl_logits.shape[0], dtype=torch.long, device=cl_logits.device)
        loss_mse = nn.MSELoss()
        loss_ce = nn.CrossEntropyLoss()

        mse_loss = loss_mse(gene_pred[mask], gene_expr[mask])

        cl_loss = loss_ce(cl_logits, cl_labels)
        if type == "mse":
            loss = mse_loss
        elif type == "cl":
            loss = cl_loss
        else:
            loss = mse_loss + 0.01 * cl_loss
        if not hasattr(self, 'loss_buffer'):
            self.loss_buffer = []

        self.loss_buffer.append({
            'mse_loss': mse_loss.detach().item(),
            'cl_loss': cl_loss.detach().item(),
        })

        return (loss, gene_pred) if return_outputs else loss

    def log(self, logs: Dict[str, float], *args, **kwargs) -> None:
        if hasattr(self, 'loss_buffer') and len(self.loss_buffer) > 0:
            avg_mse = sum(d["mse_loss"] for d in self.loss_buffer) / len(self.loss_buffer)
            avg_cl = sum(d["cl_loss"] for d in self.loss_buffer) / len(self.loss_buffer)

            if dist.is_initialized():
                metrics = torch.tensor([avg_mse, avg_cl], device=self.args.device)
                dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
                metrics /= dist.get_world_size()

                avg_mse = metrics[0].item()
                avg_cl = metrics[1].item()

            logs["mse_loss"] = avg_mse
            logs["cl_loss"] = avg_cl

            self.loss_buffer = []

        super().log(logs, *args, **kwargs)
