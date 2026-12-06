import torch
from transformers import DefaultDataCollator


class GeneImputationCollator(DefaultDataCollator):
    """
    数据整理器
    """

    def __init__(self, num_genes, return_loss):
        self.num_genes = num_genes
        self.return_loss = return_loss

    def __call__(self, examples):
        batch_size = len(examples)
        gene_expression = torch.zeros((batch_size, self.num_genes), dtype=torch.float32)
        gt_expression = torch.zeros((batch_size, self.num_genes), dtype=torch.float32)
        mask = torch.zeros((batch_size, self.num_genes), dtype=torch.bool)
        for i, example in enumerate(examples):
            gene_id = torch.tensor(example['gene_id'], dtype=torch.long)
            gene_expr = torch.tensor(example['gene_expr'], dtype=torch.float32)
            gene_expression[i, gene_id] = gene_expr

            gt_id = torch.tensor(example['gt_id'], dtype=torch.long)
            gt_expr = torch.tensor(example['gt_expr'], dtype=torch.float32)
            gt_expression[i, gt_id] = gt_expr
            mask[i, gt_id] = True

        batch_data = {
            'gene_expr': gene_expression,
            'label': gt_expression,
            'mask': mask
        }
        if self.return_loss:
            batch_data['return_loss'] = True

        return batch_data
