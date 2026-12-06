import torch
from transformers import DefaultDataCollator


class GenePerturbationCollator(DefaultDataCollator):
    """
    数据整理器
    """

    def __init__(self, num_genes, gene_mask_ids, return_loss):
        self.num_genes = num_genes
        self.gene_mask_ids = gene_mask_ids
        self.return_loss = return_loss

    def __call__(self, examples):
        batch_size = len(examples)
        gene_expression = torch.zeros((batch_size, self.num_genes), dtype=torch.float32)
        tgt_expression = torch.zeros((batch_size, self.num_genes), dtype=torch.float32)
        pert_id = torch.zeros((batch_size, self.num_genes), dtype=torch.long)
        pert_value = torch.zeros((batch_size, 2), dtype=torch.long)
        for i, example in enumerate(examples):
            gene_id = torch.tensor(example['src_gene_id'], dtype=torch.long)
            gene_expr = torch.tensor(example['src_gene_expr'], dtype=torch.float32)
            gene_expression[i, gene_id] = gene_expr

            tgt_id = torch.tensor(example['tgt_gene_id'], dtype=torch.long)
            tgt_expr = torch.tensor(example['tgt_gene_expr'], dtype=torch.float32)
            tgt_expression[i, tgt_id] = tgt_expr

            pert = torch.tensor(sorted(example['pert_gene_id']), dtype=torch.long)
            pert_id[i, pert] = 1
            pert = torch.cat([pert, torch.full((2 - len(pert),), -1, dtype=torch.long)])
            pert_value[i] = pert
        mask_ids = torch.tensor(self.gene_mask_ids, dtype=torch.long)
        tgt_expression = tgt_expression[:, mask_ids]

        batch_data = {
            'gene_expr': gene_expression,
            'pert_id': pert_id,
            'label': (tgt_expression, pert_value),
            'mask_id': mask_ids
        }
        if self.return_loss:
            batch_data['return_loss'] = True

        return batch_data
