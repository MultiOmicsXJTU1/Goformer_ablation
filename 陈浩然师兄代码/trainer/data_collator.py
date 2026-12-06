import torch
from transformers import DefaultDataCollator


class GoDataCollator(DefaultDataCollator):
    """
    数据整理器
    """

    def __init__(self, mlm, mlm_prob, mask_value, num_genes, return_loss):
        self.mlm = mlm
        self.mlm_prob = mlm_prob
        self.mask_value = mask_value
        self.num_genes = num_genes
        self.return_loss = return_loss

    def __call__(self, examples):
        batch_size = len(examples)
        gene_expression = torch.zeros((batch_size, self.num_genes), dtype=torch.float32)
        for i, example in enumerate(examples):
            gene_id = torch.tensor(example['gene_id'], dtype=torch.long)
            gene_expr = torch.tensor(example['gene_expr'], dtype=torch.float32)
            gene_expression[i, gene_id] = gene_expr
        if self.mlm:
            mask, mask_expression = self._mask(gene_expression)
            mask_k, mask_expression_k = self._mask(gene_expression)
        else:
            mask, mask_expression = None, None
        batch_data = {
            'gene_expr': gene_expression,
            'mask_expr': mask_expression,
            'mask_expr_k': mask_expression_k,
            'mask': mask
        }
        if self.return_loss:
            batch_data['return_loss'] = True

        return batch_data

    def _mask(self, gene_expression):
        """
        掩码基因表达数据
        """
        nonzero_expr = (gene_expression > 0.0)  # 表达值为0不进行掩码
        prob_matrix = torch.zeros(gene_expression.shape)
        prob_matrix[nonzero_expr] = self.mlm_prob
        mask = torch.bernoulli(prob_matrix).bool()
        masked_expression = gene_expression.masked_fill(mask, self.mask_value)

        return mask, masked_expression
