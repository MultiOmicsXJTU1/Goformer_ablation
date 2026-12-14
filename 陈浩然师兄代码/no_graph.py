"""Backbone and pretraining model factory for structural GOFormer ablations."""
import copy
from functools import partial

import torch
from torch import nn

from model.model import ExpressionEmbedding, GeneIDEmbedding, GlobalPooling, GraphConv, init_weights


class Backbone(nn.Module):
    def __init__(self, num_genes, d_model, heads, gat_layers, transformer_layers,
                 dropout, init_range, graph, variant, task, max_genes):
        super().__init__(); self.graph = graph; self.variant = variant; self.task = task
        self.max_genes = max_genes; self.num_genes = num_genes
        if max_genes < 1: raise ValueError("NO_GRAPH_MAX_GENES 必须 >= 1")
        self.dropout = nn.Dropout(dropout)
        self.gene_embedding = GeneIDEmbedding(num_genes, d_model)
        self.expr_encoder = ExpressionEmbedding(d_model)
        if variant != "no_graph":
            self.go_embedding = GeneIDEmbedding(graph.go_num, d_model)
            self.graph_encoder = GraphConv(graph, d_model, heads, gat_layers)
        if variant != "no_transformer":
            enc = nn.TransformerEncoderLayer(d_model, heads, d_model * 4, dropout,
                activation="gelu", batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(enc, transformer_layers)
        if variant != "no_graph": self.graph_decoder = GraphConv(graph, d_model, heads, gat_layers, reverse=True)
        self.final_norm = nn.LayerNorm(d_model); self.pooling = GlobalPooling(d_model, dropout)
        if variant == "no_graph": del self.pooling.go_pool
        self.apply(partial(init_weights, init_range=init_range))

    def forward(self, values):
        ids = None
        if self.variant == "no_graph":
            n = values.shape[1]; k = min(self.max_genes, n)
            if self.task == "annotation":
                # token随每个样本选择，嵌入使用原始全局ID，不能当作0..2047重新编号。
                ids = torch.argsort(values, dim=1, descending=True, stable=True)[:, :k]
                v = values.gather(1, ids); gid = self.gene_embedding.emb(ids)
            elif self.training and k < n:
                ids = torch.randperm(n, device=values.device)[:k].sort().values
                v = values[:, ids]; gid = self.gene_embedding.emb(ids)
            else:
                v = values; gid = self.gene_embedding()[:n]
            x = self.expr_encoder(v); x = self.dropout(x + gid.to(x.dtype))
            x = self.final_norm(self.transformer(x))
            w = torch.softmax(self.pooling.gene_pool(x).squeeze(-1), dim=-1)
            cell = self.pooling.out((x * w.unsqueeze(-1)).sum(1))
            return x, cell, ids
        x = self.expr_encoder(values)
        x = self.dropout(x + self.gene_embedding()[:self.num_genes].to(x.dtype)); b, _, d = x.shape
        z = torch.zeros((b, self.graph.graph_size, d), device=values.device, dtype=x.dtype)
        z[:, self.graph.gene_indices] = x
        z[:, self.graph.go_indices] = self.go_embedding().to(x.dtype)
        z = self.graph_encoder(z)
        if self.variant != "no_transformer":
            z[:, self.graph.target_indices] = self.transformer(z[:, self.graph.target_indices])
        z = self.graph_decoder(z)
        # 与原模型一致：annotation 对Gene+GO池化；imputation 仅Gene池化。
        z = self.final_norm(z); x = z[:, self.graph.gene_indices]
        if self.task == "annotation": cell = self.pooling(x, z[:, self.graph.go_indices])
        else:
            w = torch.softmax(self.pooling.gene_pool(x).squeeze(-1), dim=-1)
            cell = self.pooling.out((x * w.unsqueeze(-1)).sum(1))
        return x, cell, ids


def build_model(baseline_class, options, *, variant, graph):
    class PretrainingBackbone(Backbone):
        def forward(self, values):
            genes, cell, _ = super().forward(values)
            return genes, cell

    class AblationPretraining(baseline_class):
        def __init__(self):
            nn.Module.__init__(self)
            d_model = options["d_model"]
            self.k = options.get("queue_size", 61440)
            self.m = options.get("momentum", 0.999)
            self.t = options.get("temperature", 0.2)
            self.go_former = PretrainingBackbone(
                num_genes=options["num_genes"],
                d_model=d_model,
                heads=options["heads"],
                gat_layers=options["gat_layers"],
                transformer_layers=options["transformer_layers"],
                dropout=options["dropout"],
                init_range=options["init_range"],
                graph=graph,
                variant=variant,
                # The original graph branch uses Gene + GO pooling for annotation.
                task="annotation" if variant == "no_transformer" else "pretrain",
                max_genes=options["num_genes"],
            )
            self.head = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1)
            )
            self.projector = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
            )
            self.go_former_k = copy.deepcopy(self.go_former).requires_grad_(False)
            self.projector_k = copy.deepcopy(self.projector).requires_grad_(False)
            queue = nn.functional.normalize(torch.randn(d_model, self.k), dim=0)
            self.register_buffer("queue", queue)
            self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    if variant == "no_graph" and hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    return AblationPretraining()
