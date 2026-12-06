from functools import partial
import torch
from torch import nn
from torch_geometric import EdgeIndex
from .cugraph_conv import BipartiteCuGraphModule, BipartiteCugraphTransformerConv

def init_weights(m, init_range):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, init_range)
        if m.bias is not None: nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, 0, init_range)
    elif hasattr(m, "in_proj_weight"):
        nn.init.normal_(m.in_proj_weight, 0, init_range)
    elif hasattr(m, "reset_parameters"):
        for name, p in m.named_parameters(recurse=False):
            if p.requires_grad:
                nn.init.constant_(p, 0) if "bias" in name else nn.init.normal_(p, 0, init_range)

class GeneIDEmbedding(nn.Module):
    def __init__(self, num_genes, dim):
        super().__init__(); self.emb = nn.Embedding(num_genes, dim)
    def forward(self): return self.emb.weight

class ExpressionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1, self.linear2, self.activation = nn.Linear(1, dim), nn.Linear(dim, dim), nn.ReLU()
    def forward(self, x):
        return self.linear2(self.activation(self.linear1(x.unsqueeze(-1))))

class GlobalPooling(nn.Module):
    """旧版：Gene pooling + GO pooling。与旧model.safetensors中的go_pool参数一致。"""
    def __init__(self, d_model, dropout):
        super().__init__()
        self.gene_pool = nn.Linear(d_model, 1)
        self.go_pool = nn.Linear(d_model, 1)
        self.out = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
    def forward(self, gene_emb, go_emb):
        gw = torch.softmax(self.gene_pool(gene_emb).squeeze(-1), dim=-1)
        ow = torch.softmax(self.go_pool(go_emb).squeeze(-1), dim=-1)
        gp = torch.sum(gene_emb * gw.unsqueeze(-1), dim=1)
        op = torch.sum(go_emb * ow.unsqueeze(-1), dim=1)
        return self.out(gp + op)

class GraphConv(nn.Module):
    def __init__(self, graph, d_model, heads, num_layers, reverse=False):
        super().__init__()
        self.graph, self.reverse, self.num_layers, self.cache = graph, reverse, num_layers, {}
        self.conv = nn.ModuleList([
            BipartiteCugraphTransformerConv(d_model, d_model // heads, heads, root_weight=True)
            for _ in range(num_layers)
        ])
        self.norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

    def forward(self, x):
        b, _, d = x.shape
        for i in range(self.num_layers):
            x = self.norm[i](x)
            for l in range(1, self.graph.graph_layers):
                key = (b, l, x.device)
                if key not in self.cache: self.cache[key] = self.expand_edge_index(b, l, x.device)
                src_idx, dst_idx, cugraph = self.cache[key]
                src = x[:, src_idx, :].view(-1, d)
                dst = x[:, dst_idx, :].view(-1, d)
                x[:, dst_idx, :] += self.conv[i]((src, dst), cugraph).view(b, -1, d)
        return x

    def expand_edge_index(self, b, l, device):
        src_idx, dst_idx, edge_index = self.graph.get_layer_info(l, self.reverse)
        offset = torch.stack([
            torch.arange(b) * src_idx.shape[0],
            torch.arange(b) * dst_idx.shape[0]
        ]).view(-1, 1).repeat(1, edge_index.shape[1]).view(2, -1)
        edge_index = EdgeIndex(edge_index.repeat(1, b) + offset, is_undirected=False).to(device)
        return src_idx, dst_idx, BipartiteCuGraphModule().get_bipartite_cugraph(edge_index)

class GoFormer(nn.Module):
    def __init__(self, num_genes, d_model, heads, gat_layers, transformer_layers,
                 dropout, init_range, graph):
        super().__init__()
        self.graph = graph
        self.dropout = nn.Dropout(dropout)
        self.gene_embedding = GeneIDEmbedding(num_genes, d_model)
        self.expr_encoder = ExpressionEmbedding(d_model)
        self.go_embedding = GeneIDEmbedding(graph.go_num, d_model)
        self.graph_encoder = GraphConv(graph, d_model, heads, gat_layers)
        enc = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 4, dropout, activation="gelu",
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, transformer_layers)
        self.graph_decoder = GraphConv(graph, d_model, heads, gat_layers, reverse=True)
        self.final_norm = nn.LayerNorm(d_model)
        self.pooling = GlobalPooling(d_model, dropout)
        self.apply(partial(init_weights, init_range=init_range))

    def forward(self, values):
        expr = self.expr_encoder(values)
        expr = self.dropout(expr + self.gene_embedding().to(expr.dtype))
        b, _, d = expr.shape
        graph_emb = torch.zeros(
            (b, self.graph.graph_size, d), device=values.device, dtype=expr.dtype
        )
        graph_emb[:, self.graph.gene_indices, :] = expr
        graph_emb[:, self.graph.go_indices, :] = self.go_embedding().to(expr.dtype)
        graph_emb = self.graph_encoder(graph_emb)

        go = graph_emb[:, self.graph.target_indices, :]
        graph_emb[:, self.graph.target_indices, :] = self.transformer(go)
        graph_emb = self.graph_decoder(graph_emb)

        # 旧版关键：final_norm作用于整个graph，随后Gene和GO同时参与pooling
        graph_emb = self.final_norm(graph_emb)
        gene_emb = graph_emb[:, self.graph.gene_indices, :]
        go_emb = graph_emb[:, self.graph.go_indices, :]
        cell_emb = self.pooling(gene_emb, go_emb)
        return gene_emb, cell_emb

class GoFormerForCellTypeAnnotation(nn.Module):
    def __init__(self, num_classes, num_genes=21936, d_model=512, heads=8,
                 gat_layers=2, transformer_layers=12, dropout=0.02,
                 init_range=0.02, graph=None):
        super().__init__()
        assert graph is not None, "Graph must be provided."
        self.go_former = GoFormer(
            num_genes, d_model, heads, gat_layers, transformer_layers,
            dropout, init_range, graph
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, num_classes)
        )

    def encode(self, gene_expr):
        return self.go_former(gene_expr)

    def forward(self, gene_expr, **kwargs):
        _, cell_emb = self.go_former(gene_expr)
        return self.head(cell_emb)
