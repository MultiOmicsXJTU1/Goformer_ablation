from functools import partial
import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric import EdgeIndex

from .cugraph_conv import BipartiteCuGraphModule, BipartiteCugraphTransformerConv


def init_weights(m, init_range):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, init_range)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, 0, init_range)
    elif hasattr(m, 'in_proj_weight'):
        nn.init.normal_(m.in_proj_weight, 0, init_range)
    elif hasattr(m, 'reset_parameters'):
        for name, param in m.named_parameters(recurse=False):
            if param.requires_grad:
                if 'bias' in name:
                    nn.init.constant_(param, 0)
                else:
                    nn.init.normal_(param, 0, init_range)


class GeneIDEmbedding(nn.Module):
    """
    基因ID embedding
    """

    def __init__(self, num_genes, dim):
        super().__init__()
        self.emb = nn.Embedding(num_genes, dim)

    def forward(self):
        gene_id = self.emb.weight  # (N, D)
        return gene_id


class ExpressionEmbedding(nn.Module):
    """
    基因表达值 embedding
    """

    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(1, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = x.unsqueeze(-1)  # (B, N, 1)
        x = self.activation(self.linear1(x))  # (B, N, D)
        x = self.linear2(x)  # (B, N, D)
        return x


class GlobalPooling(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.gene_pool = nn.Linear(d_model, 1)
        self.go_pool = nn.Linear(d_model, 1)
        self.out = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, gene_emb, go_emb):
        gene_weights = torch.softmax(self.gene_pool(gene_emb).squeeze(-1), dim=-1)  # (B, N)
        go_weights = torch.softmax(self.go_pool(go_emb).squeeze(-1), dim=-1)  # (B, G)
        gene_pool = torch.sum(gene_emb * gene_weights.unsqueeze(-1), dim=1)  # (B, D)
        go_pool = torch.sum(go_emb * go_weights.unsqueeze(-1), dim=1)  # (B, D)
        cell_emb = self.out(gene_pool + go_pool)  # (B, D)

        return cell_emb


class GraphConv(nn.Module):
    def __init__(self, graph, d_model, heads, num_layers, reverse=False):
        super().__init__()
        self.graph = graph
        self.reverse = reverse
        self.num_layers = num_layers
        self.cache = {}

        self.conv = nn.ModuleList([
            BipartiteCugraphTransformerConv(d_model, d_model // heads, heads, root_weight=True)
            for _ in range(num_layers)
        ])
        self.norm = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers)
        ])

    def forward(self, x):
        b, _, d = x.shape
        for i in range(self.num_layers):
            x = self.norm[i](x)
            for l in range(1, self.graph.graph_layers):
                if self.cache.get((b, l, x.device)) is not None:
                    src_idx, dst_idx, cugraph = self.cache[(b, l, x.device)]
                else:
                    src_idx, dst_idx, cugraph = self.expand_edge_index(b, l, x.device)
                    self.cache[(b, l, x.device)] = (src_idx, dst_idx, cugraph)
                src_emb = x[:, src_idx, :].view(-1, d)  # (B * V_ls, D)
                dst_emb = x[:, dst_idx, :].view(-1, d)  # (B * V_ld, D)
                update = self.conv[i]((src_emb, dst_emb), cugraph).view(b, -1, d)  # (B, V_ld, D)
                x[:, dst_idx, :] += update

        return x

    def expand_edge_index(self, b, l, device):
        src_idx, dst_idx, edge_index = self.graph.get_layer_info(l, self.reverse)
        offset = torch.stack([
            torch.arange(b) * src_idx.shape[0],
            torch.arange(b) * dst_idx.shape[0]
        ], dim=0)
        offset = offset.view(-1, 1).repeat(1, edge_index.shape[1]).view(2, -1)
        edge_index = edge_index.repeat(1, b)
        edge_index = edge_index + offset
        edge_index = EdgeIndex(edge_index, is_undirected=False)
        edge_index = edge_index.to(device)
        cugraph = BipartiteCuGraphModule().get_bipartite_cugraph(edge_index)

        return src_idx, dst_idx, cugraph


class GoFormer(nn.Module):
    """
    模型
    """

    def __init__(
            self,
            num_genes,
            d_model,
            heads,
            gat_layers,
            transformer_layers,
            dropout,
            init_range,
            graph
    ):
        super().__init__()
        self.graph = graph

        self.dropout = nn.Dropout(dropout)
        self.gene_embedding = GeneIDEmbedding(num_genes, d_model)
        self.expr_encoder = ExpressionEmbedding(d_model)
        self.go_embedding = GeneIDEmbedding(graph.go_num, d_model)

        self.graph_encoder = GraphConv(graph, d_model, heads, gat_layers)

        transformer_enc = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 4, dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(transformer_enc, transformer_layers)

        self.graph_decoder = GraphConv(graph, d_model, heads, gat_layers, reverse=True)

        self.final_norm = nn.LayerNorm(d_model)
        self.pooling = GlobalPooling(d_model, dropout)

        self.apply(partial(init_weights, init_range=init_range))

    def forward(self, values):
        expr_emb = self.expr_encoder(values)  # (B, N, D)
        gene_emb = self.gene_embedding().to(expr_emb.dtype)  # (N, D)
        expr_emb += gene_emb  # (B, N, D)
        expr_emb = self.dropout(expr_emb)
        b, _, d = expr_emb.shape

        g_emb = self.go_embedding().to(expr_emb.dtype)  # (G, D)

        graph_emb = torch.zeros((b, self.graph.graph_size, d), device=values.device, dtype=expr_emb.dtype)
        graph_emb[:, self.graph.gene_indices, :] = expr_emb
        graph_emb[:, self.graph.go_indices, :] = g_emb
        graph_emb = self.graph_encoder(graph_emb)  # (B, V, D)

        go_emb = graph_emb[:, self.graph.target_indices, :]  # (B, T, D)
        go_emb = self.transformer(go_emb)  # (B, T, D)

        graph_emb[:, self.graph.target_indices, :] = go_emb
        graph_emb = self.graph_decoder(graph_emb)  # (B, V, D)

        graph_emb = self.final_norm(graph_emb)  # (B, V, D)
        expr_emb = graph_emb[:, self.graph.gene_indices, :]  # (B, N, D)
        go_emb = graph_emb[:, self.graph.go_indices, :]  # (B, G, D)
        cell_emb = self.pooling(expr_emb, go_emb)

        return graph_emb[:, self.graph.gene_indices, :], cell_emb


class GoFormerForPreTraining(nn.Module):
    """
    预训练模型
    """

    def __init__(
            self,
            num_genes=21936,
            d_model=256,
            heads=8,
            gat_layers=2,
            transformer_layers=6,
            dropout=0.02,
            init_range=0.02,
            graph=None,
            queue_size=61440,
            momentum=0.999,
            temperature=0.2
    ):
        super().__init__()
        assert graph is not None, "Graph must be provided."
        self.m = momentum
        self.k = queue_size
        self.t = temperature

        self.go_former = GoFormer(
            num_genes, d_model, heads, gat_layers, transformer_layers, dropout, init_range, graph
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )
        self.projector = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

        self.go_former_k = copy.deepcopy(self.go_former)
        self.projector_k = copy.deepcopy(self.projector)

        for param_q, param_k in zip(self.go_former.parameters(), self.go_former_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        for param_q, param_k in zip(self.projector.parameters(), self.projector_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        self.register_buffer('queue', torch.randn(d_model, self.k))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        for param_q, param_k in zip(self.go_former.parameters(), self.go_former_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        for param_q, param_k in zip(self.projector.parameters(), self.projector_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        global_keys = self._concat_all_gather(keys)
        b = global_keys.shape[0]
        ptr = int(self.queue_ptr)
        self.queue[:, ptr:ptr + b] = global_keys.T
        ptr = (ptr + b) % self.k
        self.queue_ptr[0] = ptr

    @torch.no_grad()
    def _concat_all_gather(self, tensor):
        world_size = torch.distributed.get_world_size()
        tensors_gather = [torch.ones_like(tensor) for _ in range(world_size)]
        torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

        output = torch.cat(tensors_gather, dim=0)
        return output

    def encode(self, gene_expr):
        expr_emb, cell_emb = self.go_former(gene_expr)  # (B, N, D)
        return expr_emb, cell_emb

    def forward(self, mask_expr, mask_expr_k, **kwargs):
        expr_emb, cell_emb = self.go_former(mask_expr)  # (B, N, D)
        expr_pred = self.head(expr_emb).squeeze(-1)  # (B, N)

        q = F.normalize(self.projector(cell_emb), dim=-1)  # (B, D)
        with torch.no_grad():
            self._momentum_update()
            _, cell_emb_k = self.go_former_k(mask_expr_k)
            k = F.normalize(self.projector_k(cell_emb_k), dim=-1)  # (B, D)

        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        logits = torch.cat([l_pos, l_neg], dim=1) / self.t

        self._dequeue_and_enqueue(k)

        return expr_pred, logits
