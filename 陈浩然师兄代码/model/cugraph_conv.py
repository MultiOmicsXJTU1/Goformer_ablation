import torch
import pylibcugraphops.operators as ops
from pylibcugraphops import mha_params, ActivationOp
from pylibcugraphops.binding.pylibcugraphops_ext.operators import mha_simple_n2n_bwd, mha_simple_n2n_efeat_fwd, \
    mha_simple_n2n_fwd, mha_simple_n2n_efeat_bwd, activation_params, mha_gat_v2_n2n_bwd, mha_gat_v2_n2n_efeat_bwd, \
    mha_gat_v2_n2n_efeat_fwd, mha_gat_v2_n2n_fwd
from pylibcugraphops.pytorch import BipartiteCSC
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn
import torch_geometric.nn.inits as init
from pylibcugraphops.pytorch.utils import maybe_zeros_like, maybe_zeros, maybe_empty_like, maybe_empty, \
    get_tensor_meta_data, maybe_detach
from torch.autograd.function import once_differentiable
from torch.amp import custom_fwd
from torch_geometric import EdgeIndex
from torch_geometric.nn.conv.cugraph import CuGraphModule
from pylibcugraphops.pytorch.operators import agg_concat_n2n


class BipartiteCuGraphModule(CuGraphModule):
    """
    二分图CuGraph模块
    """

    def __init__(self):
        super().__init__()

    def get_bipartite_cugraph(self, edge_index: EdgeIndex):
        if not isinstance(edge_index, EdgeIndex):
            raise ValueError(f"'edge_index' needs to be of type 'EdgeIndex' "
                             f"(got {type(edge_index)})")

        edge_index, perm = edge_index.sort_by('col')
        num_src_nodes = edge_index.get_sparse_size(0)
        (colptr, row), _ = edge_index.get_csc()

        if not row.is_cuda:
            raise RuntimeError(f"'{self.__class__.__name__}' requires GPU-"
                               f"based processing (got CPU tensor)")

        return BipartiteCSC(colptr, row, num_src_nodes)


class BipartiteCuGraphSAGEConv(BipartiteCuGraphModule):
    """
    cugraph实现的二分图SAGEConv
    """

    def __init__(self, in_channels, out_channels, aggr='mean', normalize=False, root_weight=True, project=False,
                 bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.aggr = aggr
        self.normalize = normalize
        self.root_weight = root_weight
        self.project = project
        self.bias = bias

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        if self.project:
            self.pre_lin = nn.Linear(in_channels[0], in_channels[0], bias=True)

        if self.root_weight:
            self.lin = nn.Linear(in_channels[0] + in_channels[1], out_channels, bias=bias)
        else:
            self.lin = nn.Linear(in_channels[0], out_channels, bias=bias)

        self.reset_parameters()

    def reset_parameters(self):
        if self.project:
            self.pre_lin.reset_parameters()
        self.lin.reset_parameters()

    @custom_fwd(cast_inputs=torch.float32, device_type='cuda')
    def forward(self, x, graph, aggr='mean'):
        if self.project:
            out = agg_concat_n2n(
                (self.pre_lin(x[0]).relu(), x[1]),
                graph,
                aggr,
            )
        else:
            out = agg_concat_n2n(
                (x[0].relu(), x[1]),
                graph,
                aggr,
            )

        if self.root_weight:
            out = self.lin(out)
        else:
            out = self.lin(out[:, :self.in_channels[0]])

        if self.normalize:
            out = F.normalize(out, p=2., dim=-1)

        return out


class BipartiteCuGraphGATConv(BipartiteCuGraphModule):
    """
    cugraph实现的二分图GATConv
    """

    def __init__(self, in_channels, out_channels, heads=1, concat=True, negative_slope=0.2, edge_dim=None, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.edge_dim = edge_dim
        self.bias = bias

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.lin_l = gnn.Linear(in_channels[0], heads * out_channels, bias=bias, weight_initializer='glorot')
        self.lin_r = gnn.Linear(in_channels[1], heads * out_channels, bias=bias, weight_initializer='glorot')

        if edge_dim is not None:
            self.lin_edge = gnn.Linear(edge_dim, heads * out_channels, bias=False, weight_initializer='glorot')
            self.att = nn.Parameter(torch.empty(3 * heads * out_channels))
        else:
            self.register_parameter('lin_edge', None)
            self.att = nn.Parameter(torch.empty(2 * heads * out_channels))

        if bias and concat:
            self.bias = nn.Parameter(torch.empty(heads * out_channels))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_l.reset_parameters()
        self.lin_r.reset_parameters()
        if self.lin_edge is not None:
            self.lin_edge.reset_parameters()
        init.glorot(self.att.view(-1, self.heads, self.out_channels))
        init.zeros(self.bias)

    def forward(self, x, graph, edge_attr=None, return_attention_weights=None):
        if self.lin_edge is not None:
            assert edge_attr is not None
            edge_attr = self.lin_edge(edge_attr)

        x_l = self.lin_l(x[0])
        x_r = self.lin_r(x[1])

        act_params = activation_params(self.negative_slope, getattr(ActivationOp, 'LeakyReLU'))
        params = mha_params(act_params, self.heads, self.concat)
        attn_dict = {'weight': None}
        out = _mha_gat_n2n_bipartite_autograd_with_attention_weights.apply(
            x_l,
            x_r,
            edge_attr,
            self.att,
            graph,
            params,
            None,
            None,
            None,
            None,
            attn_dict,
        )

        if self.bias is not None:
            out = out + self.bias

        if isinstance(return_attention_weights, bool):
            assert attn_dict['weight'] is not None
            return out, (self.csc_to_edge_index(graph), attn_dict['weight'])
        else:
            return out

    def csc_to_edge_index(self, graph):
        """
        将CSC格式转换为边索引
        """
        colptr, rowind = graph.offsets, graph.indices
        degrees = colptr[1:] - colptr[:-1]

        num_nodes = colptr.size(0) - 1
        node_ids = torch.arange(num_nodes, device=colptr.device, dtype=colptr.dtype)

        dst = torch.repeat_interleave(node_ids, degrees)
        src = rowind
        edge_index = torch.stack([src, dst], dim=0)

        return edge_index


class BipartiteCuGraphGATv2Conv(BipartiteCuGraphModule):
    """
    cugraph实现的二分图GATv2Conv
    """

    def __init__(self, in_channels, out_channels, heads=1, concat=True, negative_slope=0.2, edge_dim=None, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.edge_dim = edge_dim
        self.bias = bias

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.lin_l = gnn.Linear(in_channels[0], heads * out_channels, bias=bias, weight_initializer='glorot')
        self.lin_r = gnn.Linear(in_channels[1], heads * out_channels, bias=bias, weight_initializer='glorot')
        self.att = nn.Parameter(torch.empty(heads * out_channels))

        if edge_dim is not None:
            self.lin_edge = gnn.Linear(edge_dim, heads * out_channels, bias=False, weight_initializer='glorot')
        else:
            self.register_parameter('lin_edge', None)

        if bias and concat:
            self.bias = nn.Parameter(torch.empty(heads * out_channels))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_l.reset_parameters()
        self.lin_r.reset_parameters()
        if self.lin_edge is not None:
            self.lin_edge.reset_parameters()
        init.glorot(self.att.view(-1, self.heads, self.out_channels))
        init.zeros(self.bias)

    def forward(self, x, graph, edge_attr=None, return_attention_weights=None):
        if self.lin_edge is not None:
            assert edge_attr is not None
            edge_attr = self.lin_edge(edge_attr)

        x_l = self.lin_l(x[0])
        x_r = self.lin_r(x[1])

        act_params = activation_params(self.negative_slope, getattr(ActivationOp, 'LeakyReLU'))
        attn_dict = {'weight': None}
        params = mha_params(act_params, self.heads, self.concat)
        out = _mha_gat_v2_n2n_bipartite_autograd_with_attention_weights.apply(
            x_l,
            x_r,
            edge_attr,
            self.att,
            graph,
            params,
            None,
            None,
        )

        if self.bias is not None:
            out = out + self.bias

        if isinstance(return_attention_weights, bool):
            assert attn_dict['weight'] is not None
            return out, (self.csc_to_edge_index(graph), attn_dict['weight'])
        else:
            return out

    def csc_to_edge_index(self, graph):
        """
        将CSC格式转换为边索引
        """
        colptr, rowind = graph.offsets, graph.indices
        degrees = colptr[1:] - colptr[:-1]

        num_nodes = colptr.size(0) - 1
        node_ids = torch.arange(num_nodes, device=colptr.device, dtype=colptr.dtype)

        dst = torch.repeat_interleave(node_ids, degrees)
        src = rowind
        edge_index = torch.stack([src, dst], dim=0)

        return edge_index


class BipartiteCugraphTransformerConv(BipartiteCuGraphModule):
    """
    cugraph实现的二分图TransformerConv
    """

    def __init__(self, in_channels, out_channels, heads=1, concat=True, beta=False, bias=True, edge_type=None,
                 edge_dim=None, root_weight=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.beta = beta
        self.edge_type = edge_type
        self.edge_dim = edge_dim
        self.bias = bias
        self.root_weight = root_weight

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.lin_key = nn.Linear(in_channels[0], heads * out_channels, bias=bias)
        self.lin_query = nn.Linear(in_channels[1], heads * out_channels, bias=bias)
        self.lin_value = nn.Linear(in_channels[0], heads * out_channels, bias=bias)
        if edge_dim is not None and edge_type is not None:
            self.edge_embedding = nn.Embedding(edge_type, edge_dim)
        else:
            self.edge_embedding = self.register_parameter('edge_embedding', None)

        if self.root_weight:
            if concat:
                self.lin_skip = nn.Linear(in_channels[1], heads * out_channels, bias=bias)
                if self.beta:
                    self.lin_beta = nn.Linear(3 * heads * out_channels, 1, bias=False)
                else:
                    self.lin_beta = self.register_parameter('lin_beta', None)
            else:
                self.lin_skip = nn.Linear(in_channels[1], out_channels, bias=bias)
                if self.beta:
                    self.lin_beta = nn.Linear(3 * out_channels, 1, bias=False)
                else:
                    self.lin_beta = self.register_parameter('lin_beta', None)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_key.reset_parameters()
        self.lin_query.reset_parameters()
        self.lin_value.reset_parameters()
        if self.edge_dim:
            self.edge_embedding.reset_parameters()
        if self.root_weight:
            self.lin_skip.reset_parameters()
        if self.beta:
            self.lin_beta.reset_parameters()

    def forward(self, x, graph, edge_attr=None, return_attention_weights=None):
        query = self.lin_query(x[1])
        key = self.lin_key(x[0])
        value = self.lin_value(x[0])

        if self.edge_embedding is not None:
            assert edge_attr is not None
            edge_attr = self.edge_embedding(edge_attr)

        params = mha_params(activation_params(), self.heads, self.concat)
        attn_dict = {'weight': None}
        if not graph.is_bipartite:
            raise ValueError(
                "Expected bipartite with key_emb, query_emb,"
                " and value_emb being distinct buffers."
            )
        out = _mha_simple_n2n_autograd_with_attention_weights.apply(
            key,
            query,
            value,
            edge_attr,
            None,
            None,
            (graph, params, True, attn_dict),
        )

        if self.root_weight:
            x_r = self.lin_skip(x[1])
            if self.lin_beta is not None:
                beta = self.lin_beta(torch.cat([out, x_r, out - x_r], dim=-1))
                beta = beta.sigmoid()
                out = beta * x_r + (1 - beta) * out
            else:
                out = out + x_r

        if isinstance(return_attention_weights, bool):
            assert attn_dict['weight'] is not None
            return out, (self.csc_to_edge_index(graph), attn_dict['weight'])
        else:
            return out

    def csc_to_edge_index(self, graph):
        """
        将CSC格式转换为边索引
        """
        colptr, rowind = graph.offsets, graph.indices
        degrees = colptr[1:] - colptr[:-1]

        num_nodes = colptr.size(0) - 1
        node_ids = torch.arange(num_nodes, device=colptr.device, dtype=colptr.dtype)

        dst = torch.repeat_interleave(node_ids, degrees)
        src = rowind
        edge_index = torch.stack([src, dst], dim=0)

        return edge_index


class _mha_simple_n2n_autograd_with_attention_weights(torch.autograd.Function):
    """
    带注意力权重的mha_simple_n2n
    """

    @staticmethod
    def forward(
            ctx, key_emb, query_emb, value_emb, edge_emb, score_bias, score_weight, params
    ):
        graph, params, norm_by_dim, attn_dict = params

        original_dtype = value_emb.dtype
        key_emb = key_emb.detach().to(torch.float32).contiguous()
        query_emb = query_emb.detach().to(torch.float32).contiguous()
        value_emb = value_emb.detach().to(torch.float32).contiguous()
        edge_emb = maybe_detach(edge_emb)
        score_weight = maybe_detach(score_weight)
        score_bias = maybe_detach(score_bias)

        dim = value_emb.size(-1)
        dim_out = dim if params.concat_heads else (dim // params.num_heads)
        output = torch.empty(
            graph.num_dst_nodes, dim_out, dtype=value_emb.dtype, device=value_emb.device
        )
        sm_scores = torch.empty(
            2 if score_weight is None else 3,
            params.num_heads,
            graph.num_indices,
            dtype=value_emb.dtype,
            device=value_emb.device,
        )

        stream = torch.cuda.current_stream().cuda_stream

        if graph.num_dst_nodes > 0:
            if edge_emb is None:
                mha_simple_n2n_fwd(
                    output,
                    sm_scores,
                    key_emb,
                    query_emb,
                    value_emb,
                    graph.graph_csc,
                    params,
                    norm_by_dim,
                    score_bias,
                    score_weight,
                    stream_id=stream,
                )
            else:
                mha_simple_n2n_efeat_fwd(
                    output,
                    sm_scores,
                    key_emb,
                    query_emb,
                    value_emb,
                    edge_emb,
                    graph.graph_csc,
                    params,
                    norm_by_dim,
                    score_bias,
                    score_weight,
                    stream_id=stream,
                )

        ctx.graph = graph
        ctx.params = params
        ctx.norm_by_dim = norm_by_dim
        ctx.score_bias_meta_data = get_tensor_meta_data(score_bias)
        ctx.save_for_backward(
            key_emb, query_emb, value_emb, edge_emb, sm_scores, score_weight
        )
        attn_dict['weight'] = sm_scores[1]
        output = output.to(original_dtype)

        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (
            key_emb,
            query_emb,
            value_emb,
            edge_emb,
            sm_scores,
            score_weight,
        ) = ctx.saved_tensors
        (
            needs_grad_key_emb,
            needs_grad_query_emb,
            needs_grad_value_emb,
            needs_grad_edge_emb,
            needs_grad_score_bias,
            needs_grad_score_weight,
            _,
        ) = ctx.needs_input_grad
        if not (
                needs_grad_key_emb
                or needs_grad_query_emb
                or needs_grad_value_emb
                or needs_grad_edge_emb
                or needs_grad_score_bias
                or needs_grad_score_weight
        ):
            return None, None, None, None, None, None

        grad_output = grad_output.detach().to(torch.float32).contiguous()

        if ctx.graph.num_dst_nodes > 0:
            grad_key_emb = maybe_empty_like(key_emb, needs_grad_key_emb)
            grad_query_emb = maybe_empty_like(query_emb, needs_grad_query_emb)
            grad_value_emb = maybe_empty_like(value_emb, needs_grad_value_emb)
            grad_sm_scores = torch.empty_like(sm_scores)

            # These two should be created if edge_emb and score_bias exist in
            # in the forward pass However, if they are passed as None, they also
            # don't require a gradient. Thus needs_grad_x should capture both
            # them existing in the forward pass but not requiring a gradient
            # and not existing in the first place.
            grad_edge_emb = maybe_empty_like(edge_emb, needs_grad_edge_emb)
            grad_score_bias = maybe_empty(
                **ctx.score_bias_meta_data, create_tensor=needs_grad_score_bias
            )
            grad_score_weight = maybe_empty_like(score_weight, needs_grad_score_weight)

            stream = torch.cuda.current_stream().cuda_stream

            if edge_emb is None:
                mha_simple_n2n_bwd(
                    grad_key_emb,
                    grad_query_emb,
                    grad_value_emb,
                    grad_sm_scores,
                    grad_output,
                    key_emb,
                    query_emb,
                    value_emb,
                    sm_scores,
                    ctx.graph.graph_csc,
                    ctx.params,
                    ctx.norm_by_dim,
                    score_weight,
                    grad_score_bias,
                    grad_score_weight,
                    stream_id=stream,
                )

            else:
                mha_simple_n2n_efeat_bwd(
                    grad_key_emb,
                    grad_query_emb,
                    grad_value_emb,
                    grad_edge_emb,
                    grad_sm_scores,
                    grad_output,
                    key_emb,
                    query_emb,
                    value_emb,
                    edge_emb,
                    sm_scores,
                    ctx.graph.graph_csc,
                    ctx.params,
                    ctx.norm_by_dim,
                    score_weight,
                    grad_score_bias,
                    grad_score_weight,
                    stream_id=stream,
                )
        else:
            grad_key_emb = maybe_zeros_like(key_emb, needs_grad_key_emb)
            grad_query_emb = maybe_zeros_like(query_emb, needs_grad_query_emb)
            grad_value_emb = maybe_zeros_like(value_emb, needs_grad_value_emb)
            grad_edge_emb = maybe_zeros_like(edge_emb, needs_grad_edge_emb)
            grad_score_bias = maybe_zeros(
                **ctx.score_bias_meta_data, create_tensor=needs_grad_score_bias
            )
            grad_score_weight = maybe_zeros_like(score_weight, needs_grad_score_weight)

        return (
            grad_key_emb,
            grad_query_emb,
            grad_value_emb,
            grad_edge_emb,
            grad_score_bias,
            grad_score_weight,
            None,
        )


class _mha_gat_v2_n2n_bipartite_autograd_with_attention_weights(torch.autograd.Function):
    """
    带注意力权重的mha_gat_v2_n2n
    """

    @staticmethod
    def forward(
            ctx,
            src_feat,
            dst_feat,
            edge_feat,
            attn_weights,
            graph,
            params,
            deterministic_dgrad,
            deterministic_wgrad
    ):
        origin_type = src_feat.dtype
        dim = src_feat.size(-1)
        src_feat = src_feat.detach().to(torch.float32).contiguous()
        dst_feat = dst_feat.detach().to(torch.float32).float().contiguous()
        attn_weights = attn_weights.detach().to(torch.float32).contiguous()
        edge_feat = maybe_detach(edge_feat)
        dim_out = dim if params.concat_heads else (dim // params.num_heads)
        output = torch.empty(
            graph.num_dst_nodes, dim_out, dtype=src_feat.dtype, device=src_feat.device
        )
        sm_scores = torch.empty(
            2,
            params.num_heads,
            graph.num_indices,
            dtype=src_feat.dtype,
            device=src_feat.device,
        )
        act_scores = torch.empty(
            graph.num_indices, dim, dtype=src_feat.dtype, device=src_feat.device
        )

        stream = torch.cuda.current_stream().cuda_stream

        if graph.num_dst_nodes > 0:
            if edge_feat is None:
                mha_gat_v2_n2n_fwd(
                    output,
                    sm_scores,
                    act_scores,
                    src_feat,
                    dst_feat,
                    attn_weights,
                    graph.graph_csc,
                    params,
                    stream_id=stream,
                )
            else:
                mha_gat_v2_n2n_efeat_fwd(
                    output,
                    sm_scores,
                    act_scores,
                    src_feat,
                    dst_feat,
                    edge_feat,
                    attn_weights,
                    graph.graph_csc,
                    params,
                    stream_id=stream,
                )

        ctx.graph = graph
        ctx.params = params
        ctx.deterministic_dgrad = deterministic_dgrad
        ctx.deterministic_wgrad = deterministic_wgrad
        ctx.dst_feat_meta_data = get_tensor_meta_data(dst_feat)
        ctx.save_for_backward(src_feat, edge_feat, attn_weights, sm_scores, act_scores)
        output = output.to(dtype=origin_type)

        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        src_feat, edge_feat, attn_weights, sm_scores, act_scores = ctx.saved_tensors
        (
            needs_grad_src_feat,
            needs_grad_dst_feat,
            needs_grad_efeat,
            needs_grad_weights,
            _,
            _,
            _,
            _,
        ) = ctx.needs_input_grad
        if not (
                needs_grad_src_feat
                or needs_grad_dst_feat
                or needs_grad_weights
                or needs_grad_efeat
        ):
            return None, None, None, None, None, None, None, None

        grad_output = grad_output.detach().to(torch.float32).contiguous()

        if ctx.graph.num_dst_nodes > 0:
            grad_src_feat = maybe_empty_like(src_feat, needs_grad_src_feat)
            grad_dst_feat = maybe_empty(
                **ctx.dst_feat_meta_data, create_tensor=needs_grad_dst_feat
            )
            # needs_grad_efeat is also False if edge_feat is None
            # thus capturing all possible cases
            grad_edge_feat = maybe_empty_like(edge_feat, needs_grad_efeat)
            grad_attn_weights = maybe_empty_like(attn_weights, needs_grad_weights)
            grad_wspace_feat = maybe_empty(
                (ctx.graph.num_indices, src_feat.size(1)),
                create_tensor=(needs_grad_src_feat and ctx.deterministic_dgrad),
                dtype=src_feat.dtype,
                device=src_feat.device,
            )
            grad_wspace_weights = maybe_empty(
                (ctx.graph.num_dst_nodes, attn_weights.size(0)),
                create_tensor=(needs_grad_weights and ctx.deterministic_wgrad),
                dtype=attn_weights.dtype,
                device=attn_weights.device,
            )
            # grad_sm_scores is basically a workspace, thus always required
            grad_sm_scores = torch.empty_like(sm_scores)

            stream = torch.cuda.current_stream().cuda_stream

            if edge_feat is None:
                mha_gat_v2_n2n_bwd(
                    grad_src_feat,
                    grad_dst_feat,
                    grad_attn_weights,
                    grad_sm_scores,
                    grad_output,
                    src_feat,
                    attn_weights,
                    sm_scores,
                    act_scores,
                    ctx.graph.graph_csc,
                    ctx.params,
                    grad_wspace_feat,
                    grad_wspace_weights,
                    stream_id=stream,
                )

            else:
                mha_gat_v2_n2n_efeat_bwd(
                    grad_src_feat,
                    grad_dst_feat,
                    grad_edge_feat,
                    grad_attn_weights,
                    grad_sm_scores,
                    grad_output,
                    src_feat,
                    attn_weights,
                    sm_scores,
                    act_scores,
                    ctx.graph.graph_csc,
                    ctx.params,
                    grad_wspace_feat,
                    grad_wspace_weights,
                    stream_id=stream,
                )
        else:
            grad_src_feat = maybe_zeros_like(src_feat, needs_grad_src_feat)
            grad_dst_feat = maybe_zeros(
                **ctx.dst_feat_meta_data, create_tensor=needs_grad_dst_feat
            )
            grad_edge_feat = maybe_zeros_like(edge_feat, needs_grad_efeat)
            grad_attn_weights = maybe_zeros_like(attn_weights, needs_grad_weights)

        return (
            grad_src_feat,
            grad_dst_feat,
            grad_edge_feat,
            grad_attn_weights,
            None,
            None,
            None,
            None,
        )


class _mha_gat_n2n_bipartite_autograd_with_attention_weights(torch.autograd.Function):
    """
    带注意力权重的mha_gat_n2n
    """

    @staticmethod
    def forward(
            ctx,
            src_feat,
            dst_feat,
            edge_feat,
            attn_weights,
            graph,
            params,
            deterministic_dgrad,
            deterministic_wgrad,
            high_precision_dgrad,
            high_precision_wgrad,
            attn_dict,
    ):
        dim = src_feat.size(-1)
        dim_out = dim if params.concat_heads else (dim // params.num_heads)
        output = torch.empty(
            graph.num_dst_nodes, dim_out, dtype=src_feat.dtype, device=src_feat.device
        )
        src_feat = src_feat.detach().contiguous()
        dst_feat = dst_feat.detach().contiguous()
        attn_weights = attn_weights.detach().contiguous()
        edge_feat = maybe_detach(edge_feat)

        sm_scores = torch.empty(
            2,
            params.num_heads,
            graph.num_indices,
            dtype=torch.float32,
            device=src_feat.device,
        )

        stream = torch.cuda.current_stream().cuda_stream

        if graph.num_dst_nodes > 0:
            if edge_feat is None:
                from pylibcugraphops.pytorch.utils import get_operator_from_module

                fwd_fun = get_operator_from_module(
                    ops,
                    "mha_gat_n2n_fwd",
                    (
                        output.dtype,
                        sm_scores.dtype,
                    ),
                )
                fwd_fun(
                    output,
                    sm_scores,
                    src_feat,
                    dst_feat,
                    attn_weights,
                    graph.graph_csc,
                    params,
                    stream_id=stream,
                )

            else:
                from pylibcugraphops.pytorch.utils import get_operator_from_module

                fwd_fun = get_operator_from_module(
                    ops,
                    "mha_gat_n2n_efeat_fwd",
                    (
                        output.dtype,
                        sm_scores.dtype,
                    ),
                )
                fwd_fun(
                    output,
                    sm_scores,
                    src_feat,
                    dst_feat,
                    edge_feat,
                    attn_weights,
                    graph.graph_csc,
                    params,
                    stream_id=stream,
                )

        ctx.graph = graph
        ctx.params = params
        ctx.deterministic_dgrad = deterministic_dgrad
        ctx.deterministic_wgrad = deterministic_wgrad
        ctx.high_precision_dgrad = high_precision_dgrad
        ctx.high_precision_wgrad = high_precision_wgrad
        ctx.save_for_backward(src_feat, dst_feat, edge_feat, attn_weights, sm_scores)
        attn_dict['weight'] = sm_scores[1].transpose(0, 1)

        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        src_feat, dst_feat, edge_feat, attn_weights, sm_scores = ctx.saved_tensors
        grad_output = grad_output.detach().contiguous()
        (
            needs_grad_src_feat,
            needs_grad_dst_feat,
            needs_grad_efeat,
            needs_grad_weights,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = ctx.needs_input_grad
        if not (
                needs_grad_src_feat
                or needs_grad_dst_feat
                or needs_grad_weights
                or needs_grad_efeat
        ):
            return None, None, None, None, None, None, None, None, None

        if ctx.graph.num_dst_nodes > 0:
            dgrad_dtype = (
                torch.float32 if ctx.high_precision_dgrad else grad_output.dtype
            )
            wgrad_dtype = (
                torch.float32 if ctx.high_precision_wgrad else grad_output.dtype
            )
            grad_src_feat = maybe_empty_like(
                src_feat, needs_grad_src_feat, dtype=dgrad_dtype
            )
            grad_dst_feat = maybe_empty_like(
                dst_feat, needs_grad_dst_feat, dtype=dgrad_dtype
            )
            grad_edge_feat = maybe_empty_like(
                edge_feat, needs_grad_efeat, dtype=dgrad_dtype
            )
            grad_attn_weights = maybe_empty_like(
                attn_weights, needs_grad_weights, dtype=wgrad_dtype
            )
            grad_wspace_feat = maybe_empty(
                (ctx.graph.num_indices, src_feat.size(1)),
                create_tensor=(needs_grad_dst_feat and ctx.deterministic_dgrad),
                dtype=dgrad_dtype,
                device=attn_weights.device,
            )
            grad_wspace_weight = maybe_empty(
                (ctx.graph.num_dst_nodes, attn_weights.size(0)),
                create_tensor=(needs_grad_weights and ctx.deterministic_wgrad),
                dtype=wgrad_dtype,
                device=attn_weights.device,
            )
            grad_sm_scores = torch.empty_like(sm_scores)

            stream = torch.cuda.current_stream().cuda_stream

            if edge_feat is None:
                from pylibcugraphops.pytorch.utils import get_operator_from_module

                bwd_fun = get_operator_from_module(
                    ops,
                    "mha_gat_n2n_bwd",
                    (
                        grad_output.dtype,
                        dgrad_dtype,
                        wgrad_dtype,
                        sm_scores.dtype,
                    ),
                )
                bwd_fun(
                    grad_src_feat,
                    grad_dst_feat,
                    grad_attn_weights if grad_wspace_weight is None else None,
                    grad_sm_scores,
                    grad_output,
                    src_feat,
                    dst_feat,
                    attn_weights,
                    sm_scores,
                    ctx.graph.graph_csc,
                    ctx.params,
                    grad_wspace_feat,
                    grad_wspace_weight,
                    stream_id=stream,
                )

                if (grad_wspace_weight is not None) and (grad_attn_weights is not None):
                    grad_attn_weights = grad_wspace_weight.sum(dim=0)

            else:
                from pylibcugraphops.pytorch.utils import get_operator_from_module

                bwd_fun = get_operator_from_module(
                    ops,
                    "mha_gat_n2n_efeat_bwd",
                    (
                        grad_output.dtype,
                        dgrad_dtype,
                        wgrad_dtype,
                        sm_scores.dtype,
                    ),
                )
                bwd_fun(
                    grad_src_feat,
                    grad_dst_feat,
                    grad_edge_feat,
                    grad_attn_weights if grad_wspace_weight is None else None,
                    grad_sm_scores,
                    grad_output,
                    src_feat,
                    dst_feat,
                    edge_feat,
                    attn_weights,
                    sm_scores,
                    ctx.graph.graph_csc,
                    ctx.params,
                    grad_wspace_feat,
                    grad_wspace_weight,
                    stream_id=stream,
                )

                if (grad_wspace_weight is not None) and (grad_attn_weights is not None):
                    grad_attn_weights = grad_wspace_weight.sum(dim=0)

            if (grad_src_feat is not None) and (grad_src_feat.dtype != src_feat.dtype):
                grad_src_feat = grad_src_feat.to(dtype=src_feat.dtype)

            if (grad_dst_feat is not None) and (grad_dst_feat.dtype != dst_feat.dtype):
                grad_dst_feat = grad_dst_feat.to(dtype=dst_feat.dtype)

            if (grad_edge_feat is not None) and (
                    grad_edge_feat.dtype != edge_feat.dtype
            ):
                grad_edge_feat = grad_edge_feat.to(dtype=edge_feat.dtype)

            if (grad_attn_weights is not None) and (
                    grad_attn_weights.dtype != attn_weights.dtype
            ):
                grad_attn_weights = grad_attn_weights.to(dtype=attn_weights.dtype)

        else:
            grad_src_feat = maybe_zeros_like(src_feat, needs_grad_src_feat)
            grad_dst_feat = maybe_zeros_like(dst_feat, needs_grad_dst_feat)
            grad_edge_feat = maybe_zeros_like(edge_feat, needs_grad_efeat)
            grad_attn_weights = maybe_zeros_like(attn_weights, needs_grad_weights)

        return (
            grad_src_feat,
            grad_dst_feat,
            grad_edge_feat,
            grad_attn_weights,
            None,
            None,
            None,
            None,
            None,
            None,
        )
