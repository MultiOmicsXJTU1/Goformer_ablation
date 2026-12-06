#!/usr/bin/env python3
"""为新的GOFormer消融实验生成固定随机图；在原GOFormer环境直接运行。
方法：固定GO节点及图结构，随机置换基因身份，改变基因-GO关联。
保留节点数、边数、GO节点连接数及无标签拓扑；不是独立重采样每条边。
新图必须用于相应的随机图预训练和下游微调，不能据此恢复未知的旧预训练随机图。
"""
import copy, csv, hashlib, importlib, json, pickle, sys
import importlib.util
from pathlib import Path
import numpy as np

# ==================== 修改这里，直接运行 ====================
PROJECT_ROOT = Path('/home/xiaoyuchen//goformer/Goformer_ablation/陈浩然师兄代码')  # GOFormer_ablation根目录
MODEL_ARGS_PATH = PROJECT_ROOT / 'args/cell_type_annotation/model_args_highacc.json'
SEED = 42
OUTPUT_DIR = PROJECT_ROOT / f'data/graph/random_graph_seed{SEED}'
DERANGEMENT = True  # True：每个基因均换成另一个token；不保证每条边都改变。
# MODEL_ARGS_PATH中graph参数须与完整模型/预训练使用的普通GO图一致。
# 原graph.py内部的 /home/shishulin/clm/utils/...pkl 缓存路径保持原有行为。
# 本脚本不会覆盖已生成的文件，也不会向旧预训练checkpoint目录写入新图。
# ==========================================================


def read_json(path):
    with open(path, encoding='utf-8') as f: return json.load(f)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def gene_permutation(n, seed, derangement=True):
    """返回old_token -> new_token的一一映射；采用独立的NumPy随机生成器。"""
    if n < 2: raise ValueError('至少需要两个基因才能打乱基因身份。')
    rng = np.random.default_rng(seed); original = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if not derangement or np.all(perm != original): return perm


def keyed_edges(graph):
    if graph.is_multigraph(): return [(u, v, k) for u, v, k in graph.edges(keys=True)]
    return [(u, v, None) for u, v in graph.edges()]


def edge_signature(graph):
    rows = sorted((repr(u), repr(v), repr(k)) for u, v, k in keyed_edges(graph))
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def randomize_gene_labels(graph, n, seed, derangement=True):
    import networkx as nx
    missing = [i for i in range(n) if i not in graph]
    if missing:
        raise ValueError(f'基础图不是最终token图，缺少{len(missing)}个整数基因编号，例如{missing[:8]}。')
    if not nx.is_directed_acyclic_graph(graph): raise ValueError('基础图必须是有向无环图。')
    perm = gene_permutation(n, seed, derangement)
    mapping = {i: int(perm[i]) for i in range(n)}
    randomized = nx.relabel_nodes(graph, mapping, copy=True)
    # 一一置换只改基因身份，保持GO及无标签结构；不得在后续重新过滤/重新采样。
    if set(randomized.nodes) != set(graph.nodes): raise RuntimeError('随机化意外改变了节点集合。')
    before, after = keyed_edges(graph), keyed_edges(randomized)
    expected = {(mapping.get(u, u), mapping.get(v, v), k) for u, v, k in before}
    if len(before) != len(after) or expected != set(after): raise RuntimeError('随机化边验证失败。')
    genes = set(range(n)); go_nodes = set(graph.nodes) - genes
    if any(graph.in_degree(g) != randomized.in_degree(g) or graph.out_degree(g) != randomized.out_degree(g) for g in go_nodes):
        raise RuntimeError('GO节点连接数发生变化。')
    if sorted(graph.out_degree(i) for i in genes) != sorted(randomized.out_degree(i) for i in genes):
        raise RuntimeError('基因出度分布发生变化。')
    associations_before = {(u, v) for u, v, _ in before if u in genes and v in go_nodes}
    associations_after = {(u, v) for u, v, _ in after if u in genes and v in go_nodes}
    if not associations_before: raise ValueError('基础图中没有基因到GO的关联。')
    if associations_before == associations_after:
        raise ValueError('基因置换后GO关联完全未改变，此图或种子不能形成有效的关联消融。请核对基础图或更换种子。')
    metadata = dict(method='global_gene_label_permutation', seed=int(seed), derangement=bool(derangement),
        genes=int(n), nodes=int(graph.number_of_nodes()), edges=int(graph.number_of_edges()),
        changed_gene_tokens=int(np.count_nonzero(perm != np.arange(n))),
        gene_go_associations=len(associations_before),
        retained_gene_go_associations=len(associations_before & associations_after),
        changed_association_fraction=1.0 - len(associations_before & associations_after)/len(associations_before),
        base_edge_signature=edge_signature(graph), random_edge_signature=edge_signature(randomized),
        numpy_version=np.__version__, networkx_version=nx.__version__,
        intended_use='new random-graph pretraining and its downstream fine-tuning; not recovery of an unknown old graph')
    return randomized, perm, metadata


def import_graph_class():
    sys.path.insert(0, str(PROJECT_ROOT.resolve()))
    # 只在包不存在时回退；依赖torch/pyg缺失等错误保留原始报错。
    if importlib.util.find_spec('ablation_model') is not None:
        return importlib.import_module('ablation_model.graph').GoGraph
    return importlib.import_module('model.graph').GoGraph


def build_normal_graph(GoGraph, config):
    args = copy.deepcopy(config['graph'])
    with open(args['nx_graph'], 'rb') as f: args['nx_graph'] = pickle.load(f)
    for key in ('gene_id_dict', 'go_id_dict'): args[key] = read_json(args[key])
    n = int(config['model'].get('num_genes', len(args['gene_id_dict'])))
    if set(args['gene_id_dict'].values()) != set(range(n)):
        raise ValueError('gene_id_dict的token必须恰好为0..num_genes-1；先核对预训练词表，不要临时重编号。')
    graph = GoGraph(**args)
    if graph.gene_num != n: raise ValueError('基础图与配置的基因数不一致。')
    return graph, n


def build_final_graph(GoGraph, nx_graph, n):
    """直接转换已处理的token图，避免GoGraph构造器重新读入普通图缓存。"""
    graph = GoGraph.__new__(GoGraph); graph.nx_graph = nx_graph
    graph.pyg_graph, graph.node_map_index, graph.index_map_node = graph._GoGraph__trans2pyg(nx_graph)
    for reverse, tag in ((False, 'forward'), (True, 'backward')):
        src, dst, edges = graph._GoGraph__generate_layer_info(graph.pyg_graph, reverse)
        setattr(graph, f'nodes_src_{tag}', src); setattr(graph, f'nodes_dst_{tag}', dst)
        setattr(graph, f'edge_index_{tag}', edges)
    graph.graph_size = graph.pyg_graph.num_nodes
    graph.graph_layers = len(graph.nodes_src_forward)
    graph.gene_indices = [graph.node_map_index[i] for i in range(n)]
    graph.go_indices = sorted(set(range(graph.graph_size)) - set(graph.gene_indices))
    graph.target_indices = sorted(graph.node_map_index[i] for i in nx_graph if nx_graph.out_degree(i) == 0)
    graph.gene_num, graph.go_num, graph.target_num = n, len(graph.go_indices), len(graph.target_indices)
    return graph


def main():
    files = ['random_graph.pkl', 'random_graph_nx.pkl', 'gene_permutation.csv', 'generation.json']
    occupied = [str(OUTPUT_DIR/name) for name in files if (OUTPUT_DIR/name).exists()]
    if occupied: raise FileExistsError('生成文件已存在，为避免换图不覆盖：\n'+'\n'.join(occupied))
    if not MODEL_ARGS_PATH.is_file(): raise FileNotFoundError(f'模型配置不存在：{MODEL_ARGS_PATH}')
    GoGraph = import_graph_class(); config = read_json(MODEL_ARGS_PATH)
    base, n = build_normal_graph(GoGraph, config)
    print(f'基础图：gene={base.gene_num}, GO={base.go_num}, nodes={base.graph_size}', flush=True)
    nx_graph, perm, metadata = randomize_gene_labels(base.nx_graph, n, SEED, DERANGEMENT)
    graph = build_final_graph(GoGraph, nx_graph, n)
    if (graph.graph_size, graph.go_num, graph.graph_layers, graph.target_num) != (base.graph_size, base.go_num, base.graph_layers, base.target_num):
        raise RuntimeError('图规模或层数与基础图不一致，请核对原图转换实现。')
    metadata.update(model_args=str(MODEL_ARGS_PATH), model_args_sha256=file_sha256(MODEL_ARGS_PATH),
                    graph_layers=int(graph.graph_layers), go_num=int(graph.go_num))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 保存纯状态字典，避免model.graph/ablation_model.graph包名差异影响加载。
    with (OUTPUT_DIR/'random_graph.pkl').open('xb') as f:
        pickle.dump({'go_graph_state': vars(graph), 'generation': metadata}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (OUTPUT_DIR/'random_graph_nx.pkl').open('xb') as f:
        pickle.dump(nx_graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (OUTPUT_DIR/'gene_permutation.csv').open('x', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['original_gene_token', 'replacement_gene_token'])
        w.writerows(enumerate(map(int, perm)))
    metadata['random_graph_file_sha256'] = file_sha256(OUTPUT_DIR/'random_graph.pkl')
    (OUTPUT_DIR/'generation.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完成：{OUTPUT_DIR / "random_graph.pkl"}')
    print(f'基因-GO关联改变比例：{metadata["changed_association_fraction"]:.2%}')
    print('此文件需用于新的随机图预训练及对应微调；新图不保证匹配已有随机图权重。')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
