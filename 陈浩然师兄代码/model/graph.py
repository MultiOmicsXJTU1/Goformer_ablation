import pickle

import networkx
import torch
import torch_geometric as pyg
import networkx as nx
import numpy as np
from settings import base_folder

class GoGraph:
    """
    基因-GO图类
    """

    def __init__(self, nx_graph, subtype, min_num, max_num, jaccard_thr, min_out, min_in, gene_id_dict, go_id_dict):
        print('==================== prepare to preprocessing graph ====================')
        # todo 删除
        with open(f'{base_folder}/utils/{subtype}-{min_num}-{max_num}-{jaccard_thr}-{min_out}-{min_in}.pkl', 'rb') as f:
            self.nx_graph = pickle.load(f)
        self.nx_graph = self.__generate_transitive_closure_graph(self.nx_graph)
        edges_to_remove = set()
        for u, v, k in self.nx_graph.edges(keys=True):
            if self.nx_graph.nodes[u]['type'] != 'gene':
                edges_to_remove.add((u, v, k))
        self.nx_graph = self.__generate_simplified_graph(self.nx_graph)
        self.nx_graph.remove_edges_from(edges_to_remove)
        print(self.nx_graph)
        #######################################
        # self.nx_graph = self.__filter_go_graph(nx_graph, subtype, min_num, max_num, jaccard_thr, min_out, min_in,
        #                                        gene_id_dict, go_id_dict)
        self.pyg_graph, self.node_map_index, self.index_map_node = self.__trans2pyg(self.nx_graph)
        self.nodes_src_forward, self.nodes_dst_forward, self.edge_index_forward = self.__generate_layer_info(
            self.pyg_graph, False)
        self.nodes_src_backward, self.nodes_dst_backward, self.edge_index_backward = self.__generate_layer_info(
            self.pyg_graph, True)
        self.graph_size = self.pyg_graph.num_nodes
        self.graph_layers = len(self.nodes_src_forward.keys())
        self.gene_indices = [self.node_map_index[node] for node in range(len(gene_id_dict))]
        self.go_indices = sorted(list(set(range(self.graph_size)) - set(self.gene_indices)))
        self.target_indices = sorted([self.node_map_index[node] for node in self.nx_graph.nodes if
                                      self.nx_graph.out_degree(node) == 0])
        self.gene_num, self.go_num, self.target_num = (len(self.gene_indices), len(self.go_indices),
                                                       len(self.target_indices))
        # todo
        print(self.nx_graph)
        for i in range(len(self.edge_index_forward)):
            print(i, len(self.nodes_src_forward[i]), len(self.nodes_dst_forward[i]), self.edge_index_forward[i].shape)
        for i in range(len(self.edge_index_backward)):
            print(i, len(self.nodes_src_backward[i]), len(self.nodes_dst_backward[i]),
                  self.edge_index_backward[i].shape)
        print('==================== preprocess graph finished ====================')

    def __filter_go_graph(self, graph, subtype, min_num, max_num, jaccard_thr, min_out, min_in, gene_id_dict,
                          go_id_dict):
        """
        取原始基因-GO图的子图
        """
        # 1.保留BP/MF/CC子图
        graph = self.__generate_subtype_graph(graph, subtype)

        # 2.只保留基因节点可达的GO节点
        graph = self.__generate_reachable_graph(graph)

        # 3.将边沿着is_a或part_of关系传递
        graph = self.__generate_transitive_closure_graph(graph)

        # 4.根据基因集大小过滤
        graph = self.__filter_go_graph_by_geneset_size(graph, min_num, max_num)

        # 5.根据Jaccard系数过滤相似节点
        graph = self.__filter_go_graph_by_jaccard(graph, jaccard_thr)

        # 6.删除冗余边
        graph = self.__generate_simplified_graph(graph)

        # 7.过滤低连接度节点
        graph = self.__filter_go_graph_by_connectivity(graph, min_out, min_in)

        # 8.将孤立基因节点连接到未注释节点上
        gene_nodes = [node for node in graph.nodes if graph.nodes[node]['type'] == 'gene']
        isolate_nodes = [node for node in gene_nodes if graph.out_degree(node) == 0]
        for node in isolate_nodes:
            graph.add_edge(node, 'GO:9999999', 'unannotated', type='unannotated')

        # todo
        graph = self.__generate_transitive_closure_graph(graph)

        # 9.节点名称转换为token
        mapping = {}
        mapping.update(gene_id_dict)
        mapping.update(go_id_dict)
        nx.relabel_nodes(graph, mapping, copy=False)

        # todo 删除
        with open(f'full-{subtype}-{min_num}-{max_num}-{jaccard_thr}-{min_out}-{min_in}.pkl', 'wb') as f:
            pickle.dump(graph, f)

        return graph

    def __generate_subtype_graph(self, graph, subtype):
        """
        生成BP/MF/CC子图
        """
        if subtype == 'BP':
            nodes = nx.ancestors(graph, 'GO:0008150')  # BP
            nodes.add('GO:0008150')
        elif subtype == 'MF':
            nodes = nx.ancestors(graph, 'GO:0003674')
            nodes.add('GO:0003674')
        elif subtype == 'CC':
            nodes = nx.ancestors(graph, 'GO:0005575')
            nodes.add('GO:0005575')
        elif subtype == 'ALL':
            nodes = set(graph.nodes)
        else:
            raise ValueError(f'Invalid subtype: {subtype}')
        gene_nodes = [node for node in graph.nodes if graph.nodes[node]['type'] == 'gene'] + ['GO:9999999']
        nodes.update(gene_nodes)
        graph = nx.MultiDiGraph(graph.subgraph(nodes))

        return graph

    def __generate_reachable_graph(self, graph):
        """
        保留基因可达节点
        """
        gene_nodes = set(node for node in graph.nodes if graph.nodes[node]['type'] == 'gene')
        associated_go_nodes = set()
        for gene in gene_nodes:
            associated_go_nodes.update(nx.descendants(graph, gene))
        nodes_to_remove = set(graph.nodes) - set(associated_go_nodes) - set(gene_nodes)
        graph.remove_nodes_from(nodes_to_remove)

        return graph

    def __generate_transitive_closure_graph(self, graph):
        """
        生成传递闭包图
        """
        edges_to_add = set()
        for src, dst, key in graph.edges(keys=True):
            if graph.nodes[src]['type'] != 'gene' and key != 'is_a' and key != 'part_of':
                # GO-GO边，不处理regulate等关系
                continue
            elif graph.nodes[src]['type'] != 'gene' and (key == 'part_of' or key == 'is_a'):
                # GO-GO边，向后继节点传播is_a或part_of关系
                current_nodes = {(dst, key)}
                while len(current_nodes) != 0:
                    next_nodes = set()
                    for u, u_k in current_nodes:
                        for _, v, k in graph.edges(u, keys=True):
                            if k == 'is_a':
                                edges_to_add.add((src, v, u_k))
                                next_nodes.add((v, u_k))
                            elif k == 'part_of':
                                edges_to_add.add((src, v, k))
                                next_nodes.add((v, k))
                    current_nodes = next_nodes
            elif graph.nodes[src]['type'] == 'gene' and not key.startswith('NOT|'):
                # 基因-GO边，向后继节点传播非NOT边
                current_nodes = {dst}
                while len(current_nodes) != 0:
                    next_nodes = set()
                    for u in current_nodes:
                        for _, v, k in graph.edges(u, keys=True):
                            if k == 'is_a' or k == 'part_of':
                                edges_to_add.add((src, v, key))
                                next_nodes.add(v)
                    current_nodes = next_nodes
            else:
                # 基因-GO边，向前驱节点传播NOT边
                current_nodes = {dst}
                while len(current_nodes) != 0:
                    next_nodes = set()
                    for v in current_nodes:
                        for u, _, k in graph.in_edges(v, keys=True):
                            if k == 'is_a' or k == 'part_of':
                                edges_to_add.add((src, u, key))
                                next_nodes.add(u)
                    current_nodes = next_nodes
        graph.add_edges_from([(u, v, k, {'type': k}) for u, v, k in edges_to_add])

        return graph

    def __filter_go_graph_by_geneset_size(self, graph, min_num, max_num):
        """
        根据基因集大小过滤节点
        """
        # 计算基因集大小
        gene_sets = {}
        go_nodes = set(node for node in graph.nodes if graph.nodes[node]['type'] != 'gene')
        go_nodes.remove('GO:9999999')
        for node in go_nodes:
            edges = set(u for u, _, k in graph.in_edges(node, keys=True) if
                        graph.nodes[u]['type'] == 'gene' and not k.startswith('NOT|'))
            gene_sets[node] = len(edges)
        # 过滤基因集过大或过小的节点
        nodes_to_remove = set(node for node in go_nodes if not max_num > gene_sets[node] > min_num)
        graph.remove_nodes_from(nodes_to_remove)

        return graph

    def __filter_go_graph_by_jaccard(self, graph, jaccard_thr):
        """
        根据Jaccard系数过滤相似节点
        """
        # 计算基因集
        gene_sets = {}
        go_nodes = set(node for node in graph.nodes if graph.nodes[node]['type'] != 'gene')
        go_nodes.remove('GO:9999999')
        for node in go_nodes:
            edges = set(u for u, _, k in graph.in_edges(node, keys=True) if
                        graph.nodes[u]['type'] == 'gene' and not k.startswith('NOT|'))
            gene_sets[node] = edges
        # 计算Jaccard系数
        jaccard_coef = {}
        go_nodes = sorted(go_nodes)
        for i in range(len(go_nodes)):
            for j in range(i + 1, len(go_nodes)):
                node_a, node_b = go_nodes[i], go_nodes[j]
                jaccard = len(gene_sets[node_a] & gene_sets[node_b]) / len(gene_sets[node_a] | gene_sets[node_b])
                if jaccard > jaccard_thr:
                    jaccard_coef[(node_a, node_b)] = jaccard
        # 过滤相似度较高的节点
        nodes_to_remove = set()
        for node_a, node_b in jaccard_coef.keys():
            # 保留基因集较大的节点
            if len(gene_sets[node_a]) > len(gene_sets[node_b]):
                nodes_to_remove.add(node_b)
            elif len(gene_sets[node_a]) < len(gene_sets[node_b]):
                nodes_to_remove.add(node_a)
            else:
                # 基因集大小相同，保留特异性更大的节点
                if nx.has_path(graph, node_a, node_b):
                    nodes_to_remove.add(node_b)
                elif nx.has_path(graph, node_b, node_a):
                    nodes_to_remove.add(node_a)
        graph.remove_nodes_from(nodes_to_remove)

        return graph

    def __filter_go_graph_by_connectivity(self, graph, min_out, min_in):
        """
        根据连接度过滤节点
        """
        # 计算出度和入度
        in_degree = {}
        out_degree = {}
        go_nodes = set(node for node in graph.nodes if graph.nodes[node]['type'] != 'gene')
        go_nodes.remove('GO:9999999')
        for node in go_nodes:
            in_degree[node] = len(graph.in_edges(node))
            out_degree[node] = len(graph.edges(node))
        nodes_to_remove = set(node for node in go_nodes if min_out > out_degree[node] > 0
                              or min_in > in_degree[node] > 0)
        print(np.percentile(np.array(sorted([v for v in in_degree.values() if v != 0])), 25))
        print(np.percentile(np.array(sorted([v for v in out_degree.values() if v != 0])), 25))
        while len(nodes_to_remove) > 0:
            # 将边沿着is_a或part_of关系传递
            graph = self.__generate_transitive_closure_graph(graph)
            # 过滤低连接度节点
            graph.remove_nodes_from(nodes_to_remove)
            # 删除冗余边
            graph = self.__generate_simplified_graph(graph)
            in_degree = {}
            out_degree = {}
            go_nodes = set(node for node in graph.nodes if graph.nodes[node]['type'] != 'gene')
            go_nodes.remove('GO:9999999')
            for node in go_nodes:
                in_degree[node] = len(graph.in_edges(node))
                out_degree[node] = len(graph.edges(node))
            nodes_to_remove = set(node for node in go_nodes if min_out > out_degree[node] > 0
                                  or min_in > in_degree[node] > 0)

        return graph

    def __generate_simplified_graph(self, graph):
        """
        去除冗余边
        """
        # 构建一张只含is_a和part_of的GO-GO边的子图
        subgraph = nx.MultiDiGraph()
        for u, v, k in graph.edges(keys=True):
            if graph.nodes[u]['type'] == 'gene' or k == 'is_a' or k == 'part_of':
                subgraph.add_edge(u, v, key=k)
        # 预处理每个节点的所有子孙
        go_nodes = set(node for node in subgraph.nodes if graph.nodes[node]['type'] != 'gene')
        go_subgraph = subgraph.subgraph(go_nodes)
        go_descendants_map = {node: nx.descendants(go_subgraph, node) for node in go_nodes}
        # 删除非最具体的GO节点边
        edges_to_remove = set()
        for node in subgraph.nodes:
            associated_go_nodes = graph.edges(node, keys=True)
            for _, go_a, key_a in associated_go_nodes:
                for _, go_b, key_b in associated_go_nodes:
                    if go_a == go_b:
                        continue
                    if (graph.nodes[node]['type'] == 'gene'
                            and key_b.startswith('NOT|')
                            and graph.has_edge(node, go_a, key_b)
                            and go_a in go_descendants_map.get(go_b, set())):  # 基因节点，go_a是go_b的子孙且同时存在NOT边
                        # NOT边保留更通用的节点
                        edges_to_remove.add((node, go_b, key_b))
                    elif (graph.nodes[node]['type'] == 'gene'
                          and not key_b.startswith('NOT|')
                          and graph.has_edge(node, go_a, key_b)
                          and go_b in go_descendants_map.get(go_a, set())):  # 基因节点，go_b是go_a的子孙且同时存在非NOT边
                        # 非NOT边保留更具体的节点
                        edges_to_remove.add((node, go_b, key_b))
                    elif (graph.nodes[node]['type'] != 'gene'
                          and go_b in go_descendants_map.get(go_a, set())):  # GO节点，go_b是go_a的子孙
                        # GO边保留更具体的节点
                        edges_to_remove.add((node, go_b, key_b))
        graph.remove_edges_from(edges_to_remove)

        return graph

    def __trans2pyg(self, graph):
        """
        networkx图转换为pyg
        """
        index_map_node = {i: node for i, node in enumerate(graph.nodes)}  # pyg index名称 -> 节点映射
        node_map_index = {node: i for i, node in enumerate(graph.nodes)}  # 节点名称 -> pyg index映射
        graph = pyg.utils.from_networkx(graph)

        return graph, node_map_index, index_map_node

    def __generate_layer_info(self, graph, reverse=False):
        """
        生成图的层次信息
        """
        # 生成节点的层次标号
        edge_index = graph.edge_index.numpy()
        if reverse:
            edge_index = edge_index[[1, 0], :]
        layer_index = self.__top_sort(edge_index, graph.num_nodes)

        # 获取每一层的节点、以及以这些节点为目标节点的边
        bipartite_src_nodes = {}
        bipartite_dst_nodes = {}
        bipartite_edges = {}
        num_layers = layer_index.max().item() + 1
        for i in range(num_layers):
            nodes_i = np.where(layer_index == i)[0]
            edges_i = np.where(np.isin(edge_index[1], nodes_i))[0]
            src_nodes, dst_nodes, edges = self.__transform2bipartite(i, nodes_i, edges_i, reverse)
            bipartite_src_nodes[i] = src_nodes
            bipartite_dst_nodes[i] = dst_nodes
            bipartite_edges[i] = edges

        return bipartite_src_nodes, bipartite_dst_nodes, bipartite_edges

    def __top_sort(self, edge_index, num_nodes):
        """
        拓扑顺序
        """
        node_ids = np.arange(num_nodes, dtype=int)

        node_order = np.zeros(num_nodes, dtype=int)
        unevaluated_nodes = np.ones(num_nodes, dtype=bool)

        parent_nodes = edge_index[0]  # 边的源节点
        child_nodes = edge_index[1]  # 边的目标节点

        n = 0
        while unevaluated_nodes.any():
            # 找到还未被分配拓扑顺序的源节点
            unevaluated_mask = unevaluated_nodes[parent_nodes]

            # 找到这些源节点对应的目标节点
            unready_children = child_nodes[unevaluated_mask]

            # 需要满足两个条件才可以被标记：
            # 1. 节点本身尚未被标记
            # 2. 节点的所有源节点已经被标记
            nodes_to_evaluate = unevaluated_nodes & ~np.isin(node_ids, unready_children)

            # 更新节点的拓扑顺序，并进行标记
            node_order[nodes_to_evaluate] = n
            unevaluated_nodes[nodes_to_evaluate] = False

            n += 1

        return torch.from_numpy(node_order).long()

    def __transform2bipartite(self, layer, nodes_idx, edges_idx, reverse=False):
        """
        将每层的子图转换为二部图
        """
        target_nodes = nodes_idx
        edge_index = self.pyg_graph.edge_index[:, edges_idx]
        if reverse:
            edge_index = edge_index[[1, 0], :]
        source_nodes = np.array([]) if layer == 0 else np.unique(edge_index[0].numpy())

        source_map = {node: idx for idx, node in enumerate(source_nodes)}
        target_map = {node: idx for idx, node in enumerate(target_nodes)}
        global_src = edge_index[0].numpy()
        global_dst = edge_index[1].numpy()
        edge_index[0] = torch.tensor([source_map[node] for node in global_src])
        edge_index[1] = torch.tensor([target_map[node] for node in global_dst])

        return source_nodes, target_nodes, edge_index

    def get_layer_info(self, layer, reverse=False):
        """
        获取图的层信息
        """
        if reverse:
            return self.nodes_src_backward[layer], self.nodes_dst_backward[layer], self.edge_index_backward[layer]
        else:
            return self.nodes_src_forward[layer], self.nodes_dst_forward[layer], self.edge_index_forward[layer]


if __name__ == '__main__':
    from root import ROOT_PATH
    import json

    ORIGINAL_GRAPH_PATH = ROOT_PATH + '/data/graph/graph.pkl'
    GENE_ID2TOKEN_PATH = ROOT_PATH + '/data/token/gene_id2token.json'
    GO_ID2TOKEN_PATH = ROOT_PATH + '/data/token/go_id2token.json'
    with open(GENE_ID2TOKEN_PATH, 'r') as f:
        GENE_ID2TOKEN_DICT = json.load(f)
    with open(GO_ID2TOKEN_PATH, 'r') as f:
        GO_ID2TOKEN_DICT = json.load(f)
    with open(ORIGINAL_GRAPH_PATH, 'rb') as f:
        go_graph = pickle.load(f)
    graph = GoGraph(go_graph, 'BP', 15, 2000, 0.7, 2, 2, GENE_ID2TOKEN_DICT, GO_ID2TOKEN_DICT)
