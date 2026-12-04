import json
import os
import pickle

import cellxgene_census as cxg
import networkx as nx
import numpy as np
import obonet
import pandas as pd
from pybiomart import Dataset

from root import ROOT_PATH

GENE_LIST_PATH = ROOT_PATH + '/data/gene_list.csv'
GENE_ID2TOKEN_PATH = ROOT_PATH + '/data/token/gene_id2token.json'
GO_ID2TOKEN_PATH = ROOT_PATH + '/data/token/go_id2token.json'
GENE_NAME2ID_PATH = ROOT_PATH + '/data/token/gene_name2id.json'
GO_BASIC_PATH = ROOT_PATH + '/data/go_info/go-basic.obo'
GO_ANNOTATION_PATH = ROOT_PATH + '/data/go_info/goa_human.gaf'
ID_MAPPING_PATH = {
    'RNAcentral': ROOT_PATH + '/data/id_mapping/rnacentral2ensembl.tsv',
    'UniProtKB': ROOT_PATH + '/data/id_mapping/uniprotkb2ensembl.tab',
    'ComplexPortal': ROOT_PATH + '/data/id_mapping/complexportal2ensembl.tsv'
}
GRAPH_PATH = ROOT_PATH + '/data/graph/graph.pkl'


def process_gene_list():
    """
    根据ensembl注释信息获取基因列表，版本：Ensembl Release 115
    """
    print('=' * 20 + 'prepare to get gene list' + '=' * 20)

    # 获取ensembl注释的蛋白质编码基因和miRNA基因列表
    ensembl_dataset = Dataset(name='hsapiens_gene_ensembl', host='www.ensembl.org')
    ensembl_data = ensembl_dataset.query(
        filters={'biotype': ['protein_coding', 'miRNA']},
        attributes=['ensembl_gene_id', 'external_gene_name']
    )
    ensembl_data.columns = ['ensembl_id', 'gene_name']

    # 和CELLxGENE包含的基因列表取交集
    with (cxg.open_soma(census_version="2025-01-30") as census):
        cxg_gene = cxg.get_var(census, "Homo sapiens")
        ensembl_data = ensembl_data[ensembl_data['ensembl_id'].isin(cxg_gene['feature_id'])]
        ensembl_data['gene_name'] = ensembl_data['gene_name'].fillna(ensembl_data['ensembl_id'])

    ensembl_data.to_csv(GENE_LIST_PATH, index=False)

    os.makedirs(os.path.dirname(GENE_ID2TOKEN_PATH), exist_ok=True)
    id2token_dict = {ensembl_data['ensembl_id'].iloc[i]: i for i in range(ensembl_data.shape[0])}
    with open(GENE_ID2TOKEN_PATH, 'w', encoding='utf-8') as f:
        json.dump(id2token_dict, f, ensure_ascii=False)

    print('=' * 20 + 'get gene list finished' + '=' * 20)


def process_go_graph():
    """
    构建基因-GO图
    获取GO通路信息: https://geneontology.org/，版本：2025-10-10
    """
    if not os.path.exists(GO_BASIC_PATH):
        print(f'can not find file {GO_BASIC_PATH}, please download from: https://geneontology.org/')
        pass

    print('=' * 20 + 'prepare to process go graph' + '=' * 20)

    # 读取GO注释文件
    go_annotation = pd.read_csv(GO_ANNOTATION_PATH, sep='\t', comment='!', low_memory=False)
    go_annotation = go_annotation.iloc[:, [0, 1, 3, 4]]
    go_annotation.columns = ['db', 'db_id', 'qualifier', 'go_id']

    # 将RNAcentral、UniProKB、ComplexPortal的ID分别映射到Ensembl ID
    go_annotation_rnacentral = rnacentral_id_mapping(go_annotation)
    go_annotation_uniprotkb = uniprotkb_id_mapping(go_annotation)
    go_annotation_complexportal = complexportal_id_mapping(go_annotation)

    # 筛选目标基因
    go_annotation = pd.concat([go_annotation_rnacentral, go_annotation_uniprotkb, go_annotation_complexportal])
    gene_list = pd.read_csv(GENE_LIST_PATH)['ensembl_id'].tolist()
    go_annotation = go_annotation[go_annotation['ensembl_id'].isin(gene_list)]

    # 未注释基因连接到一簇
    go_unannotation = pd.DataFrame({
        'ensembl_id': list(set(gene_list) - set(go_annotation['ensembl_id'])),
        'go_id': 'GO:9999999',
        'qualifier': 'unannotated'
    })
    go_annotation = pd.concat([go_annotation, go_unannotation])
    go_annotation.drop_duplicates(subset=['ensembl_id', 'go_id', 'qualifier'], inplace=True)  # 去重

    # 获取GO的DAG，删除全局属性
    graph = obonet.read_obo(GO_BASIC_PATH)
    graph.graph.clear()

    # 将gene节点加入图中，节点只保留类型属性(go和gene)
    for node in graph.nodes:
        attrs = graph.nodes[node]
        keys = [key for key in attrs.keys()]
        for key in keys:
            del attrs[key]
    nx.set_node_attributes(graph, 'go', 'type')  # GO节点
    graph.add_node('GO:9999999', type='go')  # 未注释节点
    go_id2token_dict = {}
    for i, node in enumerate(graph.nodes):
        go_id2token_dict[node] = len(gene_list) + i
    os.makedirs(os.path.dirname(GENE_ID2TOKEN_PATH), exist_ok=True)
    with open(GO_ID2TOKEN_PATH, 'w', encoding='utf-8') as f:
        json.dump(go_id2token_dict, f)
    graph.add_nodes_from(gene_list, type='gene')  # 基因节点

    # 将基因-GO边加入图中，边属性为类型属性
    graph.add_edges_from([
        (
            row['ensembl_id'],
            row['go_id'],
            row['qualifier']
        )
        for index, row in go_annotation.iterrows()
    ])
    for src, dest, key, data in graph.edges(keys=True, data=True):
        data['type'] = key

    os.makedirs(os.path.dirname(GRAPH_PATH), exist_ok=True)
    with open(GRAPH_PATH, 'wb') as f:
        pickle.dump(graph, f)

    print('=' * 20 + 'process go graph finished' + '=' * 20)


def rnacentral_id_mapping(go_annotation):
    """
    RNAcentral ID转换为Ensembl ID 版本：1.26.0
    映射文件：https://ftp.ebi.ac.uk/pub/databases/RNAcentral/releases/26.0/id_mapping/database_mappings/
    """
    # 获取GO注释中RNAcentral相关行
    go_annotation_rnacentral = go_annotation[go_annotation['db'] == 'RNAcentral']

    # 读取RNAcentral提供的映射文件
    rnacentral2ensembl = pd.read_csv(ID_MAPPING_PATH['RNAcentral'], sep='\t', header=None)
    rnacentral2ensembl = rnacentral2ensembl.iloc[:, [0, 3, 5]]
    rnacentral2ensembl.columns = ['rnacentral_id', 'taxon_id', 'ensembl_id']

    # 处理映射表信息
    rnacentral2ensembl = rnacentral2ensembl[rnacentral2ensembl['taxon_id'] == 9606]  # 仅保留人类物种
    rnacentral2ensembl['ensembl_id'] = rnacentral2ensembl['ensembl_id'].str.split('.').str[0]  # 去除版本标识
    rnacentral2ensembl['rnacentral_id'] = (rnacentral2ensembl['rnacentral_id']
                                           + '_'
                                           + rnacentral2ensembl['taxon_id'].astype(str))  # 拼接物种ID，和GO注释格式一致

    # 取映射表和GO注释中RNAcentral_ID的交集
    intersect_id = list(set(rnacentral2ensembl['rnacentral_id']).intersection(set(go_annotation_rnacentral['db_id'])))
    rnacentral2ensembl = rnacentral2ensembl[rnacentral2ensembl['rnacentral_id'].isin(intersect_id)]
    go_annotation_rnacentral = go_annotation_rnacentral[go_annotation_rnacentral['db_id'].isin(intersect_id)]

    # 两表做内连接，去重
    go_annotation_rnacentral = pd.merge(go_annotation_rnacentral, rnacentral2ensembl, left_on='db_id',
                                        right_on='rnacentral_id', how='inner', sort=False)
    go_annotation_rnacentral = go_annotation_rnacentral[['ensembl_id', 'go_id', 'qualifier']]
    go_annotation_rnacentral.drop_duplicates(subset=['ensembl_id', 'go_id', 'qualifier'], inplace=True)

    return go_annotation_rnacentral


def uniprotkb_id_mapping(go_annotation):
    """
    UniProtKB ID转换为Ensembl ID 版本：1.26.0
    映射文件：https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/idmapping/
    """
    # 获取GO注释中UniProtKB相关行
    go_annotation_uniprotkb = go_annotation[go_annotation['db'] == 'UniProtKB']

    # 读取UniProtKB提供的映射文件
    uniprotkb2ensembl = pd.read_csv(ID_MAPPING_PATH['UniProtKB'], sep='\t', header=None, low_memory=False)
    uniprotkb2ensembl = uniprotkb2ensembl.iloc[:, [0, 18]]
    uniprotkb2ensembl.columns = ['prot_id', 'ensembl_id']

    # 处理映射表信息
    uniprotkb2ensembl.dropna(subset='ensembl_id', inplace=True)  # 去除无映射的行
    uniprotkb2ensembl['ensembl_id'] = uniprotkb2ensembl['ensembl_id'].astype(str).str.split(';')  # 多映射关系转换为列表
    uniprotkb2ensembl = uniprotkb2ensembl.explode('ensembl_id')  # 将多映射关系拆分为多行
    uniprotkb2ensembl['ensembl_id'] = uniprotkb2ensembl['ensembl_id'].str.strip()  # 去除首尾多余的空格
    uniprotkb2ensembl['ensembl_id'] = uniprotkb2ensembl['ensembl_id'].str.split('.').str[0]  # 去除版本标识

    # 取映射表和GO注释中UniProtKB_ID的交集
    intersect_id = list(set(uniprotkb2ensembl['prot_id']).intersection(set(go_annotation_uniprotkb['db_id'])))
    uniprotkb2ensembl = uniprotkb2ensembl[uniprotkb2ensembl['prot_id'].isin(intersect_id)]
    go_annotation_uniprotkb = go_annotation_uniprotkb[go_annotation_uniprotkb['db_id'].isin(intersect_id)]

    # 两表做内连接，去重
    go_annotation_uniprotkb = pd.merge(go_annotation_uniprotkb, uniprotkb2ensembl, left_on='db_id', right_on='prot_id',
                                       how='inner', sort=False)
    go_annotation_uniprotkb = go_annotation_uniprotkb[['ensembl_id', 'go_id', 'qualifier']]
    go_annotation_uniprotkb.drop_duplicates(subset=['ensembl_id', 'go_id', 'qualifier'], inplace=True)

    return go_annotation_uniprotkb


def complexportal_id_mapping(go_annotation):
    """
    ComplexPortal ID转换为Ensembl ID 版本：25-08-08
    映射文件：https://ftp.ebi.ac.uk/pub/databases/intact/complex/2025-08-08/complextab/
    """
    # 获取GO注释中ComplexPortal相关行
    go_annotation_complexportal = go_annotation[go_annotation['db'] == 'ComplexPortal']

    # 读取ComplexPortal提供的映射文件
    complexportal2ensembl = pd.read_csv(ID_MAPPING_PATH['ComplexPortal'], sep='\t')
    complexportal2ensembl = complexportal2ensembl[
        ['#Complex ac', 'Identifiers (and stoichiometry) of molecules in complex']]
    complexportal2ensembl.columns = ['complex_id', 'prot_id']

    # 处理映射表信息
    complexportal2ensembl['prot_id'] = complexportal2ensembl['prot_id'].str.split('|')  # 转换为成分列表
    complexportal2ensembl = complexportal2ensembl.explode('prot_id')  # 将复合体拆分成多行
    complexportal2ensembl['prot_id'] = (complexportal2ensembl['prot_id']
                                        .str.replace(r'\(\d+\)$', '', regex=True))  # 去除计数信息

    # 继续处理互斥组，拆分为多行
    complexportal2ensembl['prot_id'] = complexportal2ensembl['prot_id'].str.replace(r'[\[\]]', '', regex=True)
    complexportal2ensembl['prot_id'] = complexportal2ensembl['prot_id'].str.split(',')
    complexportal2ensembl = complexportal2ensembl.explode('prot_id')
    complexportal2ensembl = complexportal2ensembl[~complexportal2ensembl['prot_id'].str.startswith('CHEBI')]  # 去除化学分子组分
    complexportal2ensembl['prot_id'] = complexportal2ensembl['prot_id'].str.split('-').str[0]  # 去除亚型信息

    # 映射表和GO注释中ComplexPortal_ID的交集
    intersect_id = list(
        set(complexportal2ensembl['complex_id']).intersection(set(go_annotation_complexportal['db_id'])))
    complexportal2ensembl = complexportal2ensembl[complexportal2ensembl['complex_id'].isin(intersect_id)]
    go_annotation_complexportal = go_annotation_complexportal[go_annotation_complexportal['db_id'].isin(intersect_id)]

    # 两表做内连接，根据组分类型分别在RNAcentral和UniProtKB数据库中进行映射，去重
    go_annotation_complexportal = pd.merge(go_annotation_complexportal, complexportal2ensembl, left_on='db_id',
                                           right_on='complex_id', how='inner', sort=False)
    go_annotation_complexportal['db_id'] = go_annotation_complexportal['prot_id']
    go_annotation_complexportal['db'] = np.where(
        go_annotation_complexportal['db_id'].str.startswith('URS'),
        'RNAcentral',
        'UniProtKB'
    )
    go_annotation_complexportal = go_annotation_complexportal.drop(columns=['complex_id', 'prot_id'])
    go_annotation_complexportal = pd.concat([
        rnacentral_id_mapping(go_annotation_complexportal),
        uniprotkb_id_mapping(go_annotation_complexportal)
    ])
    go_annotation_complexportal.drop_duplicates(subset=['ensembl_id', 'go_id', 'qualifier'], inplace=True)

    return go_annotation_complexportal


if __name__ == '__main__':
    process_gene_list()
    # process_go_graph()
