import json
import os
import pickle
import glob
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import scanpy as sc
import pubchempy as pcp
import scipy
import pybiomart
import tqdm
from datasets import Dataset, DatasetDict
from scipy.sparse import csr_matrix, issparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def encode_labels(adata, column_name):
    """
    标签编码
    """
    label_encoder = LabelEncoder()
    adata.obs[column_name] = label_encoder.fit_transform(adata.obs[column_name])
    label_mapping = {
        int(code): label
        for label, code in zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))
    }
    return adata, label_mapping


def split_dataset(adata, stratify_column=None, include_test=True, val_size=0.1, test_size=0.3, random_state=42):
    """
    划分训练集、验证集和测试集
    """
    if include_test:
        train_idx, val_test_idx = train_test_split(
            np.arange(adata.n_obs),
            test_size=test_size,
            stratify=adata.obs[stratify_column] if stratify_column is not None else None,
            random_state=random_state
        )
        val_idx, test_idx = train_test_split(
            val_test_idx,
            test_size=0.5,
            stratify=adata.obs[stratify_column][val_test_idx] if stratify_column is not None else None,
            random_state=random_state
        )
        adata.obs['split'] = 'train'
        adata.obs.iloc[val_idx, adata.obs.columns.get_loc('split')] = 'val'
        adata.obs.iloc[test_idx, adata.obs.columns.get_loc('split')] = 'test'
    else:
        train_idx, val_idx = train_test_split(
            np.arange(adata.n_obs), test_size=val_size, stratify=adata.obs[stratify_column], random_state=random_state
        )
        adata.obs['split'] = 'train'
        adata.obs.iloc[val_idx, adata.obs.columns.get_loc('split')] = 'val'
    return adata


def remove_duplicate(adata, column='gene_symbol'):
    """
    去除重复基因，保留表达量最高的那个
    """
    var = adata.var.copy()
    var['total_counts'] = np.ravel(adata.X.sum(axis=0))
    var['indices'] = np.arange(adata.n_vars)
    if column is None:
        column = 'index'
        var[column] = var.index
    keep_indices = var.sort_values('total_counts', ascending=False).drop_duplicates(subset=column, keep='first')
    keep_indices = sorted(keep_indices['indices'].values)
    adata = adata[:, keep_indices]
    if column is None:
        var.drop(columns=['index'], inplace=True)

    return adata


def mapping_to_ensembl(gene_list):
    """
    Gene Symbol转换为Ensembl ID
    """
    original_df = pd.DataFrame({'gene_symbol': gene_list})
    gene_map = {gene.upper(): gene for gene in gene_list}
    gene_list = list(gene_map.keys())
    dataset = pybiomart.Dataset(name='hsapiens_gene_ensembl', host='www.ensembl.org', port=80)
    chrom_order = [str(i) for i in range(1, 23)] + ['X', 'Y', 'MT']
    # 1 先根据 gene symbol 查找
    symbol_query = dataset.query(
        attributes=['external_gene_name', 'ensembl_gene_id', 'chromosome_name']
    )
    symbol_query.columns = ['gene_symbol', 'ensembl_id', 'chromosome_name']
    symbol_query['gene_symbol'] = symbol_query['gene_symbol'].str.upper()
    symbol_query = symbol_query[symbol_query['gene_symbol'].isin(gene_list)]
    symbol_query['chromosome_name'] = pd.Categorical(
        symbol_query['chromosome_name'],
        categories=chrom_order,
        ordered=True
    )
    symbol_query = symbol_query.sort_values(by=['gene_symbol', 'chromosome_name'])
    symbol_query = symbol_query.drop_duplicates(subset=['gene_symbol'], keep='first')
    # 2 未匹配到的基因再根据 gene synonym 查找
    matched_genes = symbol_query['gene_symbol'].tolist()
    unmatched_genes = list(set(gene_list) - set(matched_genes))
    if unmatched_genes:
        synonym_query = dataset.query(
            attributes=['external_synonym', 'ensembl_gene_id', 'chromosome_name']
        )
        synonym_query.columns = ['gene_symbol', 'ensembl_id', 'chromosome_name']
        synonym_query['gene_symbol'] = synonym_query['gene_symbol'].str.upper()
        synonym_query = synonym_query[synonym_query['gene_symbol'].isin(unmatched_genes)]
        synonym_query['chromosome_name'] = pd.Categorical(
            synonym_query['chromosome_name'],
            categories=chrom_order,
            ordered=True
        )
        synonym_query = synonym_query.sort_values(by=['gene_symbol', 'chromosome_name'])
        synonym_query = synonym_query.drop_duplicates(subset=['gene_symbol'], keep='first')
        symbol_query = pd.concat([symbol_query, synonym_query])
    symbol_query['gene_symbol'] = symbol_query['gene_symbol'].map(gene_map)
    final_df = pd.merge(original_df, symbol_query[['gene_symbol', 'ensembl_id']], on='gene_symbol', how='left')

    return final_df


def mapping_to_symbol(ensembl_list):
    """
    Ensembl ID转换为Gene Symbol
    """
    original_df = pd.DataFrame({'ensembl_id': ensembl_list})
    dataset = pybiomart.Dataset(name='hsapiens_gene_ensembl', host='www.ensembl.org')
    query = dataset.query(
        attributes=['external_gene_name', 'ensembl_gene_id']
    )
    query.columns = ['gene_symbol', 'ensembl_id']
    query = query[query['ensembl_id'].isin(ensembl_list)]
    query['gene_symbol'] = query['gene_symbol'].fillna(query['ensembl_id'])
    final_df = pd.merge(original_df, query, on='ensembl_id', how='left')
    final_df['gene_symbol'] = final_df['gene_symbol'].fillna(final_df['ensembl_id'])

    return final_df


def mapping_drug_to_smiles(drug_list):
    """
    获取药物的SMILE
    """
    results = []
    for drug in tqdm.tqdm(drug_list, desc='Querying PubChem'):
        compounds = pcp.get_compounds(drug, 'name')
        if len(compounds) == 1:
            c = compounds[0]
            results.append({
                'drug_name': drug,
                'drug_cid': c.cid,
                'drug_smiles': c.smiles
            })

    final_df = pd.DataFrame(results)
    return final_df


class CellTypeAnnotationProcessor:
    """
    细胞类型注释预处理器
    """

    def __init__(
            self,
            dataset_dir,
            go_former_token_dict_path,
            scbert_token_dict_path,
            gene_former_token_dict_path,
            gene_former_median_dict_path,
            scgpt_token_dict_path
    ):
        self.dataset_dir = dataset_dir
        with open(go_former_token_dict_path, 'r') as f:
            self.go_former_token_dict = json.load(f)
        with open(scbert_token_dict_path, 'r') as f:
            self.scbert_token_dict = json.load(f)
        with open(gene_former_token_dict_path, 'rb') as f:
            self.gene_former_token_dict = pickle.load(f)
        with open(gene_former_median_dict_path, 'rb') as f:
            self.gene_former_median_dict = pickle.load(f)
        with open(scgpt_token_dict_path, 'r') as f:
            self.scgpt_token_dict = json.load(f)

    def _digitize(self, x, bins, side="one"):
        assert x.ndim == 1 and bins.ndim == 1

        left_digits = np.digitize(x, bins)
        if side == "one":
            return left_digits

        right_difits = np.digitize(x, bins, right=True)

        rands = np.random.rand(len(x))  # uniform random numbers

        digits = rands * (right_difits - left_digits) + left_digits
        digits = np.ceil(digits).astype(np.int64)
        return digits

    def process_go_former(self, adata):
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.go_former_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.go_former_token_dict.get(x, -1)).values

        def create_dict_from_split(split_name):
            gene_ids = []
            gene_exprs = []
            cell_types = []
            subset = adata[adata.obs['split'] == split_name].copy()

            for i in range(subset.n_obs):
                row = subset.X[i]
                gene_id = gene_tokens[row.indices].tolist()
                gene_expr = row.data.tolist()
                cell_type = subset.obs['cell_type'].iloc[i]
                gene_ids.append(gene_id)
                gene_exprs.append(gene_expr)
                cell_types.append(cell_type)

            data_dict = {
                "gene_id": gene_ids,
                "gene_expr": gene_exprs,
                "cell_type": cell_types
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scbert(self, adata):
        # 归一化
        adata = adata[:, adata.var['gene_symbol'].isin(self.scbert_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata, base=2)
        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scbert_token_dict.get(x, -1)).values

        def create_dict_from_split(split_name):
            gene_ids = []
            gene_exprs = []
            cell_types = []
            subset = adata[adata.obs['split'] == split_name].copy()

            for i in range(subset.n_obs):
                row = subset.X[i]
                gene_id = gene_tokens[row.indices].tolist()
                gene_expr = row.data.tolist()
                cell_type = subset.obs['cell_type'].iloc[i]
                gene_ids.append(gene_id)
                gene_exprs.append(gene_expr)
                cell_types.append(cell_type)

            data_dict = {
                "gene_id": gene_ids,
                "gene_expr": gene_exprs,
                "cell_type": cell_types
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_gene_former(self, adata):
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.gene_former_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4)
        factors = np.array([self.gene_former_median_dict.get(i, 1.0) for i in adata.var['ensembl_id']])
        factors = (1.0 / factors).reshape(1, -1)
        adata.X = adata.X.multiply(csr_matrix(factors))
        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.gene_former_token_dict.get(x, -1)).values

        def create_dict_from_split(split_name):
            input_ids = []
            lengths = []
            labels = []
            subset = adata[adata.obs['split'] == split_name].copy()

            for i in range(subset.n_obs):
                row = subset.X[i]
                sorted_idx = np.argsort(row.data)[::-1][:2048]
                gene_indices = row.indices[sorted_idx]
                input_id = gene_tokens[gene_indices].tolist()
                length = len(input_id)
                label = subset.obs['cell_type'].iloc[i]
                input_ids.append(input_id)
                lengths.append(length)
                labels.append(label)

            data_dict = {
                "input_ids": input_ids,
                "length": lengths,
                "label": labels
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scgpt(self, adata, path):
        # 归一化、分bin
        adata = adata[:, adata.var['gene_symbol'].isin(self.scgpt_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        try:
            sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor='cell_ranger', subset=True)
        except:
            sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor='seurat', subset=True)
        data = adata.X.toarray() if issparse(adata.X) else adata.X
        binned_rows = []
        for row in data:
            non_zero_ids = row.nonzero()
            non_zero_row = row[non_zero_ids]
            bins = np.quantile(non_zero_row, np.linspace(0, 1, 51 - 1))
            non_zero_digits = self._digitize(non_zero_row, bins)
            assert non_zero_digits.min() >= 1
            assert non_zero_digits.max() <= 51 - 1
            binned_row = np.zeros_like(row, dtype=np.int64)
            binned_row[non_zero_ids] = non_zero_digits
            binned_rows.append(binned_row)
        adata.X = csr_matrix(np.stack(binned_rows))

        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scgpt_token_dict.get(x, -1)).values

        def create_and_save_split(split_name):
            subset = adata[adata.obs['split'] == split_name].copy()
            full_expr_matrix = subset.X.toarray()
            gene_ids = [gene_tokens.tolist() for _ in range(subset.n_obs)]
            gene_exprs = full_expr_matrix.tolist()
            cell_types = subset.obs['cell_type'].tolist()

            data_dict = {
                "gene_id": gene_ids,
                "gene_expr": gene_exprs,
                "cell_type": cell_types
            }
            Dataset.from_dict(data_dict).to_parquet(f'{path}/{split_name}.parquet')

        create_and_save_split('train')
        create_and_save_split('val')
        create_and_save_split('test')

    def process_myeloid(self):
        """
        处理myeloid数据集
        """
        myeloid_dir = f'{self.dataset_dir}/myeloid'
        matrix_paths = sorted(glob.glob(f'{myeloid_dir}/raw/*_normalized_expression.csv'))
        annotation_paths = sorted(glob.glob(f'{myeloid_dir}/raw/*.h5ad'))

        # 将原始数据转换为h5ad格式
        annotation_list = []
        for annotation_path in annotation_paths:
            annotation = sc.read_h5ad(annotation_path)
            annotation_list.append(annotation.obs)
        annotation = pd.concat(annotation_list, axis=0)
        annotation.index = ["-".join(name.split("-")[:2]) for name in annotation.index]
        annotation.index = annotation.index.astype(str) + "-" + annotation['cancer_type'].astype(str)

        adata_list = []
        for matrix_path in matrix_paths:
            cancer_name = os.path.basename(matrix_path).split('_')[1]
            adata = sc.read_csv(matrix_path, dtype='float64')
            adata.X = np.expm1(adata.X)
            normalized_size = adata.X.sum(axis=1).reshape(-1, 1)
            adata.X = adata.X / normalized_size
            if not scipy.sparse.isspmatrix_csr(adata.X):
                adata.X = csr_matrix(adata.X)
            adata.obs['cancer_type'] = cancer_name
            adata.obs_names = adata.obs_names.astype(str) + "-" + adata.obs['cancer_type'].astype(str)
            adata = adata[adata.obs_names.isin(annotation.index)]
            adata_list.append(adata)
        adata = sc.concat(adata_list, join='outer', fill_value=0)
        adata.obs['cell_type'] = adata.obs_names.map(annotation.set_index(annotation.index)['cell_type'])
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        adata_path = f'{myeloid_dir}/processed/myeloid.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        adata, label_mapping = encode_labels(adata, 'cell_type')
        label_path = f'{myeloid_dir}/processed/myeloid_label_mapping.json'
        with open(label_path, 'w') as f:
            json.dump(label_mapping, f)

        # 划分训练集、验证集和测试集
        reference = ['UCEC', 'PAAD', 'THCA', 'LYM', 'cDC2', 'KIDNEY']
        query = ['MYE', 'OV-FTC', 'ESCA']
        reference_adata = adata[adata.obs['cancer_type'].isin(reference)].copy()
        query_adata = adata[adata.obs['cancer_type'].isin(query)].copy()
        query_adata.obs['split'] = 'test'
        reference_adata = split_dataset(reference_adata, 'cell_type', include_test=False)
        adata = sc.concat([reference_adata, query_adata], join='outer', fill_value=0)
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values

        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{myeloid_dir}/processed/myeloid_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{myeloid_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{myeloid_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{myeloid_dir}/processed/scgpt_dataset')

    def process_ms(self):
        """
        处理ms数据里
        """
        ms_dir = f'{self.dataset_dir}/ms'
        matrix_path = f'{ms_dir}/raw/counts'
        annotation_paths = sorted(glob.glob(f'{ms_dir}/raw/*.h5ad'))

        # 将原始数据转换为h5ad格式
        annotation_list = []
        for annotation_path in annotation_paths:
            annotation = sc.read_h5ad(annotation_path)
            annotation_list.append(annotation.obs)
        annotation = pd.concat(annotation_list, axis=0)

        adata = sc.read_10x_mtx(matrix_path)
        adata.var.columns = ['ensembl_id']
        mapping_df = mapping_to_symbol(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        adata = adata[adata.obs_names.isin(annotation.index)]
        adata.obs['cell_type'] = adata.obs_names.map(annotation.set_index(annotation.index)['celltype'])
        adata.obs['sample'] = adata.obs_names.map(
            annotation.set_index(annotation.index)['Sample Characteristic[individual]']
        )
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata_path = f'{ms_dir}/processed/ms.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        adata, label_mapping = encode_labels(adata, 'cell_type')
        label_path = f'{ms_dir}/processed/ms_label_mapping.json'
        with open(label_path, 'w') as f:
            json.dump(label_mapping, f)

        # 划分训练集、验证集和测试集
        reference_adata = adata[adata.obs['sample'].str.startswith('C')].copy()
        query_adata = adata[adata.obs['sample'].str.startswith('MS')].copy()
        query_adata.obs['split'] = 'test'
        reference_adata = split_dataset(reference_adata, 'cell_type', include_test=False)
        adata = sc.concat([reference_adata, query_adata], join='outer', fill_value=0)
        mapping_df = mapping_to_symbol(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values

        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{ms_dir}/processed/ms_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{ms_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{ms_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{ms_dir}/processed/scgpt_dataset')

    def process_pancreas(self):
        """
        处理pancreas数据集
        """
        pancreas_dir = f'{self.dataset_dir}/pancreas'
        matrix_paths = sorted(glob.glob(f'{pancreas_dir}/raw/*.csv'))
        annotation_paths = sorted(glob.glob(f'{pancreas_dir}/raw/*.h5ad'))

        # 将原始数据转换为h5ad格式
        annotation_list = []
        for annotation_path in annotation_paths:
            annotation = sc.read_h5ad(annotation_path)
            annotation_list.append(annotation.obs)
        annotation = pd.concat(annotation_list, axis=0)

        adata_list = []
        for matrix_path in matrix_paths:
            dataset_name = os.path.basename(matrix_path).split('.')[0]
            adata = sc.read_csv(matrix_path, dtype='float64')
            if not scipy.sparse.isspmatrix_csr(adata.X):
                adata.X = csr_matrix(adata.X)
            adata.obs['dataset'] = dataset_name
            adata = adata[adata.obs_names.isin(annotation.index)]
            adata_list.append(adata)
        adata = sc.concat(adata_list, join='outer', fill_value=0)
        adata.obs['cell_type'] = adata.obs_names.map(annotation.set_index(annotation.index)['Celltype'])
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        adata_path = f'{pancreas_dir}/processed/pancreas.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        unique_classes = adata.obs['cell_type'].unique()
        ordered_classes = sorted([c for c in unique_classes if c != 'MHC class II']) + ['MHC class II']
        class_to_code = {cls: i for i, cls in enumerate(ordered_classes)}
        adata.obs['cell_type'] = adata.obs['cell_type'].map(class_to_code).astype(int)
        label_mapping = {i: cls for cls, i in class_to_code.items()}
        label_path = f'{pancreas_dir}/processed/pancreas_label_mapping.json'
        with open(label_path, 'w') as f:
            json.dump(label_mapping, f)

        # 划分训练集、验证集和测试集
        reference = ['baron', 'muraro']
        query = ['xin', 'segerstolpe', 'lawlor']
        reference_adata = adata[adata.obs['dataset'].isin(reference)].copy()
        query_adata = adata[adata.obs['dataset'].isin(query)].copy()
        query_adata.obs['split'] = 'test'
        reference_adata = split_dataset(reference_adata, 'cell_type', include_test=False)
        adata = sc.concat([reference_adata, query_adata], join='outer', fill_value=0)
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values

        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{pancreas_dir}/processed/pancreas_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{pancreas_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{pancreas_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{pancreas_dir}/processed/scgpt_dataset')

    def process_macparland(self):
        """
        处理macparland数据集
        """
        macparland_dir = f'{self.dataset_dir}/macparland'
        matrix_path = f'{macparland_dir}/raw/GSE115469_Data.csv'
        annotation_path = f'{macparland_dir}/raw/GSE115469_CellClusterType.txt'

        # 将原始数据转换为h5ad格式
        adata = sc.read_csv(matrix_path, dtype='float64').T
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        annotation = pd.read_csv(annotation_path, sep='\t', index_col=0)
        adata = adata[adata.obs_names.isin(annotation.index)]
        adata.obs['cell_type'] = adata.obs_names.map(annotation.set_index(annotation.index)['CellType'])
        adata_path = f'{macparland_dir}/processed/macparland.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        adata, label_mapping = encode_labels(adata, 'cell_type')
        label_path = f'{macparland_dir}/processed/macparland_label_mapping.json'
        with open(label_path, 'w') as f:
            json.dump(label_mapping, f)

        # 划分训练集、验证集和测试集
        adata = split_dataset(adata, 'cell_type')
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{macparland_dir}/processed/macparland_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{macparland_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{macparland_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{macparland_dir}/processed/scgpt_dataset')

    def process_pbmc368k(self):
        """
        处理pbmc3&68k数据集
        """
        pbmc368k_dir = f'{self.dataset_dir}/pbmc3&68k'
        matrix_path = f'{pbmc368k_dir}/raw/PBMC_368K.h5ad'

        # 将原始数据转换为h5ad格式
        adata = sc.read_h5ad(matrix_path)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        adata.obs = adata.obs[['batch', 'cell_type']]
        adata_path = f'{pbmc368k_dir}/processed/pbmc3&68k.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        adata, label_mapping = encode_labels(adata, 'cell_type')
        label_path = f'{pbmc368k_dir}/processed/pbmc3&68k_label_mapping.json'
        with open(label_path, 'w') as f:
            json.dump(label_mapping, f)

        # 划分训练集、验证集和测试集
        adata = split_dataset(adata, 'cell_type')
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{pbmc368k_dir}/processed/pbmc3&68k_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{pbmc368k_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{pbmc368k_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{pbmc368k_dir}/processed/scgpt_dataset')


class CellDrugResponsePrediction:
    """
    细胞药物响应预测预处理器
    """

    def __init__(
            self,
            dataset_dir,
            go_former_token_dict_path,
            scbert_token_dict_path,
            gene_former_token_dict_path,
            gene_former_median_dict_path,
            scgpt_token_dict_path
    ):
        self.dataset_dir = dataset_dir
        with open(go_former_token_dict_path, 'r') as f:
            self.go_former_token_dict = json.load(f)
        with open(scbert_token_dict_path, 'r') as f:
            self.scbert_token_dict = json.load(f)
        with open(gene_former_token_dict_path, 'rb') as f:
            self.gene_former_token_dict = pickle.load(f)
        with open(gene_former_median_dict_path, 'rb') as f:
            self.gene_former_median_dict = pickle.load(f)
        with open(scgpt_token_dict_path, 'r') as f:
            self.scgpt_token_dict = json.load(f)

    def _digitize(self, x, bins, side="one"):
        assert x.ndim == 1 and bins.ndim == 1

        left_digits = np.digitize(x, bins)
        if side == "one":
            return left_digits

        right_difits = np.digitize(x, bins, right=True)

        rands = np.random.rand(len(x))  # uniform random numbers

        digits = rands * (right_difits - left_digits) + left_digits
        digits = np.ceil(digits).astype(np.int64)
        return digits

    def _encode_labels(self, adata, column):
        """
        标签编码
        """
        drug_response = adata.uns['drug_response']
        label_encoder = LabelEncoder()
        drug_response[column] = label_encoder.fit_transform(drug_response[column])
        label_mapping = {
            int(code): label
            for label, code in zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))
        }
        return adata, label_mapping

    def _split_dataset(self, adata, leave_drug=None, leave_cell=None, test_size=0.3, random_state=42):
        """
        划分训练集、验证集和测试集，允许进行药物或细胞系的留一法划分
        """
        drug_response = adata.uns['drug_response']
        if leave_drug is not None:
            pass
        elif leave_cell is not None:
            pass
        else:
            train_idx, val_test_idx = train_test_split(
                np.arange(drug_response.shape[0]),
                test_size=test_size,
                random_state=random_state
            )
            val_idx, test_idx = train_test_split(
                val_test_idx,
                test_size=0.5,
                random_state=random_state
            )
            drug_response['split'] = 'train'
            drug_response.iloc[val_idx, drug_response.columns.get_loc('split')] = 'val'
            drug_response.iloc[test_idx, drug_response.columns.get_loc('split')] = 'test'

        return adata

    def process_go_former(self, adata):
        drug_response = adata.uns['drug_response']
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.go_former_token_dict.keys())]
        adata = remove_duplicate(adata, column='ensembl_id')
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.go_former_token_dict.get(x, -1)).values
        model_id_to_idx = {name: i for i, name in enumerate(adata.obs_names)}

        def create_dict_from_split(split_name):
            subset = drug_response[drug_response['split'] == split_name].copy()

            def generator():
                for i in range(subset.shape[0]):
                    subset_row = subset.iloc[i]
                    row = adata.X.getrow(model_id_to_idx[subset_row.name])
                    data_dict = {
                        "gene_id": gene_tokens[row.indices].tolist(),
                        "gene_expr": row.data.tolist(),
                        "drug_name": subset_row['drug_name'],
                        "cell_line": subset_row['cell_line'],
                        "ln_ic50": subset_row['ln_ic50']
                    }
                    if 'cancer_type' in subset_row:
                        data_dict['cancer_type'] = subset_row['cancer_type']
                    yield data_dict

            return Dataset.from_generator(generator)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_gene_former(self, adata):
        drug_response = adata.uns['drug_response']
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.gene_former_token_dict.keys())]
        adata = remove_duplicate(adata, column='ensembl_id')
        sc.pp.normalize_total(adata, target_sum=1e4)
        factors = np.array([self.gene_former_median_dict.get(i, 1.0) for i in adata.var['ensembl_id']])
        factors = (1.0 / factors).reshape(1, -1)
        adata.X = adata.X.multiply(csr_matrix(factors))
        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.gene_former_token_dict.get(x, -1)).values
        model_id_to_idx = {name: i for i, name in enumerate(adata.obs_names)}

        def create_dict_from_split(split_name):
            subset = drug_response[drug_response['split'] == split_name].copy()

            def generator():
                for i in range(subset.shape[0]):
                    subset_row = subset.iloc[i]
                    row = adata.X.getrow(model_id_to_idx[subset_row.name])
                    sorted_idx = np.argsort(row.data)[::-1][:2048]
                    gene_indices = row.indices[sorted_idx]
                    input_id = gene_tokens[gene_indices].tolist()
                    data_dict = {
                        "input_ids": input_id,
                        "lengths": len(input_id),
                        "drug_name": subset_row['drug_name'],
                        "cell_line": subset_row['cell_line'],
                        "ln_ic50": subset_row['ln_ic50']
                    }
                    if 'cancer_type' in subset_row:
                        data_dict['cancer_type'] = subset_row['cancer_type']
                    yield data_dict

            return Dataset.from_generator(generator)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scbert(self, adata):
        drug_response = adata.uns['drug_response']
        # 归一化
        adata = adata[:, adata.var['gene_symbol'].isin(self.scbert_token_dict.keys())]
        adata = remove_duplicate(adata, column='gene_symbol')
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata, base=2)
        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scbert_token_dict.get(x, -1)).values
        model_id_to_idx = {name: i for i, name in enumerate(adata.obs_names)}

        def create_dict_from_split(split_name):
            subset = drug_response[drug_response['split'] == split_name].copy()

            def generator():
                for i in range(subset.shape[0]):
                    subset_row = subset.iloc[i]
                    row = adata.X.getrow(model_id_to_idx[subset_row.name])
                    data_dict = {
                        "gene_id": gene_tokens[row.indices].tolist(),
                        "gene_expr": row.data.tolist(),
                        "drug_name": subset_row['drug_name'],
                        "cell_line": subset_row['cell_line'],
                        "ln_ic50": subset_row['ln_ic50']
                    }
                    if 'cancer_type' in subset_row:
                        data_dict['cancer_type'] = subset_row['cancer_type']
                    yield data_dict

            return Dataset.from_generator(generator)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scgpt(self, adata, path):
        drug_response = adata.uns['drug_response']
        # 归一化、分bin
        adata = adata[:, adata.var['gene_symbol'].isin(self.scgpt_token_dict.keys())]
        adata = remove_duplicate(adata, column='gene_symbol')
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        try:
            sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor='cell_ranger', subset=True)
        except:
            sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor='seurat', subset=True)
        data = adata.X.toarray() if issparse(adata.X) else adata.X
        binned_rows = []
        for row in data:
            non_zero_ids = row.nonzero()
            non_zero_row = row[non_zero_ids]
            bins = np.quantile(non_zero_row, np.linspace(0, 1, 51 - 1))
            non_zero_digits = self._digitize(non_zero_row, bins)
            assert non_zero_digits.min() >= 1
            assert non_zero_digits.max() <= 51 - 1
            binned_row = np.zeros_like(row, dtype=np.int64)
            binned_row[non_zero_ids] = non_zero_digits
            binned_rows.append(binned_row)
        adata.X = csr_matrix(np.stack(binned_rows))

        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scgpt_token_dict.get(x, -1)).values
        model_id_to_idx = {name: i for i, name in enumerate(adata.obs_names)}

        def create_and_save_split(split_name):
            subset = drug_response[drug_response['split'] == split_name].copy()
            x = adata.X.toarray()

            def generator():
                for i in range(subset.shape[0]):
                    subset_row = subset.iloc[i]
                    data_dict = {
                        "gene_id": gene_tokens.tolist(),
                        "gene_expr": x[model_id_to_idx[subset_row.name]].tolist(),
                        "drug_name": subset_row['drug_name'],
                        "cell_line": subset_row['cell_line'],
                        "ln_ic50": subset_row['ln_ic50']
                    }
                    if 'cancer_type' in subset_row:
                        data_dict['cancer_type'] = subset_row['cancer_type']
                    yield data_dict

            Dataset.from_generator(generator).to_parquet(f'{path}/{split_name}.parquet')

        create_and_save_split('train')
        create_and_save_split('val')
        create_and_save_split('test')

    def process_gdsc1(self):
        """
        处理gdsc1数据集
        """
        gdsc1_dir = f'{self.dataset_dir}/gdsc1'
        matrix_path = f'{gdsc1_dir}/raw/rnaseq_merged_rsem_expected_count_20260323.csv'
        annotation_path = f'{gdsc1_dir}/raw/GDSC1_fitted_dose_response_27Oct23.xlsx'

        # 将原始数据转换为h5ad格式
        annotation = pd.read_excel(annotation_path)
        drug_counts_conc = annotation.groupby('DRUG_NAME')['MAX_CONC'].transform('nunique')
        annotation = annotation[drug_counts_conc == 1].reset_index(drop=True)  # 去除具有多个最大浓度的药物
        annotation['EFFECTIVE'] = annotation['LN_IC50'] < np.log(annotation['MAX_CONC'])  # ic50小于最大浓度的药物视为有效
        annotation = annotation[
            ['SANGER_MODEL_ID', 'CELL_LINE_NAME', 'DRUG_NAME', 'CANCER_TYPE', 'LN_IC50', 'EFFECTIVE']
        ]
        annotation.columns = ['model_id', 'cell_line', 'drug_name', 'cancer_type', 'ln_ic50', 'effective']
        drug_df = sorted(list(annotation['drug_name'].unique()))
        drug_df = mapping_drug_to_smiles(drug_df)
        annotation = pd.merge(annotation, drug_df, on='drug_name', how='left')
        annotation = annotation.dropna(subset=['drug_smiles']).reset_index(drop=True)  # 去除没有smiles的药物
        name_counts_per_smiles = annotation.groupby('drug_smiles')['drug_name'].transform('nunique')
        annotation = annotation[name_counts_per_smiles == 1].reset_index(drop=True)  # 去除映射到同一smiles的药物

        adata_df = pd.read_csv(matrix_path, header=[0, 1, 2], index_col=[0, 1, 2]).T
        adata = sc.AnnData(adata_df.values)
        adata.X = np.nan_to_num(adata.X, nan=0)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.obs_names = adata_df.index.get_level_values('model_id')
        adata.var_names = adata_df.columns.get_level_values('gene_symbol')
        adata.var.index.name = None
        adata.var['ensembl_id'] = adata_df.columns.get_level_values('ensembl_gene_id')
        adata.var['gene_symbol'] = adata.var_names
        model_id = sorted(set(adata.obs_names) & set(annotation['model_id']))  # 保留有测序数据和注释的细胞系
        adata = adata[adata.obs_names.isin(model_id)]
        annotation = annotation[annotation['model_id'].isin(model_id)]
        adata.uns['drug_response'] = annotation.set_index('model_id')
        adata_path = f'{gdsc1_dir}/processed/gdsc1.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        adata, drug_label_mapping = self._encode_labels(adata, 'drug_name')
        adata, cell_label_mapping = self._encode_labels(adata, 'cell_line')
        adata, cancer_label_mapping = self._encode_labels(adata, 'cancer_type')
        drug_label_path = f'{gdsc1_dir}/processed/drug_label_mapping.json'
        cell_label_path = f'{gdsc1_dir}/processed/cell_label_mapping.json'
        cancer_label_path = f'{gdsc1_dir}/processed/cancer_label_mapping.json'
        with open(drug_label_path, 'w') as f:
            json.dump(drug_label_mapping, f)
        with open(cell_label_path, 'w') as f:
            json.dump(cell_label_mapping, f)
        with open(cancer_label_path, 'w') as f:
            json.dump(cancer_label_mapping, f)

        # 划分训练集、验证集和测试集
        adata = self._split_dataset(adata)
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{gdsc1_dir}/processed/gdsc1_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{gdsc1_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{gdsc1_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{gdsc1_dir}/processed/scgpt_dataset')

    def process_gdsc2(self):
        """
        处理gdsc2数据集
        """
        gdsc2_dir = f'{self.dataset_dir}/gdsc2'
        matrix_path = f'{gdsc2_dir}/raw/rnaseq_merged_rsem_expected_count_20260323.csv'
        annotation_path = f'{gdsc2_dir}/raw/GDSC2_fitted_dose_response_27Oct23.xlsx'

        # 将原始数据转换为h5ad格式
        annotation = pd.read_excel(annotation_path)
        drug_counts_conc = annotation.groupby('DRUG_NAME')['MAX_CONC'].transform('nunique')
        annotation = annotation[drug_counts_conc == 1].reset_index(drop=True)  # 去除具有多个最大浓度的药物
        annotation['EFFECTIVE'] = annotation['LN_IC50'] < np.log(annotation['MAX_CONC'])  # ic50小于最大浓度的药物视为有效
        annotation = annotation[
            ['SANGER_MODEL_ID', 'CELL_LINE_NAME', 'DRUG_NAME', 'CANCER_TYPE', 'LN_IC50', 'EFFECTIVE']
        ]
        annotation.columns = ['model_id', 'cell_line', 'drug_name', 'cancer_type', 'ln_ic50', 'effective']
        drug_df = sorted(list(annotation['drug_name'].unique()))
        drug_df = mapping_drug_to_smiles(drug_df)
        annotation = pd.merge(annotation, drug_df, on='drug_name', how='left')
        annotation = annotation.dropna(subset=['drug_smiles']).reset_index(drop=True)  # 去除没有smiles的药物
        name_counts_per_smiles = annotation.groupby('drug_smiles')['drug_name'].transform('nunique')
        annotation = annotation[name_counts_per_smiles == 1].reset_index(drop=True)  # 去除映射到同一smiles的药物

        adata_df = pd.read_csv(matrix_path, header=[0, 1, 2], index_col=[0, 1, 2]).T
        adata = sc.AnnData(adata_df.values)
        adata.X = np.nan_to_num(adata.X, nan=0)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.obs_names = adata_df.index.get_level_values('model_id')
        adata.var_names = adata_df.columns.get_level_values('gene_symbol')
        adata.var.index.name = None
        adata.var['ensembl_id'] = adata_df.columns.get_level_values('ensembl_gene_id')
        adata.var['gene_symbol'] = adata.var_names
        model_id = sorted(set(adata.obs_names) & set(annotation['model_id']))  # 保留有测序数据和注释的细胞系
        adata = adata[adata.obs_names.isin(model_id)]
        annotation = annotation[annotation['model_id'].isin(model_id)]
        adata.uns['drug_response'] = annotation.set_index('model_id')
        adata_path = f'{gdsc2_dir}/processed/gdsc2.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        adata, drug_label_mapping = self._encode_labels(adata, 'drug_name')
        adata, cell_label_mapping = self._encode_labels(adata, 'cell_line')
        adata, cancer_label_mapping = self._encode_labels(adata, 'cancer_type')
        drug_label_path = f'{gdsc2_dir}/processed/drug_label_mapping.json'
        cell_label_path = f'{gdsc2_dir}/processed/cell_label_mapping.json'
        cancer_label_path = f'{gdsc2_dir}/processed/cancer_label_mapping.json'
        with open(drug_label_path, 'w') as f:
            json.dump(drug_label_mapping, f)
        with open(cell_label_path, 'w') as f:
            json.dump(cell_label_mapping, f)
        with open(cancer_label_path, 'w') as f:
            json.dump(cancer_label_mapping, f)

        # 划分训练集、验证集和测试集
        adata = self._split_dataset(adata)
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{gdsc2_dir}/processed/gdsc2_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{gdsc2_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{gdsc2_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{gdsc2_dir}/processed/scgpt_dataset')

    def process_ccle(self):
        """
        处理ccle数据集
        """
        ccle_dir = f'{self.dataset_dir}/ccle'
        matrix_path = f'{ccle_dir}/raw/OmicsExpressionExpectedCountHumanProteinCodingGenes.csv'
        annotation_path = f'{ccle_dir}/raw/CCLE_NP24.2009_Drug_data_2015.02.24.csv'
        model_path = f'{ccle_dir}/raw/Model.csv'

        # 将原始数据转换为h5ad格式
        annotation = pd.read_csv(annotation_path)
        model = pd.read_csv(model_path)
        model = model[model['CCLEName'].isin(annotation['CCLE Cell Line Name'])]
        annotation['Model ID'] = annotation['CCLE Cell Line Name'].map(model.set_index('CCLEName')['ModelID'])
        annotation = annotation.dropna(subset=['Model ID']).reset_index(drop=True)  # 去除没有MODEL ID的行
        annotation['Effective'] = annotation['IC50 (uM)'] < 8  # ic50小于最大浓度（CCLE中为8）的药物视为有效
        annotation['IC50 (uM)'] = np.log(annotation['IC50 (uM)'])
        annotation = annotation[
            ['Model ID', 'Primary Cell Line Name', 'Compound', 'IC50 (uM)', 'Effective']
        ]
        annotation.columns = ['model_id', 'cell_line', 'drug_name', 'ln_ic50', 'effective']
        drug_df = sorted(list(annotation['drug_name'].unique()))
        drug_df = mapping_drug_to_smiles(drug_df)
        annotation = pd.merge(annotation, drug_df, on='drug_name', how='left')
        annotation = annotation.dropna(subset=['drug_smiles']).reset_index(drop=True)  # 去除没有smiles的药物
        name_counts_per_smiles = annotation.groupby('drug_smiles')['drug_name'].transform('nunique')
        annotation = annotation[name_counts_per_smiles == 1].reset_index(drop=True)  # 去除映射到同一smiles的药物

        adata_df = pd.read_csv(matrix_path, index_col=[0, 1, 2, 3, 4, 5])
        adata = sc.AnnData(adata_df.values)
        adata.X = np.nan_to_num(adata.X, nan=0)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.obs_names = adata_df.index.get_level_values('ModelID')
        adata.var_names = adata_df.columns
        adata.var_names = adata.var_names.str.replace(r'\s+\(\d+\)', '', regex=True)
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        model_id = sorted(set(adata.obs_names) & set(annotation['model_id']))  # 保留有测序数据和注释的细胞系
        adata = adata[adata.obs_names.isin(model_id)]
        annotation = annotation[annotation['model_id'].isin(model_id)]
        adata.uns['drug_response'] = annotation.set_index('model_id')
        adata_path = f'{ccle_dir}/processed/ccle.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 标签编码
        adata, drug_label_mapping = self._encode_labels(adata, 'drug_name')
        adata, cell_label_mapping = self._encode_labels(adata, 'cell_line')
        drug_label_path = f'{ccle_dir}/processed/drug_label_mapping.json'
        cell_label_path = f'{ccle_dir}/processed/cell_label_mapping.json'
        with open(drug_label_path, 'w') as f:
            json.dump(drug_label_mapping, f)
        with open(cell_label_path, 'w') as f:
            json.dump(cell_label_mapping, f)

        # 划分训练集、验证集和测试集
        adata = self._split_dataset(adata)
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{ccle_dir}/processed/ccle_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{ccle_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{ccle_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, f'{ccle_dir}/processed/scgpt_dataset')


class GeneImputationAnnotationProcessor:
    """
    细胞类型注释预处理器
    """

    def __init__(
            self,
            dataset_dir,
            go_former_token_dict_path,
            scbert_token_dict_path,
            gene_former_token_dict_path,
            gene_former_median_dict_path,
            scgpt_token_dict_path
    ):
        self.dataset_dir = dataset_dir
        with open(go_former_token_dict_path, 'r') as f:
            self.go_former_token_dict = json.load(f)
        with open(scbert_token_dict_path, 'r') as f:
            self.scbert_token_dict = json.load(f)
        with open(gene_former_token_dict_path, 'rb') as f:
            self.gene_former_token_dict = pickle.load(f)
        with open(gene_former_median_dict_path, 'rb') as f:
            self.gene_former_median_dict = pickle.load(f)
        with open(scgpt_token_dict_path, 'r') as f:
            self.scgpt_token_dict = json.load(f)

        go_former_set = set(self.go_former_token_dict.keys())
        scbert_set = set(mapping_to_ensembl(self.scbert_token_dict.keys())['ensembl_id'])
        gene_former_set = set(self.gene_former_token_dict.keys())
        scgpt_set = set(mapping_to_ensembl(self.scgpt_token_dict.keys())['ensembl_id'])
        self.common_genes = go_former_set & scbert_set & gene_former_set & scgpt_set

    def _mask_genes(self, adata, mask_prob=0.1, random_state=42):
        """
        随机掩码，服从伯努利分布
        """
        np.random.seed(random_state)
        # 对共有基因进行掩码
        x_masked = adata.X.copy()
        indices = x_masked.indices
        is_common = adata.var['ensembl_id'].isin(self.common_genes).values
        maskable_pos = np.where(is_common[indices])[0]
        mask = maskable_pos[np.random.rand(len(maskable_pos)) < mask_prob]
        # 构造掩码指示矩阵
        rows = np.repeat(np.arange(x_masked.shape[0]), np.diff(x_masked.indptr))
        mask_rows = rows[mask]
        mask_cols = indices[mask]
        mask_indicators = csr_matrix(
            (np.ones(len(mask), dtype=np.bool),
             (mask_rows, mask_cols)),
            shape=x_masked.shape
        )
        x_masked.data[mask] = 0
        x_masked.eliminate_zeros()

        adata.layers['raw_counts'] = adata.X.copy()
        adata.layers['mask_counts'] = x_masked
        adata.layers['mask_indicators'] = mask_indicators

        return adata

    def process_go_former(self, adata):
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.go_former_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4, layer='raw_counts')
        sc.pp.log1p(adata, layer='raw_counts')
        sc.pp.normalize_total(adata, target_sum=1e4, layer='mask_counts')
        sc.pp.log1p(adata, layer='mask_counts')
        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.go_former_token_dict.get(x, -1)).values

        def create_dict_from_split(split_name):
            gene_ids = []
            gene_exprs = []
            gt_ids = []
            gt_exprs = []

            subset = adata[adata.obs['split'] == split_name].copy()
            raw_counts = subset.layers['raw_counts']
            mask_counts = subset.layers['mask_counts']
            mask_indicators = subset.layers['mask_indicators']

            for i in range(subset.n_obs):
                mask_row = mask_counts.getrow(i)
                gene_id = gene_tokens[mask_row.indices].tolist()
                gene_expr = mask_row.data.tolist()

                indicator_row = mask_indicators.getrow(i).indices
                raw_row = raw_counts.getrow(i)[:, indicator_row]
                gt_id = gene_tokens[indicator_row].tolist()
                gt_expr = raw_row.data.tolist()

                gene_ids.append(gene_id)
                gene_exprs.append(gene_expr)
                gt_ids.append(gt_id)
                gt_exprs.append(gt_expr)

            data_dict = {
                "gene_id": gene_ids,
                "gene_expr": gene_exprs,
                "gt_id": gt_ids,
                "gt_expr": gt_exprs
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_gene_former(self, adata):
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.gene_former_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4, layer='mask_counts')
        sc.pp.normalize_total(adata, target_sum=1e4, layer='raw_counts')
        sc.pp.log1p(adata, layer='raw_counts')
        factors = np.array([self.gene_former_median_dict.get(i, 1.0) for i in adata.var['ensembl_id']])
        factors = (1.0 / factors).reshape(1, -1)
        adata.layers['mask_counts'] = adata.layers['mask_counts'].multiply(csr_matrix(factors))
        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.gene_former_token_dict.get(x, -1)).values

        def create_dict_from_split(split_name):
            input_ids = []
            lengths = []
            gt_ids = []
            gt_exprs = []

            subset = adata[adata.obs['split'] == split_name].copy()
            raw_counts = subset.layers['raw_counts']
            mask_counts = subset.layers['mask_counts']
            mask_indicators = subset.layers['mask_indicators']

            for i in range(subset.n_obs):
                mask_row = mask_counts.getrow(i)
                sorted_idx = np.argsort(mask_row.data)[::-1][:2048]
                gene_indices = mask_row.indices[sorted_idx]
                input_id = gene_tokens[gene_indices].tolist()
                length = len(input_id)

                indicator_row = mask_indicators.getrow(i).indices
                raw_row = raw_counts.getrow(i)[:, indicator_row]
                gt_id = indicator_row.tolist()
                gt_expr = raw_row.data.tolist()

                input_ids.append(input_id)
                lengths.append(length)
                gt_ids.append(gt_id)
                gt_exprs.append(gt_expr)

            data_dict = {
                "input_ids": input_ids,
                "length": lengths,
                "gt_id": gt_ids,
                "gt_expr": gt_exprs
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scbert(self, adata):
        # 归一化
        adata = adata[:, adata.var['gene_symbol'].isin(self.scbert_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4, layer='raw_counts')
        sc.pp.log1p(adata, layer='raw_counts')
        sc.pp.normalize_total(adata, target_sum=1e4, layer='mask_counts')
        sc.pp.log1p(adata, layer='mask_counts')
        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scbert_token_dict.get(x, -1)).values

        def create_dict_from_split(split_name):
            gene_ids = []
            gene_exprs = []
            gt_ids = []
            gt_exprs = []

            subset = adata[adata.obs['split'] == split_name].copy()
            raw_counts = subset.layers['raw_counts']
            mask_counts = subset.layers['mask_counts']
            mask_indicators = subset.layers['mask_indicators']

            for i in range(subset.n_obs):
                mask_row = mask_counts.getrow(i)
                gene_id = gene_tokens[mask_row.indices].tolist()
                gene_expr = mask_row.data.tolist()

                indicator_row = mask_indicators.getrow(i).indices
                raw_row = raw_counts.getrow(i)[:, indicator_row]
                gt_id = gene_tokens[indicator_row].tolist()
                gt_expr = raw_row.data.tolist()

                gene_ids.append(gene_id)
                gene_exprs.append(gene_expr)
                gt_ids.append(gt_id)
                gt_exprs.append(gt_expr)

            data_dict = {
                "gene_id": gene_ids,
                "gene_expr": gene_exprs,
                "gt_id": gt_ids,
                "gt_expr": gt_exprs
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scgpt(self, adata, path):
        # 归一化
        adata = adata[:, adata.var['gene_symbol'].isin(self.scgpt_token_dict.keys())]
        sc.pp.normalize_total(adata, target_sum=1e4, layer='raw_counts')
        sc.pp.log1p(adata, layer='raw_counts')
        sc.pp.normalize_total(adata, target_sum=1e4, layer='mask_counts')
        sc.pp.log1p(adata, layer='mask_counts')
        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scgpt_token_dict.get(x, -1)).values

        def create_and_save_split(split_name):
            gene_ids = []
            gene_exprs = []
            gt_ids = []
            gt_exprs = []

            subset = adata[adata.obs['split'] == split_name].copy()
            raw_counts = subset.layers['raw_counts']
            mask_counts = subset.layers['mask_counts']
            mask_indicators = subset.layers['mask_indicators']

            for i in range(subset.n_obs):
                mask_row = mask_counts.getrow(i)
                gene_id = gene_tokens[mask_row.indices].tolist()
                gene_expr = mask_row.data.tolist()

                indicator_row = mask_indicators.getrow(i).indices
                raw_row = raw_counts.getrow(i)[:, indicator_row]
                gt_id = gene_tokens[indicator_row].tolist()
                gt_expr = raw_row.data.tolist()

                gene_ids.append(gene_id)
                gene_exprs.append(gene_expr)
                gt_ids.append(gt_id)
                gt_exprs.append(gt_expr)

            data_dict = {
                "gene_id": gene_ids,
                "gene_expr": gene_exprs,
                "gt_id": gt_ids,
                "gt_expr": gt_exprs
            }
            Dataset.from_dict(data_dict).to_parquet(f'{path}/{split_name}.parquet')

        create_and_save_split('train')
        create_and_save_split('val')
        create_and_save_split('test')

    def process_melanoma(self, mask_prob=0.1):
        """
        处理melanoma数据集
        """
        melanoma_dir = f'{self.dataset_dir}/melanoma'
        matrix_path = f'{melanoma_dir}/raw/dropseqHumanDge.txt'

        # 将原始数据转换为h5ad格式
        adata = sc.read_csv(matrix_path, delimiter=' ', dtype='float64').T
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        adata = adata[:, adata.var['ensembl_id'].isin(self.common_genes)]
        adata = self._mask_genes(adata, mask_prob=mask_prob)

        adata_path = f'{melanoma_dir}/processed/melanoma_{mask_prob}.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 划分训练集、验证集和测试集
        adata = split_dataset(adata)
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{melanoma_dir}/processed/melanoma_{mask_prob}_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{melanoma_dir}/processed/scbert_{mask_prob}_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{melanoma_dir}/processed/gene_former_{mask_prob}_dataset')
        self.process_scgpt(adata, f'{melanoma_dir}/processed/scgpt_{mask_prob}_dataset')

    def process_manno(self, mask_prob=0.1):
        """
        处理manno数据集
        """
        manno_dir = f'{self.dataset_dir}/manno'
        matrix_path = f'{manno_dir}/raw/GSE76381_EmbryoMoleculeCounts.cef.txt'

        # 将原始数据转换为h5ad格式
        adata = sc.read_csv(matrix_path, delimiter='\t', dtype='float64').T
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        mapping_df = mapping_to_ensembl(adata.var_names.tolist())
        for col in mapping_df:
            adata.var[col] = mapping_df[col].values
        adata = adata[:, adata.var['ensembl_id'].isin(self.common_genes)]
        adata = self._mask_genes(adata, mask_prob=mask_prob)

        adata_path = f'{manno_dir}/processed/manno_{mask_prob}.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 划分训练集、验证集和测试集
        adata = split_dataset(adata)
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{manno_dir}/processed/manno_{mask_prob}_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{manno_dir}/processed/scbert_{mask_prob}_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{manno_dir}/processed/gene_former_{mask_prob}_dataset')
        self.process_scgpt(adata, f'{manno_dir}/processed/scgpt_{mask_prob}_dataset')

    def process_pbmc5k(self, mask_prob=0.1):
        """
        处理pbmc5k数据集
        """
        pbmc5k_dir = f'{self.dataset_dir}/pbmc5k'
        matrix_path = f'{pbmc5k_dir}/raw/5k_pbmc_protein_v3_filtered_feature_bc_matrix.h5'

        # 将原始数据转换为h5ad格式
        adata = sc.read_10x_h5(matrix_path)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.var = adata.var[['gene_ids']]
        adata.var.columns = ['ensembl_id']
        adata.var['gene_symbol'] = adata.var_names
        adata = adata[:, adata.var['ensembl_id'].isin(self.common_genes)]
        adata = self._mask_genes(adata, mask_prob=mask_prob)

        adata_path = f'{pbmc5k_dir}/processed/pbmc5k_{mask_prob}.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)

        # 划分训练集、验证集和测试集
        adata = split_dataset(adata)
        dataset = self.process_go_former(adata)
        dataset.save_to_disk(f'{pbmc5k_dir}/processed/pbmc5k_{mask_prob}_dataset')
        scbert_dataset = self.process_scbert(adata)
        scbert_dataset.save_to_disk(f'{pbmc5k_dir}/processed/scbert_{mask_prob}_dataset')
        gene_former_dataset = self.process_gene_former(adata)
        gene_former_dataset.save_to_disk(f'{pbmc5k_dir}/processed/gene_former_{mask_prob}_dataset')
        self.process_scgpt(adata, f'{pbmc5k_dir}/processed/scgpt_{mask_prob}_dataset')


class GenePerturbationProcessor:
    """
    基因扰动预处理器
    """

    def __init__(
            self,
            dataset_dir,
            go_former_token_dict_path,
            scbert_token_dict_path,
            gene_former_token_dict_path,
            gene_former_median_dict_path,
            scgpt_token_dict_path
    ):
        self.dataset_dir = dataset_dir
        with open(go_former_token_dict_path, 'r') as f:
            self.go_former_token_dict = json.load(f)
        with open(scbert_token_dict_path, 'r') as f:
            self.scbert_token_dict = json.load(f)
        with open(gene_former_token_dict_path, 'rb') as f:
            self.gene_former_token_dict = pickle.load(f)
        with open(gene_former_median_dict_path, 'rb') as f:
            self.gene_former_median_dict = pickle.load(f)
        with open(scgpt_token_dict_path, 'r') as f:
            self.scgpt_token_dict = json.load(f)

        go_former_set = set(self.go_former_token_dict.keys())
        scbert_set = set(mapping_to_ensembl(self.scbert_token_dict.keys())['ensembl_id'])
        gene_former_set = set(self.gene_former_token_dict.keys())
        scgpt_set = set(mapping_to_ensembl(self.scgpt_token_dict.keys())['ensembl_id'])
        self.common_genes = go_former_set & scbert_set & gene_former_set & scgpt_set

    def _calculate_de_genes(self, adata, groupby, reference):
        # 计算差异表达基因，参考组为control
        pert_genes_map = {}
        sc.tl.rank_genes_groups(adata, groupby=groupby, reference=reference, rankby_abs=True, layer='normalized')
        de_genes = pd.DataFrame(adata.uns['rank_genes_groups']['names'])
        for group in de_genes.columns:
            pert_genes_map[group] = de_genes[group].tolist()
        adata.uns.pop('rank_genes_groups')

        # 执行基因质控、取top k差异基因
        top_non_dropout_de_20 = {}
        top_non_zero_de_20 = {}
        top_de_20 = {}
        perturbation_means = adata.to_df(layer='normalized').groupby(adata.obs[groupby]).mean()
        ctrl_zero = perturbation_means.loc[reference].values == 0
        for pert in tqdm.tqdm(pert_genes_map.keys(), desc="Calculating DE Genes"):
            # 过滤在control中表达不为0，但在pert中表达为0的基因（non_dropout）
            pert_mean = perturbation_means.loc[pert]
            pert_nonzero = pert_mean.values != 0
            pert_zero = pert_mean.values == 0
            true_zero = ctrl_zero & pert_zero
            non_dropout = pert_nonzero | true_zero
            # 取top k差异基因
            non_dropout_genes = perturbation_means.columns[non_dropout].tolist()
            non_zero_genes = perturbation_means.columns[pert_nonzero].tolist()
            rank_genes = pert_genes_map[pert]
            non_dropout_20 = [gene for gene in rank_genes if gene in non_dropout_genes][:20]
            non_zero_20 = [gene for gene in rank_genes if gene in non_zero_genes][:20]
            de_20 = rank_genes[:20]
            top_non_dropout_de_20[pert] = non_dropout_20
            top_non_zero_de_20[pert] = non_zero_20
            top_de_20[pert] = de_20
        adata.uns['top_non_dropout_de_20'] = top_non_dropout_de_20
        adata.uns['top_non_zero_de_20'] = top_non_zero_de_20
        adata.uns['top_de_20'] = top_de_20

        return adata

    def _generate_split_adata(self, adata, num_sample=1, random_state=42):
        # 按照基因划分为训练集、验证集和测试集
        pert_list = sorted(adata.obs['condition'].unique().tolist())
        pert_train_val, pert_test, test_groups = self._split_dataset(pert_list, random_state=random_state)
        pert_train, pert_val, val_groups = self._split_dataset(
            pert_train_val, test_gene_set_size=0.1, combo_seen2_size=0.1, random_state=random_state
        )
        pert_train.append('control')
        adata.obs['split'] = 'train'
        adata.obs.loc[adata.obs['condition'].isin(pert_val), 'split'] = 'val'
        adata.obs.loc[adata.obs['condition'].isin(pert_test), 'split'] = 'test'
        split_info = {
            'pert_train': pert_train,
            'pert_val': pert_val,
            'pert_test': pert_test,
            'val_groups': val_groups,
            'test_groups': test_groups
        }

        # 为每个样本分配对应的对照样本
        len_ctrl_adata = adata[adata.obs['condition'] == 'control'].n_obs
        ctrl_samples = [-1] * adata.n_obs
        condition = adata.obs['condition'].tolist()
        for i in range(adata.n_obs):
            if condition[i] == 'control':
                ctrl_samples[i] = -1
            else:
                ctrl_samples[i] = np.random.randint(0, len_ctrl_adata, num_sample).tolist()
        adata.obs['ctrl_samples'] = ctrl_samples

        return adata, split_info

    def _split_dataset(self, pert_list, test_gene_set_size=0.25, combo_seen2_size=0.25, random_state=42):
        # 获取所有基因列表
        gene_list = set()
        for pert in pert_list:
            gene_list.update([gene for gene in pert.split('_') if gene != 'control'])
        gene_list = sorted(list(gene_list))

        # 拆分训练基因和测试基因
        np.random.seed(random_state)
        test_genes = np.random.choice(
            gene_list, int(len(gene_list) * test_gene_set_size), replace=False
        )
        train_genes = np.setdiff1d(gene_list, test_genes)
        pert_train = []
        pert_test = []

        # 获取训练集和测试集
        def get_perts_of_genes(genes):
            single_perts = [pert for pert in pert_list if '_' not in pert and pert != 'control']
            combo_perts = [pert for pert in pert_list if '_' in pert]
            single_perts = [pert for pert in single_perts if any(gene in pert.split('_') for gene in genes)]
            combo_perts = [pert for pert in combo_perts if any(gene in pert.split('_') for gene in genes)]
            return sorted(single_perts), sorted(combo_perts)

        pert_train_single, pert_train_combo = get_perts_of_genes(train_genes)
        pert_test_single, pert_test_combo = get_perts_of_genes(test_genes)
        pert_train.extend(pert_train_single)  # 1/1 seen
        pert_test.extend(pert_test_single)  # 0/1 seen
        pert_combo_seen2 = [pert for pert in pert_train_combo if all(gene in train_genes for gene in pert.split('_'))]
        pert_combo_seen1 = np.setdiff1d(pert_train_combo, pert_combo_seen2).tolist()
        pert_test.extend(pert_combo_seen1)  # 1/2 seen
        pert_combo_seen2_test = np.random.choice(
            pert_combo_seen2, int(len(pert_combo_seen2) * combo_seen2_size), replace=False
        ).tolist()
        pert_combo_seen2_train = np.setdiff1d(pert_combo_seen2, pert_combo_seen2_test).tolist()
        pert_train.extend(pert_combo_seen2_train)  # 2/2 seen train
        pert_test.extend(pert_combo_seen2_test)  # 2/2 seen test
        pert_combo_seen0 = np.setdiff1d(pert_test_combo, pert_combo_seen1).tolist()
        pert_test.extend(pert_combo_seen0)  # 0/2 seen
        test_groups = {
            'unseen_single': pert_test_single,
            'combo_seen0': pert_combo_seen0,
            'combo_seen1': pert_combo_seen1,
            'combo_seen2': pert_combo_seen2_test
        }

        return pert_train, pert_test, test_groups

    def process_go_former(self, adata, ctrl_adata, split_info):
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.go_former_token_dict.keys())]
        ctrl_adata = ctrl_adata[:, ctrl_adata.var['ensembl_id'].isin(self.go_former_token_dict.keys())]
        ctrl_expression = ctrl_adata.layers['normalized']

        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.go_former_token_dict.get(x, -1)).values
        symbol2tokens = {symbol: gene_tokens[idx] for idx, symbol in enumerate(adata.var['gene_symbol'])}

        def create_dict_from_split(split_name):
            src_gene_ids = []
            src_gene_exprs = []
            pert_gene_ids = []
            tgt_gene_ids = []
            tgt_gene_exprs = []
            pert_list = split_info['pert_' + split_name]
            for pert in pert_list:
                pert_adata = adata[adata.obs['condition'] == pert].copy()
                pert_expression = pert_adata.layers['normalized']
                pert_gene_id = [symbol2tokens[gene] for gene in pert.split('_') if gene != 'control']
                if pert == 'control':
                    for i in range(pert_adata.n_obs):
                        pert_row = pert_expression.getrow(i)
                        gene_id = gene_tokens[pert_row.indices].tolist()
                        gene_expr = pert_row.data.tolist()
                        src_gene_ids.append(gene_id)
                        src_gene_exprs.append(gene_expr)
                        pert_gene_ids.append(pert_gene_id)
                        tgt_gene_ids.append(gene_id)
                        tgt_gene_exprs.append(gene_expr)
                else:
                    for i in range(pert_adata.n_obs):
                        pert_row = pert_expression.getrow(i)
                        tgt_gene_id = gene_tokens[pert_row.indices].tolist()
                        tgt_gene_expr = pert_row.data.tolist()
                        src_sample_id = pert_adata.obs['ctrl_samples'][i]
                        ctrl_matrix = ctrl_expression[src_sample_id, :]
                        for j in range(ctrl_matrix.shape[0]):
                            ctrl_row = ctrl_matrix.getrow(j)
                            src_gene_id = gene_tokens[ctrl_row.indices].tolist()
                            src_gene_expr = ctrl_row.data.tolist()
                            src_gene_ids.append(src_gene_id)
                            src_gene_exprs.append(src_gene_expr)
                            pert_gene_ids.append(pert_gene_id)
                            tgt_gene_ids.append(tgt_gene_id)
                            tgt_gene_exprs.append(tgt_gene_expr)

            data_dict = {
                "src_gene_id": src_gene_ids,
                "src_gene_expr": src_gene_exprs,
                "pert_gene_id": pert_gene_ids,
                "tgt_gene_id": tgt_gene_ids,
                "tgt_gene_expr": tgt_gene_exprs
            }

            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_gene_former(self, adata, ctrl_adata, split_info):
        # 归一化
        adata = adata[:, adata.var['ensembl_id'].isin(self.gene_former_token_dict.keys())]
        ctrl_adata = ctrl_adata[:, ctrl_adata.var['ensembl_id'].isin(self.gene_former_token_dict.keys())]
        sc.pp.normalize_total(ctrl_adata, target_sum=1e4)
        factors = np.array([self.gene_former_median_dict.get(i, 1.0) for i in ctrl_adata.var['ensembl_id']])
        factors = (1.0 / factors).reshape(1, -1)
        ctrl_adata.X = ctrl_adata.X.multiply(csr_matrix(factors))

        # 转换成apache array
        gene_tokens = adata.var['ensembl_id'].map(lambda x: self.gene_former_token_dict.get(x, -1)).values
        symbol2tokens = {symbol: gene_tokens[idx] for idx, symbol in enumerate(adata.var['gene_symbol'])}

        def create_dict_from_split(split_name):
            input_ids = []
            lengths = []
            pert_ids = []
            tgt_ids = []
            tgt_exprs = []
            pert_list = split_info['pert_' + split_name]
            for pert in pert_list:
                pert_adata = adata[adata.obs['condition'] == pert].copy()
                pert_expression = pert_adata.layers['normalized']
                pert_id = [symbol2tokens[gene] for gene in pert.split('_') if gene != 'control']
                if pert == 'control':
                    sc.pp.normalize_total(pert_adata, target_sum=1e4)
                    factors = np.array([self.gene_former_median_dict.get(i, 1.0) for i in pert_adata.var['ensembl_id']])
                    factors = (1.0 / factors).reshape(1, -1)
                    pert_adata.X = pert_adata.X.multiply(csr_matrix(factors))
                    for i in range(pert_adata.n_obs):
                        row = pert_adata.X.getrow(i)
                        sorted_idx = np.argsort(row.data)[::-1][:2048]
                        gene_indices = row.indices[sorted_idx]
                        input_id = gene_tokens[gene_indices].tolist()
                        length = len(input_id)
                        pert_row = pert_expression.getrow(i)
                        tgt_id = pert_row.indices.tolist()
                        tgt_expr = pert_row.data.tolist()
                        input_ids.append(input_id)
                        lengths.append(length)
                        pert_ids.append(pert_id)
                        tgt_ids.append(tgt_id)
                        tgt_exprs.append(tgt_expr)
                else:
                    for i in range(pert_adata.n_obs):
                        pert_row = pert_expression.getrow(i)
                        tgt_id = pert_row.indices.tolist()
                        tgt_expr = pert_row.data.tolist()
                        src_sample_id = pert_adata.obs['ctrl_samples'][i]
                        ctrl_matrix = ctrl_adata.X[src_sample_id, :]
                        for j in range(ctrl_matrix.shape[0]):
                            ctrl_row = ctrl_matrix.getrow(j)
                            sorted_idx = np.argsort(ctrl_row.data)[::-1][:2048]
                            gene_indices = ctrl_row.indices[sorted_idx]
                            input_id = gene_tokens[gene_indices].tolist()
                            length = len(input_id)
                            input_ids.append(input_id)
                            lengths.append(length)
                            pert_ids.append(pert_id)
                            tgt_ids.append(tgt_id)
                            tgt_exprs.append(tgt_expr)

            data_dict = {
                "input_ids": input_ids,
                "length": lengths,
                "pert_id": pert_ids,
                "tgt_id": tgt_ids,
                "tgt_expr": tgt_exprs
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scbert(self, adata, ctrl_adata, split_info):
        # 归一化
        adata = adata[:, adata.var['gene_symbol'].isin(self.scbert_token_dict.keys())]
        ctrl_adata = ctrl_adata[:, ctrl_adata.var['gene_symbol'].isin(self.scbert_token_dict.keys())]
        ctrl_expression = ctrl_adata.layers['normalized']

        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scbert_token_dict.get(x, -1)).values
        gene2tokens = {gene: gene_tokens[idx] for idx, gene in enumerate(adata.var['gene_symbol'])}

        def create_dict_from_split(split_name):
            src_gene_ids = []
            src_gene_exprs = []
            pert_gene_ids = []
            tgt_gene_ids = []
            tgt_gene_exprs = []
            pert_list = split_info['pert_' + split_name]
            for pert in pert_list:
                pert_adata = adata[adata.obs['condition'] == pert].copy()
                pert_expression = pert_adata.layers['normalized']
                pert_gene_id = [gene2tokens[gene] for gene in pert.split('_') if gene != 'control']
                if pert == 'control':
                    for i in range(pert_adata.n_obs):
                        pert_row = pert_expression.getrow(i)
                        gene_id = gene_tokens[pert_row.indices].tolist()
                        gene_expr = pert_row.data.tolist()
                        src_gene_ids.append(gene_id)
                        src_gene_exprs.append(gene_expr)
                        pert_gene_ids.append(pert_gene_id)
                        tgt_gene_ids.append(gene_id)
                        tgt_gene_exprs.append(gene_expr)
                else:
                    for i in range(pert_adata.n_obs):
                        pert_row = pert_expression.getrow(i)
                        tgt_gene_id = gene_tokens[pert_row.indices].tolist()
                        tgt_gene_expr = pert_row.data.tolist()
                        src_sample_id = pert_adata.obs['ctrl_samples'][i]
                        ctrl_matrix = ctrl_expression[src_sample_id, :]
                        for j in range(ctrl_matrix.shape[0]):
                            ctrl_row = ctrl_matrix.getrow(j)
                            src_gene_id = gene_tokens[ctrl_row.indices].tolist()
                            src_gene_expr = ctrl_row.data.tolist()
                            src_gene_ids.append(src_gene_id)
                            src_gene_exprs.append(src_gene_expr)
                            pert_gene_ids.append(pert_gene_id)
                            tgt_gene_ids.append(tgt_gene_id)
                            tgt_gene_exprs.append(tgt_gene_expr)

            data_dict = {
                "src_gene_id": src_gene_ids,
                "src_gene_expr": src_gene_exprs,
                "pert_gene_id": pert_gene_ids,
                "tgt_gene_id": tgt_gene_ids,
                "tgt_gene_expr": tgt_gene_exprs
            }
            return Dataset.from_dict(data_dict)

        train_dataset = create_dict_from_split('train')
        val_dataset = create_dict_from_split('val')
        test_dataset = create_dict_from_split('test')
        dataset = DatasetDict({
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        })
        return dataset

    def process_scgpt(self, adata, ctrl_adata, split_info, path):
        # 归一化
        adata = adata = adata[:, adata.var['gene_symbol'].isin(self.scgpt_token_dict.keys())]
        ctrl_adata = ctrl_adata[:, ctrl_adata.var['gene_symbol'].isin(self.scgpt_token_dict.keys())]
        ctrl_expression = ctrl_adata.layers['normalized']

        # 转换成apache array
        gene_tokens = adata.var['gene_symbol'].map(lambda x: self.scgpt_token_dict.get(x, -1)).values
        gene2tokens = {gene: gene_tokens[idx] for idx, gene in enumerate(adata.var['gene_symbol'])}

        def create_dict_from_split(split_name):
            src_gene_ids = []
            src_gene_exprs = []
            pert_gene_ids = []
            tgt_gene_ids = []
            tgt_gene_exprs = []
            pert_list = split_info['pert_' + split_name]
            for pert in pert_list:
                pert_adata = adata[adata.obs['condition'] == pert].copy()
                pert_expression = pert_adata.layers['normalized']
                pert_gene_id = [gene2tokens[gene] for gene in pert.split('_') if gene != 'control']
                if pert == 'control':
                    for i in range(pert_adata.n_obs):
                        pert_row = pert_expression.getrow(i)
                        gene_id = gene_tokens[pert_row.indices].tolist()
                        gene_expr = pert_row.data.tolist()
                        src_gene_ids.append(gene_id)
                        src_gene_exprs.append(gene_expr)
                        pert_gene_ids.append(pert_gene_id)
                        tgt_gene_ids.append(gene_id)
                        tgt_gene_exprs.append(gene_expr)
                else:
                    for i in range(pert_adata.n_obs):
                        pert_row = pert_expression.getrow(i)
                        tgt_gene_id = gene_tokens[pert_row.indices].tolist()
                        tgt_gene_expr = pert_row.data.tolist()
                        src_sample_id = pert_adata.obs['ctrl_samples'][i]
                        ctrl_matrix = ctrl_expression[src_sample_id, :]
                        for j in range(ctrl_matrix.shape[0]):
                            ctrl_row = ctrl_matrix.getrow(j)
                            src_gene_id = gene_tokens[ctrl_row.indices].tolist()
                            src_gene_expr = ctrl_row.data.tolist()
                            src_gene_ids.append(src_gene_id)
                            src_gene_exprs.append(src_gene_expr)
                            pert_gene_ids.append(pert_gene_id)
                            tgt_gene_ids.append(tgt_gene_id)
                            tgt_gene_exprs.append(tgt_gene_expr)

            data_dict = {
                "src_gene_id": src_gene_ids,
                "src_gene_expr": src_gene_exprs,
                "pert_gene_id": pert_gene_ids,
                "tgt_gene_id": tgt_gene_ids,
                "tgt_gene_expr": tgt_gene_exprs
            }
            Dataset.from_dict(data_dict).to_parquet(f'{path}/{split_name}.parquet')

        create_dict_from_split('train')
        create_dict_from_split('val')
        create_dict_from_split('test')

    def process_norman(self):
        """
        处理norman数据集
        """
        norman_dir = f'{self.dataset_dir}/norman'
        matrix_path = f'{norman_dir}/raw/NormanWeissman2019_filtered.h5ad'

        # 将原始数据转换为h5ad格式
        adata = sc.read_h5ad(matrix_path)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.var = adata.var[['ensemble_id']]
        adata.var.columns = ['ensembl_id']
        adata.var['gene_symbol'] = adata.var_names
        adata = adata[:, adata.var['ensembl_id'].isin(self.common_genes)]
        adata = adata[adata.obs['good_coverage'], :]
        adata = adata[adata.obs['guide_id'] != 'NegCtrl1_NegCtrl0__NegCtrl1_NegCtrl0', :]  # 遵循论文处理
        adata.obs = adata.obs[['cell_line', 'perturbation']]
        adata.obs.columns = ['cell_line', 'condition']

        # 过滤不存在的扰动基因
        valid_genes = set(adata.var['gene_symbol'].tolist())

        def condition_valid(cond_str):
            if pd.isna(cond_str) or not cond_str.strip():
                return False
            genes = [g.strip() for g in cond_str.split('_') if g != 'control']
            return all(g in valid_genes for g in genes)

        valid_rows = adata.obs['condition'].apply(condition_valid)
        adata = adata[valid_rows, :]

        # 提取差异表达基因
        adata.layers['normalized'] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4, layer='normalized')
        sc.pp.log1p(adata, layer='normalized')
        adata = self._calculate_de_genes(adata, groupby='condition', reference='control')
        adata.uns.pop('log1p')
        adata_path = f'{norman_dir}/processed/norman.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)
        ctrl_adata = adata[adata.obs['condition'] == 'control'].copy()
        ctrl_adata_path = f'{norman_dir}/processed/norman_ctrl.h5ad'
        ctrl_adata.write_h5ad(ctrl_adata_path)

        # 划分训练集、验证集和测试集
        adata, split_info = self._generate_split_adata(adata)
        with open(f'{norman_dir}/processed/norman_split_info.json', 'w') as f:
            json.dump(split_info, f)
        dataset = self.process_go_former(adata, ctrl_adata, split_info)
        dataset.save_to_disk(f'{norman_dir}/processed/norman_dataset')
        scbert_dataset = self.process_scbert(adata, ctrl_adata, split_info)
        scbert_dataset.save_to_disk(f'{norman_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata, ctrl_adata, split_info)
        gene_former_dataset.save_to_disk(f'{norman_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, ctrl_adata, split_info, f'{norman_dir}/processed/scgpt_dataset')

    def process_adamson(self):
        """
        处理adamson数据集
        """
        adamson_dir = f'{self.dataset_dir}/adamson'
        matrix_paths = glob.glob(f'{adamson_dir}/raw/*.h5ad')

        # 将原始数据转换为h5ad格式
        adata_list = []
        var_list = []
        for matrix_path in matrix_paths:
            adata = sc.read_h5ad(matrix_path)
            if not scipy.sparse.isspmatrix_csr(adata.X):
                adata.X = csr_matrix(adata.X)
            adata.var = adata.var[['ensembl_id']]
            adata.var['gene_symbol'] = adata.var_names
            adata = adata[:, adata.var['ensembl_id'].isin(self.common_genes)]
            adata_list.append(adata)
            var_list.append(adata.var)
        adata = sc.concat(adata_list, join='outer', fill_value=0)
        var = pd.concat(var_list).drop_duplicates()
        for col in var.columns:
            adata.var[col] = adata.var_names.map(var.set_index(var.index)[col])
        adata = adata[adata.obs['perturbation'].notna(), :]  # 过滤空值
        adata = adata[adata.obs['perturbation'] != '*', :]  # 过滤*
        adata.obs['perturbation'] = adata.obs['perturbation'].str.split('_p').str[0]  # 仅保留基因
        adata.obs['perturbation'] = adata.obs['perturbation'].str.replace('_only', '')  # 统一命名规范
        adata.obs['perturbation'] = adata.obs['perturbation'].replace(
            ['63(mod)', '62(mod)', '3x_neg_ctrl', 'Gal4-4(mod)'], 'control'
        )
        adata.obs = adata.obs[['cell_line', 'perturbation']]
        adata.obs.columns = ['cell_line', 'condition']

        # 过滤不存在的扰动基因
        valid_genes = set(adata.var['gene_symbol'].tolist())

        def condition_valid(cond_str):
            if pd.isna(cond_str) or not cond_str.strip():
                return False
            genes = [g.strip() for g in cond_str.split('_') if g != 'control']
            return all(g in valid_genes for g in genes)

        valid_rows = adata.obs['condition'].apply(condition_valid)
        adata = adata[valid_rows, :]

        # 提取差异表达基因
        adata.layers['normalized'] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4, layer='normalized')
        sc.pp.log1p(adata, layer='normalized')
        adata = self._calculate_de_genes(adata, groupby='condition', reference='control')
        adata.uns.pop('log1p')
        adata_path = f'{adamson_dir}/processed/adamson.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)
        ctrl_adata = adata[adata.obs['condition'] == 'control'].copy()
        ctrl_adata_path = f'{adamson_dir}/processed/adamson_ctrl.h5ad'
        ctrl_adata.write_h5ad(ctrl_adata_path)

        # 划分训练集、验证集和测试集
        adata, split_info = self._generate_split_adata(adata)
        with open(f'{adamson_dir}/processed/adamson_split_info.json', 'w') as f:
            json.dump(split_info, f)
        dataset = self.process_go_former(adata, ctrl_adata, split_info)
        dataset.save_to_disk(f'{adamson_dir}/processed/adamson_dataset')
        scbert_dataset = self.process_scbert(adata, ctrl_adata, split_info)
        scbert_dataset.save_to_disk(f'{adamson_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata, ctrl_adata, split_info)
        gene_former_dataset.save_to_disk(f'{adamson_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, ctrl_adata, split_info, f'{adamson_dir}/processed/scgpt_dataset')

    def process_replogle(self):
        """
        处理replogle数据集
        """
        replogle_dir = f'{self.dataset_dir}/replogle'
        matrix_path = f'{replogle_dir}/raw/ReplogleWeissman2022_K562_essential.h5ad'

        # 将原始数据转换为h5ad格式
        adata = sc.read_h5ad(matrix_path)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.var = adata.var[['ensembl_id']]
        adata.var['gene_symbol'] = adata.var_names
        adata = adata[:, adata.var['ensembl_id'].isin(self.common_genes)]
        adata.obs = adata.obs[['cell_line', 'perturbation']]
        adata.obs.columns = ['cell_line', 'condition']

        # 过滤不存在的扰动基因
        valid_genes = set(adata.var['gene_symbol'].tolist())

        def condition_valid(cond_str):
            if pd.isna(cond_str) or not cond_str.strip():
                return False
            genes = [g.strip() for g in cond_str.split('_') if g != 'control']
            return all(g in valid_genes for g in genes)

        valid_rows = adata.obs['condition'].apply(condition_valid)
        adata = adata[valid_rows, :]

        # 提取差异表达基因
        adata.layers['normalized'] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4, layer='normalized')
        sc.pp.log1p(adata, layer='normalized')
        adata = self._calculate_de_genes(adata, groupby='condition', reference='control')
        adata.uns.pop('log1p')
        adata_path = f'{replogle_dir}/processed/replogle.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)
        ctrl_adata = adata[adata.obs['condition'] == 'control'].copy()
        ctrl_adata_path = f'{replogle_dir}/processed/replogle_ctrl.h5ad'
        ctrl_adata.write_h5ad(ctrl_adata_path)

        # 划分训练集、验证集和测试集
        adata, split_info = self._generate_split_adata(adata)
        with open(f'{replogle_dir}/processed/replogle_split_info.json', 'w') as f:
            json.dump(split_info, f)
        dataset = self.process_go_former(adata, ctrl_adata, split_info)
        dataset.save_to_disk(f'{replogle_dir}/processed/replogle_dataset')
        scbert_dataset = self.process_scbert(adata, ctrl_adata, split_info)
        scbert_dataset.save_to_disk(f'{replogle_dir}/processed/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata, ctrl_adata, split_info)
        gene_former_dataset.save_to_disk(f'{replogle_dir}/processed/gene_former_dataset')
        self.process_scgpt(adata, ctrl_adata, split_info, f'{replogle_dir}/processed/scgpt_dataset')

    def process_norman_reverse(self):
        """
        处理norman数据集，用于反向扰动预测
        """
        norman_dir = f'{self.dataset_dir}/norman'
        matrix_path = f'{norman_dir}/raw/NormanWeissman2019_filtered.h5ad'

        # 将原始数据转换为h5ad格式
        adata = sc.read_h5ad(matrix_path)
        if not scipy.sparse.isspmatrix_csr(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.var = adata.var[['ensemble_id']]
        adata.var.columns = ['ensembl_id']
        adata.var['gene_symbol'] = adata.var_names
        adata = adata[:, adata.var['ensembl_id'].isin(self.common_genes)]
        adata = adata[adata.obs['good_coverage'], :]
        adata = adata[adata.obs['guide_id'] != 'NegCtrl1_NegCtrl0__NegCtrl1_NegCtrl0', :]  # 遵循论文处理
        adata.obs = adata.obs[['cell_line', 'perturbation']]
        adata.obs.columns = ['cell_line', 'condition']

        # 遵循scGPT的划分方式进行划分
        train_conditions = [
            'ZBTB25', 'UBASH3B', 'UBASH3B_ZBTB25', 'TGFBR2', 'SAMD1', 'SAMD1_UBASH3B', 'SAMD1_TGFBR2', 'PTPN9', 'PRTG',
            'TGFBR2_PRTG', 'OSR2', 'UBASH3B_OSR2', 'MAPK1', 'MAPK1_TGFBR2', 'MAP2K6', 'KLF1', 'KLF1_TGFBR2',
            'KLF1_MAP2K6', 'IKZF3', 'MAPK1_IKZF3', 'MAP2K6_IKZF3', 'IGDCC3', 'TGFBR2_IGDCC3', 'HOXB9', 'FOXF1',
            'FOXF1_HOXB9', 'FOXA1', 'KLF1_FOXA1', 'FOXA1_FOXF1', 'FOSB_OSR2', 'FEV', 'CNN1', 'CEBPE', 'CEBPE_KLF1',
            'FOSB_CEBPE', 'CEBPE_CNN1', 'CEBPA', 'KLF1_CEBPA', 'CEBPE_CEBPA'
        ]
        val_conditions = ['IGDCC3_ZBTB25', 'IGDCC3_PRTG', 'UBASH3B_CNN1']
        test_conditions = [
            'UBASH3B_PTPN9', 'MAPK1_PRTG', 'IGDCC3_MAPK1', 'FOXA1_HOXB9', 'FOSB_UBASH3B', 'FOSB_IKZF3',
            'CNN1_MAPK1'
        ]
        adata = adata[adata.obs['condition'].isin(train_conditions + val_conditions + test_conditions + ['control'])]

        # 提取差异表达基因
        adata.layers['normalized'] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4, layer='normalized')
        sc.pp.log1p(adata, layer='normalized')
        adata = self._calculate_de_genes(adata, groupby='condition', reference='control')
        adata.uns.pop('log1p')
        adata_path = f'{norman_dir}/processed_reverse/norman_reverse.h5ad'
        os.makedirs(adata_path.rsplit('/', 1)[0], exist_ok=True)
        adata.write_h5ad(adata_path)
        ctrl_adata = adata[adata.obs['condition'] == 'control'].copy()
        ctrl_adata_path = f'{norman_dir}/processed_reverse/norman_reverse_ctrl.h5ad'
        ctrl_adata.write_h5ad(ctrl_adata_path)

        # 划分训练集、验证集和测试集
        split_info = {
            'pert_train': train_conditions,
            'pert_val': val_conditions,
            'pert_test': test_conditions
        }
        with open(f'{norman_dir}/processed_reverse/norman_reverse_split_info.json', 'w') as f:
            json.dump(split_info, f)
        len_ctrl_adata = ctrl_adata.n_obs
        ctrl_samples = [-1] * adata.n_obs
        condition = adata.obs['condition'].tolist()
        for i in range(adata.n_obs):
            if condition[i] == 'control':
                ctrl_samples[i] = -1
            else:
                ctrl_samples[i] = np.random.randint(0, len_ctrl_adata, 1).tolist()
        adata.obs['ctrl_samples'] = ctrl_samples

        dataset = self.process_go_former(adata, ctrl_adata, split_info)
        dataset.save_to_disk(f'{norman_dir}/processed_reverse/norman_reverse_dataset')
        scbert_dataset = self.process_scbert(adata, ctrl_adata, split_info)
        scbert_dataset.save_to_disk(f'{norman_dir}/processed_reverse/scbert_dataset')
        gene_former_dataset = self.process_gene_former(adata, ctrl_adata, split_info)
        gene_former_dataset.save_to_disk(f'{norman_dir}/processed_reverse/gene_former_dataset')
        self.process_scgpt(adata, ctrl_adata, split_info, f'{norman_dir}/processed_reverse/scgpt_dataset')


if __name__ == '__main__':
    go_token2dict_path = '/home/chr/clm/data/token/gene_id2token.json'
    scbert_token_dict_path = '/home/chr/clm/baselines/scBERT/scbert_data/scbert_token_dict.json'
    geneformer_token_dict_path = '/home/chr/clm/baselines/Geneformer/geneformer/gene_dictionaries_30m/token_dictionary_gc30M.pkl'
    geneformer_median_dict_path = '/home/chr/clm/baselines/Geneformer/geneformer/gene_dictionaries_30m/gene_median_dictionary_gc30M.pkl'
    scgpt_token_dict_path = '/home/chr/clm/baselines/scGPT/scgpt_model/vocab.json'

    # 细胞类型注释
    cell_cell_batch_integration_dir = '/mnt/g/data/finetune/cell_type_annotation'
    cell_type_annotation_processor = CellTypeAnnotationProcessor(
        cell_cell_batch_integration_dir,
        go_token2dict_path,
        scbert_token_dict_path,
        geneformer_token_dict_path,
        geneformer_median_dict_path,
        scgpt_token_dict_path
    )
    # cell_type_annotation_processor.process_myeloid()
    # cell_type_annotation_processor.process_ms()
    # cell_type_annotation_processor.process_pancreas()
    # cell_type_annotation_processor.process_macparland()
    # cell_type_annotation_processor.process_pbmc368k()

    # 细胞药物响应预测
    cell_drug_response_prediction_dir = '/mnt/g/data/finetune/cell_drug_response_prediction'
    cell_drug_response_prediction_processor = CellDrugResponsePrediction(
        cell_drug_response_prediction_dir,
        go_token2dict_path,
        scbert_token_dict_path,
        geneformer_token_dict_path,
        geneformer_median_dict_path,
        scgpt_token_dict_path
    )
    cell_drug_response_prediction_processor.process_gdsc1()
    cell_drug_response_prediction_processor.process_gdsc2()
    cell_drug_response_prediction_processor.process_ccle()

    # 基因插补
    gene_imputation_dir = '/mnt/g/data/finetune/gene_imputation'
    gene_imputation_processor = GeneImputationAnnotationProcessor(
        gene_imputation_dir,
        go_token2dict_path,
        scbert_token_dict_path,
        geneformer_token_dict_path,
        geneformer_median_dict_path,
        scgpt_token_dict_path
    )
    # gene_imputation_processor.process_melanoma(mask_prob=0.1)
    # gene_imputation_processor.process_melanoma(mask_prob=0.2)
    # gene_imputation_processor.process_melanoma(mask_prob=0.3)
    # gene_imputation_processor.process_manno(mask_prob=0.1)
    # gene_imputation_processor.process_manno(mask_prob=0.2)
    # gene_imputation_processor.process_manno(mask_prob=0.3)
    # gene_imputation_processor.process_pbmc5k(mask_prob=0.1)
    # gene_imputation_processor.process_pbmc5k(mask_prob=0.2)
    # gene_imputation_processor.process_pbmc5k(mask_prob=0.3)

    gene_perturbation_dir = '/mnt/g/data/finetune/gene_perturbation'
    gene_perturbation_processor = GenePerturbationProcessor(
        gene_perturbation_dir,
        go_token2dict_path,
        scbert_token_dict_path,
        geneformer_token_dict_path,
        geneformer_median_dict_path,
        scgpt_token_dict_path
    )
    # gene_perturbation_processor.process_norman()
    # gene_perturbation_processor.process_adamson()
    # gene_perturbation_processor.process_replogle()
    # gene_perturbation_processor.process_norman_reverse()
