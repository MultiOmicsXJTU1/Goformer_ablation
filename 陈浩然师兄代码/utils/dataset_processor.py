import bisect
import glob
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import math
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
import cellxgene_census as cxg
from datasets import Value, Sequence, Features, Dataset, DatasetDict, concatenate_datasets, load_from_disk
from datasets.utils.logging import disable_progress_bar, enable_progress_bar
from huggingface_hub import login
from scipy.stats import zscore
import pandas as pd
import scanpy as sc
from tqdm import tqdm

from root import ROOT_PATH

CACHE_DIR = '/mnt/g/data'
DATASET_LIST_PATH = ROOT_PATH + '/data/dataset_list.csv'
RAW_DATA_DIR = '/mnt/g/data/raw'
PROCESSED_DATA_DIR = '/mnt/g/data/processed'
DOWNLOADED_LIST_PATH = RAW_DATA_DIR + '/download_list.csv'
PRETRAIN_DATASET_DIR = '/mnt/g/data/pretrain'
GENE_LIST_PATH = ROOT_PATH + '/data/gene_list.csv'
GENE_LIST = pd.read_csv(GENE_LIST_PATH)['ensembl_id'].tolist()
GENE_ID2TOKEN_PATH = ROOT_PATH + '/data/token/gene_id2token.json'
with open(GENE_ID2TOKEN_PATH, 'r') as f:
    ID2TOKEN_DICT = json.load(f)


def collect_cellxgene():
    """
    CELLxGENE数据下载，版本：2025-01-30
    """
    print('=' * 20 + ' prepare to collect CELLxGENE dataset ' + '=' * 20)

    with (cxg.open_soma(census_version="2025-01-30") as census):
        if os.path.exists(DATASET_LIST_PATH):
            dataset_info = pd.read_csv(DATASET_LIST_PATH)
        else:
            # 获取人类单细胞数据集ID
            dataset_id = pd.DataFrame(
                census['census_data']['homo_sapiens']
                .obs
                .read(column_names=['dataset_id'])
                .concat()
                .to_pandas()
            )
            dataset_id.drop_duplicates(subset=['dataset_id'], inplace=True)

            # 获取目标数据集元信息
            dataset_info = pd.DataFrame(
                census['census_info']['datasets']
                .read(
                    column_names=['soma_joinid', 'dataset_title', 'dataset_id', 'collection_name', 'collection_id']
                )
                .concat()
                .to_pandas()
            )
            dataset_info = dataset_info[dataset_info['dataset_id'].isin(dataset_id['dataset_id'].tolist())]
            dataset_info.to_csv(DATASET_LIST_PATH, index=False)

        # 获取已下载数据集ID
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        if os.path.exists(DOWNLOADED_LIST_PATH):
            downloaded_id = pd.read_csv(DOWNLOADED_LIST_PATH)
        else:
            downloaded_id = pd.DataFrame(columns=['dataset_id'])

        # 遍历目标数据集，写入h5ad
        with tqdm(total=dataset_info.shape[0], desc='collecting CELLxGENE dataset', colour='green',
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
            for i in range(0, dataset_info.shape[0]):
                idx = dataset_info['dataset_id'].iloc[i]
                if idx not in downloaded_id['dataset_id'].tolist():
                    # 下载数据集
                    adata = cxg.get_anndata(
                        census=census,
                        organism="Homo sapiens",
                        obs_value_filter=f"dataset_id == '{idx}' and is_primary_data == True",
                        obs_column_names=['dataset_id', 'assay', 'cell_type', 'development_stage', 'disease',
                                          'sex', 'self_reported_ethnicity', 'suspension_type', 'donor_id',
                                          'tissue', 'tissue_type', 'tissue_general'],
                        var_column_names=['feature_id', 'feature_name'],
                    )
                    if adata.shape[0] > 0 and adata.shape[1] > 0:
                        file_path = f"{RAW_DATA_DIR}/{idx}.h5ad"
                        adata.write_h5ad(file_path)
                    downloaded_id = pd.concat([downloaded_id, pd.DataFrame({'dataset_id': [idx]})])
                    downloaded_id.to_csv(DOWNLOADED_LIST_PATH, index=False)
                pbar.update(1)
                pbar.refresh()

        print('=' * 20 + ' collect CELLxGENE dataset finished ' + '=' * 20)


def preprocessing():
    """
    预处理数据集
    """
    print('=' * 20 + ' prepare to preprocess datasets ' + '=' * 20)

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    files = glob.glob(RAW_DATA_DIR + '/*.h5ad')
    with tqdm(total=len(files), desc=f'preprocessing datasets', colour='green',
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        for file in files:
            file_name = os.path.basename(file)
            if not os.path.exists(PROCESSED_DATA_DIR + f'/{file_name}'):
                dataset = sc.read_h5ad(file)
                dataset = process_anndata(dataset.copy())
                if dataset.shape[0] > 0 and dataset.shape[1] > 0:
                    dataset.write_h5ad(PROCESSED_DATA_DIR + f'/{file_name}')
            pbar.update(1)
            pbar.refresh()

    print('=' * 20 + ' preprocess datasets finished ' + '=' * 20)


def process_anndata(adata):
    """
    处理数据
    """
    # 1 过滤表达基因数小于200的细胞
    obs = adata.obs.copy()
    obs['expr_num'] = (adata.X > 0).sum(axis=1)
    obs = obs[obs['expr_num'] >= 200]
    adata = adata[obs.index, :]
    # 分批次进行质量控制
    obs = obs.groupby(by=['donor_id', 'assay', 'suspension_type'], observed=True)
    mt_index = adata.var['feature_name'].str.startswith('MT-')
    retain_idx = []
    for _, batch_obs in obs:
        # 2 过滤细胞数小于20的批次
        if batch_obs.shape[0] < 20:
            continue
        # 3&4 过滤基因表达总量在3倍标准差以外的细胞   过滤线粒体基因表达总量在3倍标准差以外的细胞
        batch_obs['expr_sum'] = adata[batch_obs.index, :].X.sum(axis=1)
        batch_obs['mt_percentage'] = adata[batch_obs.index, mt_index].X.sum(axis=1).A1 / batch_obs['expr_sum']
        batch_obs['expr_sum_zscore'] = zscore(batch_obs['expr_sum'])
        batch_obs['mt_percentage_zscore'] = zscore(batch_obs['mt_percentage'])
        batch_obs = batch_obs[(batch_obs['expr_sum_zscore'].abs() <= 3) &
                              (batch_obs['mt_percentage_zscore'].abs() <= 3)]
        retain_idx.extend(batch_obs.index)
    adata = adata[retain_idx, :]
    # 5 筛选基因
    adata = adata[:, adata.var['feature_id'].isin(GENE_LIST)]
    # 6 过滤蛋白质编码和miRNA基因表达数小于7的细胞
    obs = adata.obs.copy()
    obs['expr_num'] = (adata.X > 0).sum(axis=1)
    obs = obs[obs['expr_num'] >= 7]
    adata = adata[obs.index, :].copy()
    # 7 归一化
    sc.pp.normalize_total(adata, target_sum=1e4)
    # 8 对数化
    if adata.shape[0] > 0 and adata.shape[1] > 0:
        sc.pp.log1p(adata)
    return adata


def create_datasets():
    """
    创建Datasets格式的数据集
    """
    print('=' * 20 + ' prepare to create datasets ' + '=' * 20)

    # 读取第一个数据集
    files = glob.glob(PROCESSED_DATA_DIR + '/*.h5ad')
    adata = sc.read_h5ad(files[0])

    # 确定Features结构，包括元数据和表达向量
    features_dict = {}
    for col, dt in adata.obs.dtypes.items():
        if col == 'is_primary_data':
            continue
        elif 'int' in dt.name:
            features_dict[col] = Value(dtype='int32')
        elif 'float' in dt.name:
            features_dict[col] = Value(dtype='float32')
        else:
            features_dict[col] = Value(dtype='string')
    features_dict['gene_id'] = Sequence(Value(dtype='int32'))
    features_dict['gene_expr'] = Sequence(Value(dtype='float32'))
    features = Features(features_dict)

    # 异步创建数据集
    disable_progress_bar()
    file_map_dataset = {}
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(create_single_dataset, file, features): file for file in files
        }

        # 添加到待合并数据集中
        with tqdm(total=len(files), desc='creating datasets', colour='green',
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
            for future in as_completed(futures):
                file_map_dataset.update(future.result())
                pbar.update(1)
                pbar.refresh()
    enable_progress_bar()
    datasets_to_merge = [file_map_dataset[file] for file in sorted(file_map_dataset.keys())]

    # 获取验证集数据的全局索引
    cell_count = sum([dataset.shape[0] for dataset in datasets_to_merge])
    random.seed(42)
    validation_ratio = 0.01
    validation_index = sorted(random.sample(range(cell_count), math.ceil(cell_count * validation_ratio)))

    # 拆分训练集和验证集
    train_datasets_to_merge = []
    val_datasets_to_merge = []
    start_index = 0
    with tqdm(total=len(files), desc='splitting datasets', colour='green',
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        for dataset in datasets_to_merge:
            end_index = start_index + dataset.shape[0]  # 当前数据集结束全局索引

            # 定位验证集全局索引位置
            start_pos = bisect.bisect_left(validation_index, start_index)
            end_pos = bisect.bisect_left(validation_index, end_index)

            # 映射到当前数据集索引
            val_indices = [idx - start_index for idx in validation_index[start_pos:end_pos]]
            train_indices = sorted(list(set(range(dataset.shape[0])) - set(val_indices)))

            # 生成训练集和验证集
            train_datasets_to_merge.append(dataset.select(train_indices))
            val_datasets_to_merge.append(dataset.select(val_indices))

            start_index = end_index  # 更新下一数据集的起始全局索引
            pbar.update(1)
            pbar.refresh()

    # 合并数据集
    train_dataset = concatenate_datasets(train_datasets_to_merge)
    val_dataset = concatenate_datasets(val_datasets_to_merge)
    dataset_dict = DatasetDict({
        'train': train_dataset,
        'val': val_dataset
    })

    # 分片保存划分数据集
    train_num_shards = 1000
    val_num_shards = math.ceil(train_num_shards * validation_ratio)
    os.makedirs(PRETRAIN_DATASET_DIR, exist_ok=True)
    dataset_dict.save_to_disk(PRETRAIN_DATASET_DIR, num_shards={'train': train_num_shards, 'val': val_num_shards},
                              num_proc=8)

    print('=' * 20 + ' create datasets finished' + '=' * 20)


def create_single_dataset(file, features):
    """
    创建单个数据集
    """
    dataset = Dataset.from_generator(
        generator=create_datasets_generator,
        gen_kwargs={'file': file, 'batch_size': 50000},
        features=features,
        cache_dir=CACHE_DIR,
        writer_batch_size=50000
    )

    return {file: dataset}


def create_datasets_generator(file, batch_size):
    """
    创建数据集使用的迭代器
    """
    adata = sc.read_h5ad(file, backed='r')
    var = adata.var['feature_id'].map(lambda x: ID2TOKEN_DICT.get(x, -1)).values

    for start in range(0, adata.n_obs, batch_size):
        end = min(start + batch_size, adata.n_obs)
        obs = adata.obs.iloc[start:end]
        obs = obs.drop(columns='is_primary_data')
        obs = obs.to_dict('records')
        expression = adata.X[start:end, :]
        for i, data in enumerate(obs):
            # 提取非零表达基因及表达值
            row = expression[i, :]
            gene_id = var[row.indices].tolist()
            gene_expr = row.data.tolist()
            data['gene_id'] = gene_id
            data['gene_expr'] = gene_expr

            yield data


if __name__ == '__main__':
    # collect_cellxgene()
    # preprocessing()
    create_datasets()
