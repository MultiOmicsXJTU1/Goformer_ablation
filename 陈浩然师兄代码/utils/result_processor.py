import os

import pandas as pd
from scipy.stats import pearsonr
from torch.nn.parallel import DistributedDataParallel

from model.model_cell_type_annotation import GoFormerForCellTypeAnnotation
from model.model_gene_imputation import GoFormerForGeneImputation
from model.model_gene_perturbation import GoFormerForGenePerturbation

import json
import pickle

import numpy as np
import scanpy as sc
import torch
import tqdm
import faiss
from accelerate import Accelerator
from datasets import load_from_disk
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, \
    mean_absolute_error, root_mean_squared_error
from torch.utils.data import DataLoader, Dataset
from pylab import mpl

from model.graph import GoGraph
from goformer.Goformer_ablation.陈浩然师兄代码.utils.picture_processor import plot_confusion_matrix, plot_sankey, plot_umap, plot_density_scatter, \
    plot_box_perturbation

np.random.seed(0)
# 31 29 25  18  16 0
# 11 10 9 8 3 30 37 39 40 41 42

mpl.rcParams["font.sans-serif"] = ["SimSun", "Arial", "sans-serif"]
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams["axes.unicode_minus"] = False
NUM_GENES = 21936
with open('/home/chr/clm/data/token/gene_id2token.json', 'r') as f:
    TOKEN_DICT = json.load(f)
    TOKEN_DICT = {int(v): k for k, v in TOKEN_DICT.items()}
GENE_LIST = pd.read_csv('/home/chr/clm/data/gene_list.csv', index_col=0)


class InferenceDataset(Dataset):
    """
    推理数据集
    """

    def __init__(self, adata, pert=False):
        self.data = adata.X.astype(np.float32)
        self.data = torch.from_numpy(self.data)
        if pert:
            self.pert = torch.zeros_like(self.data, dtype=torch.long)
            for i in range(self.data.shape[0]):
                pert_genes = adata.obs['pert'].iloc[i]
                self.pert[i, pert_genes] = 1

    def __getitem__(self, item):
        if hasattr(self, 'pert'):
            return self.data[item], self.pert[item]
        return self.data[item]

    def __len__(self):
        return self.data.shape[0]


def dataset_to_adata_annotation(dataset):
    """
    huggingface datasets转换为 AnnData
    """
    gene_id = dataset['gene_id']
    gene_expr = dataset['gene_expr']
    x = np.zeros((len(gene_id), NUM_GENES), dtype=np.float32)
    for i in range(len(gene_id)):
        x[i, gene_id[i]] = gene_expr[i]
    obs_cols = [col for col in dataset.column_names if col not in ['gene_id', 'gene_expr']]
    obs = {col: dataset[col] for col in obs_cols}
    adata = sc.AnnData(X=x, obs=obs, var=GENE_LIST)
    return adata


def dataset_to_adata_imputation(dataset):
    """
    huggingface datasets转换为 AnnData
    """
    gene_id = dataset['gene_id']
    gene_expr = dataset['gene_expr']
    gt_id = dataset['gt_id']
    gt_expr = dataset['gt_expr']
    x = np.zeros((len(gene_id), NUM_GENES), dtype=np.float32)
    for i in range(len(gene_id)):
        x[i, gene_id[i]] = gene_expr[i]
    y = np.zeros((len(gene_id), NUM_GENES), dtype=np.float32)
    for i in range(len(gt_id)):
        y[i, gt_id[i]] = gt_expr[i]
    adata = sc.AnnData(X=x, var=GENE_LIST, obsm={'gene_expr': y})
    return adata


def dataset_to_adata_perturbation(dataset, ctrl_adata):
    """
    huggingface datasets转换为 AnnData
    """
    src_gene_id = dataset['src_gene_id']
    src_gene_expr = dataset['src_gene_expr']
    tgt_gene_id = dataset['tgt_gene_id']
    tgt_gene_expr = dataset['tgt_gene_expr']
    pert_gene_id = dataset['pert_gene_id']
    x = np.zeros((len(src_gene_id), NUM_GENES), dtype=np.float32)
    for i in range(len(src_gene_id)):
        x[i, src_gene_id[i]] = src_gene_expr[i]
    y = np.zeros((len(tgt_gene_id), NUM_GENES), dtype=np.float32)
    for i in range(len(tgt_gene_id)):
        y[i, tgt_gene_id[i]] = tgt_gene_expr[i]
    condition = []
    for i in range(len(pert_gene_id)):
        pert = [TOKEN_DICT[idx] for idx in pert_gene_id[i]]
        pert = [ctrl_adata.var[ctrl_adata.var['ensembl_id'] == gene_id]['gene_symbol'].values[0] for gene_id in pert]
        c = 'control' if len(pert) == 0 else '_'.join(pert)
        condition.append(c)
    adata = sc.AnnData(X=x, var=GENE_LIST, layers={'y': y})
    adata.obs['condition'] = condition
    adata.obs['pert'] = pert_gene_id

    return adata


class CellTypeAnnotationResultProcessor:
    def __init__(self, model, adata, label_map, output_path, batch_size=32):
        self.accelerator = Accelerator()
        self.model = model
        self.adata = adata
        self.label_map = label_map
        self.output_path = output_path
        self.dataset = InferenceDataset(adata)
        self.inference(self.model, self.dataset, batch_size)
        if self.accelerator.is_main_process:
            self.metrics = self.compute_metrics()
            print(self.metrics)
        self.get_cell_embeddings(self.model, self.dataset, batch_size)
        self.adata.obs['cell_type'] = self.adata.obs['cell_type'].astype(str).map(self.label_map)
        self.adata.obs['cell_type_pred'] = self.adata.obs['cell_type_pred'].astype(str).map(self.label_map)
        self.draw()

    def inference(self, model, dataset, batch_size):
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        model, dataloader = self.accelerator.prepare(model, dataloader)
        model.eval()
        predictions = []
        with torch.no_grad():
            for batch in tqdm.tqdm(dataloader, desc='Inference Cell Type Annotation'):
                logits = model(batch)
                _, pred = torch.max(logits, dim=1)
                pred_gathered = self.accelerator.gather_for_metrics(pred)
                predictions.append(pred_gathered.cpu().numpy())

        predictions = np.concatenate(predictions, axis=0)
        self.adata.obs['cell_type_pred'] = predictions[:self.adata.shape[0]]

    def get_cell_embeddings(self, model, dataset, batch_size):
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        model, dataloader = self.accelerator.prepare(model, dataloader)
        model.eval()
        embeddings = []
        with torch.no_grad():
            for batch in tqdm.tqdm(dataloader, desc='Calculating Embeddings'):
                if isinstance(model, DistributedDataParallel):
                    _, cell_emb = model.module.encode(batch)
                else:
                    _, cell_emb = model.encode(batch)
                cell_emb_gathered = self.accelerator.gather_for_metrics(cell_emb)
                embeddings.append(cell_emb_gathered.cpu().numpy())

        embeddings = np.concatenate(embeddings, axis=0)
        self.adata.obsm['cell_embedding'] = embeddings[:self.adata.shape[0]]

    def compute_metrics(self):
        labels = self.adata.obs['cell_type'].values
        predictions = self.adata.obs['cell_type_pred'].values
        acc = accuracy_score(labels, predictions)
        macro_f1 = f1_score(labels, predictions, average='macro')
        weighted_f1 = f1_score(labels, predictions, average='weighted')
        macro_precision = precision_score(labels, predictions, average='macro')
        weighted_precision = precision_score(labels, predictions, average='weighted')
        macro_recall = recall_score(labels, predictions, average='macro')
        weighted_recall = recall_score(labels, predictions, average='weighted')

        return {
            'accuracy': acc,
            'f1_macro': macro_f1,
            'f1_weighted': weighted_f1,
            'precision_macro': macro_precision,
            'precision_weighted': weighted_precision,
            'recall_macro': macro_recall,
            'recall_weighted': weighted_recall
        }

    def draw(self):
        # 绘制混淆矩阵
        cell_type_true = self.adata.obs['cell_type'].values
        cell_type_pred = self.adata.obs['cell_type_pred'].values
        labels = sorted(set(cell_type_true))
        cm = confusion_matrix(cell_type_true, cell_type_pred, labels=labels)
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]  # 归一化
        plot_confusion_matrix(cm, labels, os.path.join(self.output_path, 'confusion.svg'))

        # 绘制桑基图
        df = self.adata.obs[['cell_type', 'cell_type_pred']].copy()
        df = df[df['cell_type_pred'].isin(set(df['cell_type']))].copy()
        counts = df.groupby(['cell_type', 'cell_type_pred']).size().reset_index(name='count')
        source_labels = sorted(set(df['cell_type']))
        target_labels = sorted(set(df['cell_type_pred']))
        source_mapping = {label: idx for idx, label in enumerate(source_labels)}
        target_mapping = {label: idx + len(source_labels) for idx, label in enumerate(target_labels)}
        labels = source_labels + target_labels
        counts['source'] = counts['cell_type'].map(source_mapping)
        counts['target'] = counts['cell_type_pred'].map(target_mapping)
        plot_sankey(counts, labels, os.path.join(self.output_path, 'sankey.svg'))

        # 绘制UMAP图
        plot_umap(self.adata, use_rep='cell_embedding', columns=['cell_type', 'cell_type_pred'],
                  save_path=os.path.join(self.output_path, 'umap.svg'))


class GeneImputationResultProcessor:
    def __init__(self, model, adata, batch_size=32):
        self.accelerator = Accelerator()
        self.model = model
        self.adata = adata
        self.dataset = InferenceDataset(adata)
        self.inference(self.model, self.dataset, batch_size)
        if self.accelerator.is_main_process:
            self.metrics = self.compute_metrics()
            print(self.metrics)
        self.draw()

    def inference(self, model, dataset, batch_size):
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        model, dataloader = self.accelerator.prepare(model, dataloader)
        model.eval()
        predictions = []
        with torch.no_grad():
            for batch in tqdm.tqdm(dataloader, desc='Inference Gene Imputation'):
                pred = model(batch)
                pred_gathered = self.accelerator.gather_for_metrics(pred)
                predictions.append(pred_gathered.cpu().numpy())

        predictions = np.concatenate(predictions, axis=0)
        self.adata.obsm['gene_expr_pred'] = predictions[:self.adata.shape[0]]

    def compute_metrics(self):
        labels = self.adata.obsm['gene_expr']
        predictions = self.adata.obsm['gene_expr_pred']
        mask = labels > 0
        labels = labels[mask]
        predictions = predictions[mask]

        mae = mean_absolute_error(labels, predictions)
        rmse = root_mean_squared_error(labels, predictions)
        pearson = pearsonr(labels, predictions)[0]

        return {
            'mae': mae,
            'rmse': rmse,
            'pearson': pearson
        }

    def draw(self):
        labels = self.adata.obsm['gene_expr']
        predictions = self.adata.obsm['gene_expr_pred']
        mask = labels > 0
        labels = labels[mask]
        predictions = predictions[mask]

        df = pd.DataFrame({'label': labels, 'prediction': predictions})
        plot_density_scatter(df, 'label', 'prediction')


class GenePerturbationProcessor:
    def __init__(self, model, test_adata, ctrl_adata, adata, token_dict_path, batch_size=32):
        self.accelerator = Accelerator()
        self.model = model
        self.test_adata = test_adata
        self.ctrl_adata = ctrl_adata
        self.adata = adata
        with open(token_dict_path, 'r') as f:
            self.token_dict = json.load(f)
        # self.dataset = InferenceDataset(test_adata, pert=True)
        # self.test_adata.layers['y_pred'] = self.inference(self.model, self.dataset, batch_size)[:self.test_adata.shape[0]]
        # if self.accelerator.is_main_process:
        #     self.metrics = self.compute_metrics()
        #     print
        with open('/mnt/g/data/finetune/gene_perturbation/norman/processed_reverse/norman_reverse_split_info.json',
                  'r') as f:
            split_info = json.load(f)
        self.reverse_perturbation(split_info)

    def inference(self, model, dataset, batch_size, do_tqdm=True):
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        model, dataloader = self.accelerator.prepare(model, dataloader)
        model.eval()
        predictions = []
        with torch.no_grad():
            if do_tqdm:
                for batch in tqdm.tqdm(dataloader, desc='Inference Gene Perturbation'):
                    pred = model(batch[0], batch[1])
                    pred_gathered = self.accelerator.gather_for_metrics(pred)
                    predictions.append(pred_gathered.cpu().numpy())
            else:
                for batch in dataloader:
                    pred = model(batch[0], batch[1])
                    pred_gathered = self.accelerator.gather_for_metrics(pred)
                    predictions.append(pred_gathered.cpu().numpy())

        predictions = np.concatenate(predictions, axis=0)

        return predictions

    def compute_metrics(self):
        # pcc分析
        ctrl_mean = self.ctrl_adata.layers['normalized'].mean(axis=0)
        adata = self.test_adata[:, self.ctrl_adata.var['ensembl_id']].copy()
        unique_pert = adata.obs['condition'].unique()
        pert_delta_pred = {}
        pert_delta_gt = {}
        pearson_delta = []
        pearson_delta_de20 = []

        for pert in unique_pert:
            pert_adata = adata[adata.obs['condition'] == pert]
            gt_mean = np.ravel((pert_adata.layers['y'] - ctrl_mean).mean(axis=0))
            pred_mean = np.ravel((pert_adata.layers['y_pred'] - ctrl_mean).mean(axis=0))
            pearson_delta.append(pearsonr(gt_mean, pred_mean)[0])
            pert_delta_pred[pert] = pred_mean
            pert_delta_gt[pert] = gt_mean

            top_de_20 = self.ctrl_adata.uns['top_de_20'][pert]
            pert_adata_de = pert_adata[:, pert_adata.var['gene_name'].isin(top_de_20)].copy()
            ctrl_mean_de = self.ctrl_adata[:, pert_adata_de.var['gene_name']].layers['normalized'].mean(axis=0)
            gt_mean_de = np.ravel((pert_adata_de.layers['y'] - ctrl_mean_de).mean(axis=0))
            pred_mean_de = np.ravel((pert_adata_de.layers['y_pred'] - ctrl_mean_de).mean(axis=0))
            pearson_delta_de20.append(pearsonr(gt_mean_de, pred_mean_de)[0])

        pearson_delta = np.mean(pearson_delta)
        pearson_delta_de20 = np.mean(pearson_delta_de20)

        return {
            'pearson_delta': pearson_delta,
            'pearson_delta_de20': pearson_delta_de20
        }

    def predict(self, pert_gene, num_samples=300, batch_size=32, do_tqdm=False, return_mean=True):
        ctrl_adata = self.ctrl_adata[np.random.randint(0, len(self.ctrl_adata), num_samples), :].copy()
        ctrl_adata = ctrl_adata[:, ctrl_adata.var['ensembl_id'].isin(self.token_dict.keys())]
        gene_tokens = ctrl_adata.var['ensembl_id'].map(lambda x: self.token_dict.get(x, -1)).values
        symbol2tokens = {symbol: gene_tokens[idx] for idx, symbol in enumerate(ctrl_adata.var['gene_symbol'])}
        x = np.zeros((num_samples, NUM_GENES), dtype=np.float32)
        for i in range(num_samples):
            ctrl_row = ctrl_adata.layers['normalized'].getrow(i)
            gene_id = gene_tokens[ctrl_row.indices].tolist()
            gene_expr = ctrl_row.data.tolist()
            x[i, gene_id] = gene_expr
        adata = sc.AnnData(X=x, var=GENE_LIST)
        pert_gene_id = [symbol2tokens[gene] for gene in pert_gene.split('_') if gene != 'control']
        adata.obs['pert'] = [pert_gene_id] * len(adata)
        dataset = InferenceDataset(adata, pert=True)
        predictions = self.inference(self.model, dataset, batch_size, do_tqdm=do_tqdm)[:num_samples]
        if return_mean:
            return predictions.mean(axis=0)

        return predictions

    def plot_perturbation(self, pert_gene, num_samples=300):
        ctrl_mean = np.ravel(self.ctrl_adata.layers['normalized'].mean(axis=0))
        gene_index = [GENE_LIST.index.tolist().index(gene) for gene in self.ctrl_adata.var['ensembl_id']]
        pred = np.ravel(self.predict(pert_gene, num_samples=num_samples))[gene_index] - ctrl_mean
        truth = self.adata[self.adata.obs.condition == pert_gene].layers['normalized'] - ctrl_mean

        genes = self.ctrl_adata.uns['top_non_dropout_de_20'][pert_gene]
        de_idx = [self.ctrl_adata.var_names.tolist().index(gene) for gene in genes]
        pred = pred[de_idx]
        truth = truth[:, de_idx]
        truth = np.asarray(truth)

        plot_box_perturbation(truth, pred, pert_gene, genes)

    def reverse_perturbation(self, split_info, num_samples=30):
        # 设置split信息
        self.adata.obs['split'] = 'control'
        for pert in split_info['pert_train']:
            self.adata.obs.loc[self.adata.obs['condition'] == pert, 'split'] = 'train'
        for pert in split_info['pert_val']:
            self.adata.obs.loc[self.adata.obs['condition'] == pert, 'split'] = 'val'
        for pert in split_info['pert_test']:
            self.adata.obs.loc[self.adata.obs['condition'] == pert, 'split'] = 'test'

        # 所有condition进行抽样预测
        gene_index = [GENE_LIST.index.tolist().index(gene) for gene in self.ctrl_adata.var['ensembl_id']]
        pert_list = self.adata.obs['condition'].unique().tolist()
        pert_list.remove('control')
        perturbation_results = {}
        for pert in tqdm.tqdm(pert_list, desc='Calculating Reverse Perturbation'):
            perturbation_results[pert] = self.predict(pert, num_samples=num_samples, return_mean=False)[:, gene_index]
        perturbation_results_np = []
        for pert in sorted(perturbation_results.keys()):
            perturbation_results_np.append(perturbation_results[pert])
        perturbation_results_np = np.concatenate(perturbation_results_np, axis=0)
        index = faiss.IndexFlatL2(perturbation_results_np.shape[1])
        index.add(perturbation_results_np)
        index2condition = {}
        current_idx = 0
        for pert in sorted(perturbation_results.keys()):
            num_cells = perturbation_results[pert].shape[0]
            for i in range(current_idx, current_idx + num_cells):
                index2condition[i] = pert
            current_idx += num_cells

        # 获取test的扰动
        query = []
        ground_truth = []
        test_adata = self.adata[self.adata.obs['split'] == 'test']
        for cond in test_adata.obs['condition'].unique():
            cond_adata = test_adata[test_adata.obs['condition'] == cond]
            query.extend(cond_adata.layers['normalized'].todense())
            ground_truth.extend([cond] * len(cond_adata))
        query = np.concatenate(query)

        # 查询
        results = {}
        for k in range(1, 16):
            results[k] = {}
            D, I = index.search(query, k)
            df = pd.DataFrame(I).replace(index2condition)
            df['ground_truth'] = ground_truth
            aggr_pred = []
            ground_truth_short = []
            for gt in np.unique(ground_truth):
                values = df[df['ground_truth'] == gt].loc[:, list(range(k))].values.flatten()
                unique, counts = np.unique(values, return_counts=True)
                ind = np.argpartition(-counts, kth=k)[:k]
                aggr_pred.append(np.expand_dims(unique[ind], 0))
                ground_truth_short.append(gt)
            df_aggr = pd.DataFrame(np.concatenate(aggr_pred))
            df_aggr['ground_truth'] = ground_truth_short
            pred = df_aggr.values[:, :k]
            truth = df_aggr.values[:, -1]
            count = 0
            for i in range(len(truth)):
                if truth[i] in pred[i, :]:
                    count += 1
            results[k]['2/2'] = count
            count = 0
            for i in range(len(truth)):
                g0, g1 = truth[i].split('_')
                found_one = False
                for j in pred[i, :]:
                    if not found_one and (g0 in j or g1 in j):
                        found_one = True
                        count += 1
            results[k]['1/2'] = count
            if self.accelerator.is_main_process:
                print(k, '\t', results[k]['1/2'], results[k]['2/2'])
                if k == 1:
                    print(df_aggr)
                if k == 3:
                    print(df_aggr)


if __name__ == '__main__':
    # 基因扰动预测对照组
    ctrl_adata_path = '/mnt/g/data/finetune/gene_perturbation/norman/processed_reverse/norman_reverse_ctrl.h5ad'
    ctrl_adata = sc.read_h5ad(ctrl_adata_path)
    adata_path = '/mnt/g/data/finetune/gene_perturbation/norman/processed_reverse/norman_reverse.h5ad'
    adata = sc.read_h5ad(adata_path)

    # 数据集加载
    # dataset_path = '/mnt/g/data/finetune/gene_perturbation/norman/processed/norman_dataset/'
    # dataset = load_from_disk(dataset_path)
    # test_adata = dataset_to_adata_perturbation(dataset['test'], ctrl_adata)
    test_adata = ['AHR_FEV', 'AHR_KLF1', 'BCL2L11_BAK1', 'CDKN1B_CDKN1A', 'CDKN1C_CDKN1B', 'CEBPB_OSR2',
                  'CEBPE_RUNX1T1', 'DUSP9_ETS2', 'DUSP9_KLF1', 'DUSP9_MAPK1', 'DUSP9_SNAI1', 'ETS2_IGDCC3',
                  'ETS2_IKZF3', 'ETS2_PRTG', 'FOSB_CEBPB', 'FOSB_CEBPE', 'FOSB_PTPN12', 'FOSB_UBASH3B', 'FOXA1_FOXL2',
                  'FOXA1_HOXB9', 'FOXA3_FOXA1', 'FOXA3_FOXF1', 'FOXF1_FOXL2', 'FOXF1_HOXB9', 'IGDCC3_MAPK1',
                  'IGDCC3_ZBTB25', 'KLF1_BAK1', 'KLF1_FOXA1', 'MAP2K3_IKZF3', 'MAP2K6_IKZF3', 'MAPK1_IKZF3',
                  'MAPK1_PRTG', 'PLK4_STIL', 'PTPN12_OSR2', 'SGK1_S1PR2', 'SGK1_TBX3', 'TBX3_TBX2', 'TGFBR2_IGDCC3',
                  'TGFBR2_PRTG', 'TMSB4X_BAK1', 'UBASH3B_OSR2', 'ZBTB10_DLX2', 'ZBTB10_PTPN12', 'ZBTB10_SNAI1',
                  'ZC3HAV1_HOXC13', 'CNN1_UBASH3A', 'MAPK1_TGFBR2', 'ZNF318_FOXL2', 'FOXL2_MEIS1', 'UBASH3B_PTPN9',
                  'CEBPE_PTPN12', 'MAP2K6_SPI1', 'CEBPE_SPI1', 'RHOXF2_SET', 'ETS2_CEBPE', 'FEV_CBFA2T3', 'SAMD1_ZBTB1',
                  'LYL1_IER5L', 'KLF1_CEBPA', 'CEBPE_KLF1', 'TGFBR2_ETS2', 'CBL_PTPN9', 'FOXA3_HOXB9', 'CDKN1C_CDKN1A',
                  'DUSP9_IGDCC3', 'DUSP9_PRTG', 'FOSB_IKZF3', 'FOSB_OSR2', 'FOXA1_FOXF1', 'IGDCC3_PRTG']

    # 模型加载
    model_args_path = '/home/chr/clm/args/gene_perturbation/model_args.json'
    model_weight_path = '/home/chr/clm/output_ablation/trainer_output_gene_perturbation/trainer_output_norman_reverse/model.safetensors'
    with open(model_args_path, 'r') as f:
        model_args = json.load(f)
    # 基因-GO图参数
    graph_args = model_args['graph']
    graph_args['nx_graph'] = pickle.load(open(graph_args['nx_graph'], 'rb'))
    graph_args['gene_id_dict'] = json.load(open(graph_args['gene_id_dict'], 'r'))
    graph_args['go_id_dict'] = json.load(open(graph_args['go_id_dict'], 'r'))
    graph = GoGraph(**graph_args)
    # 模型参数
    model = GoFormerForGenePerturbation(graph=graph, **model_args['model'])
    model.load_state_dict(load_file(model_weight_path))

    # 结果处理
    token_dict_path = '/home/chr/clm/data/token/gene_id2token.json'
    result_processor = GenePerturbationProcessor(model=model, test_adata=test_adata, ctrl_adata=ctrl_adata, adata=adata,
                                                 token_dict_path=token_dict_path, batch_size=32)

    ###############################
    # # 数据集加载
    # dataset_path = '/mnt/g/data/finetune/gene_imputation/pbmc5k/processed/pbmc5k_0.3_dataset/'
    # dataset = load_from_disk(dataset_path)
    # adata = dataset_to_adata_imputation(dataset['test'])
    #
    # # 模型加载
    # model_args_path = '/home/chr/clm/args/gene_imputation/model_args.json'
    # model_weight_path = '/home/chr/clm/output_ablation/trainer_output_gene_imputation/trainer_output_pbmc5k_0.3/model.safetensors'
    # with open(model_args_path, 'r') as f:
    #     model_args = json.load(f)
    # # 基因-GO图参数
    # graph_args = model_args['graph']
    # graph_args['nx_graph'] = pickle.load(open(graph_args['nx_graph'], 'rb'))
    # graph_args['gene_id_dict'] = json.load(open(graph_args['gene_id_dict'], 'r'))
    # graph_args['go_id_dict'] = json.load(open(graph_args['go_id_dict'], 'r'))
    # graph = GoGraph(**graph_args)
    # # 模型参数
    # model = GoFormerForGeneImputation(graph=graph, **model_args['model'])
    # model.load_state_dict(load_file(model_weight_path))
    #
    # # 结果处理
    # result_processor = GeneImputationResultProcessor(model=model, adata=adata, batch_size=32)

    ###############################
    # 数据集加载
    # dataset_path = '/mnt/g/data/finetune/cell_type_annotation/macparland/processed/macparland_dataset/'
    # dataset = load_from_disk(dataset_path)
    # adata = dataset_to_adata_annotation(dataset['test'])
    #
    # # 模型加载
    # model_args_path = '/home/chr/clm/args/cell_type_annotation/model_args.json'
    # model_weight_path = '/home/chr/clm/output_ablation/trainer_output_cell_type_annotation/trainer_output_macparland/model.safetensors'
    # with open(model_args_path, 'r') as f:
    #     model_args = json.load(f)
    # # 基因-GO图参数
    # graph_args = model_args['graph']
    # graph_args['nx_graph'] = pickle.load(open(graph_args['nx_graph'], 'rb'))
    # graph_args['gene_id_dict'] = json.load(open(graph_args['gene_id_dict'], 'r'))
    # graph_args['go_id_dict'] = json.load(open(graph_args['go_id_dict'], 'r'))
    # graph = GoGraph(**graph_args)
    # # 模型参数
    # model = GoFormerForCellTypeAnnotation(graph=graph, **model_args['model'])
    # model.load_state_dict(load_file(model_weight_path))
    #
    # label_map_path = '/mnt/g/data/finetune/cell_type_annotation/macparland/processed/macparland_label_mapping.json'
    # with open(label_map_path, 'r') as f:
    #     label_map = json.load(f)
    # output_path = '/home/chr/clm/utils'
    #
    # # 结果处理
    # result_processor = CellTypeAnnotationResultProcessor(model=model, adata=adata, label_map=label_map,
    #                                                      output_path=output_path, batch_size=32)
