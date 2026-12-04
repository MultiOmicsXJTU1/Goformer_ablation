from collections import Counter

import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import tqdm
from matplotlib import pyplot as plt, gridspec, patches
from matplotlib.lines import Line2D
from pylab import mpl
from scipy.sparse import csr_matrix
from scipy.stats import gaussian_kde

mpl.rcParams["font.sans-serif"] = ["SimSun", "Arial", "sans-serif"]
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams["axes.unicode_minus"] = False


def format_count(count):
    if count >= 1e6:
        return f"{count / 1e6:.1f}M"
    elif count >= 1e3:
        return f"{count / 1e3:.1f}K"
    return str(int(count))


def translate_to_chinese(text):
    dictionary = {
        'brain': '脑',  # 器官
        'blood': '血液',
        'heart': '心脏',
        'lung': '肺',
        'liver': '肝脏',
        'breast': '乳腺',
        'eye': '眼睛',
        'normal': '正常',  # 疾病
        'covid-19': '新冠肺炎',
        'dementia': '痴呆',
        'glioblastoma': '胶质母细胞瘤'
    }
    return dictionary.get(text.lower(), text)


def plot_donut(ax, df, donut_name='Distribution'):
    """
    绘制环图
    """
    colors = plt.get_cmap('Set3').colors
    wedges, texts = ax.pie(
        df['count'],
        startangle=140,
        colors=colors,
        wedgeprops=dict(width=0.45),
    )

    # 防重叠
    min_y_dist = 0.25
    y_history_left = []
    y_history_right = []

    for i, p in enumerate(wedges):
        if df['count'].iloc[i] >= 1_000_000:
            ang = (p.theta2 - p.theta1) / 2. + p.theta1
            y = np.sin(np.deg2rad(ang))
            x = np.cos(np.deg2rad(ang))

            # 防重叠，与同侧已有的标注过近则向上（下）推移
            target_y = 1.1 * y
            side_history = y_history_left if x < 0 else y_history_right
            side_history.sort(reverse=True if y > 0 else False)
            for prev_y in side_history:
                if abs(target_y - prev_y) < min_y_dist:
                    target_y = prev_y + (min_y_dist if y > 0 else -min_y_dist)
                else:
                    break
            side_history.append(target_y)

            label = f"{translate_to_chinese(df.index[i])}\n({format_count(df['count'].iloc[i])})"

            ax.annotate(
                label,
                xy=(x, y),
                xytext=(1.35 * np.sign(x), target_y),
                horizontalalignment="left" if x > 0 else "right",
                verticalalignment='center',
                multialignment='center',
                fontsize=12,
                fontfamily='sans-serif',
                fontweight='bold',
                arrowprops=dict(
                    arrowstyle='-',
                    connectionstyle=f"angle,angleA=0,angleB=-90,rad=3",
                    color='#AAAAAA',
                    lw=0.8
                )
            )

    ax.text(0, 0, donut_name, ha='center', va='center', fontsize=16, fontweight='extra bold')
    ax.axis('equal')


# ========================================
# 主图绘制
# ========================================
def plot_dataset_distribution(dataset):
    """
    绘制细胞分布图
    """
    # 统计每个组织和疾病的数量
    tissue_distribution = Counter()
    disease_distribution = Counter()
    for split in dataset.keys():
        column_data = dataset[split].select_columns(['tissue_general', 'disease', 'cell_type'])
        for i in tqdm.tqdm(range(0, len(column_data), 50000), desc='Calculating Datasets Distribution'):
            batch = column_data[i: i + 50000]
            tissue_distribution.update(batch['tissue_general'])
            disease_distribution.update(batch['disease'])
    tissue_df = pd.DataFrame.from_dict(tissue_distribution, orient='index', columns=['count'])
    disease_df = pd.DataFrame.from_dict(disease_distribution, orient='index', columns=['count'])

    # 保留前45种细胞，构造AnnData
    val_df = dataset['val'].select_columns(['cell_type']).to_pandas()
    filtered_df = val_df[val_df['cell_type'] != 'unknown']
    filtered_df = filtered_df[filtered_df['cell_type'].str.len() <= 42]
    filtered_cell_type = filtered_df.value_counts().head(80).index.tolist()
    filtered_cell_type = [ct[0] for ct in filtered_cell_type]
    filtered_indices = val_df[val_df['cell_type'].isin(filtered_cell_type)].index.tolist()
    sampled_dataset = dataset['val'].select(filtered_indices).select_columns(['gene_id', 'gene_expr', 'cell_type'])
    x = np.zeros((len(sampled_dataset), 21936))
    cell_type = []
    for i in tqdm.tqdm(range(0, len(sampled_dataset)), desc='Creating AnnData'):
        x[i, sampled_dataset['gene_id'][i]] = sampled_dataset['gene_expr'][i]
        cell_type.append(sampled_dataset['cell_type'][i])
    adata = sc.AnnData(csr_matrix(x), obs=pd.DataFrame({'cell_type': cell_type}))
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)

    # 绘制环图
    fig = plt.figure(figsize=(16, 14), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 2.2], hspace=0.2, wspace=0.05)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)  # 紧凑布局

    ax0 = fig.add_subplot(gs[0, 0])
    plot_donut(ax0, tissue_df, '器官')
    ax1 = fig.add_subplot(gs[0, 1])
    plot_donut(ax1, disease_df, '疾病')

    # 绘制UMAP图
    cell_types = sorted(adata.obs['cell_type'].unique())
    palette = list(sc.pl.palettes.vega_20_scanpy) + list(sc.pl.palettes.godsnot_102)
    color_dict = {ct: palette[i % len(palette)] for i, ct in enumerate(cell_types)}
    ax2 = fig.add_subplot(gs[1, 0])
    sc.pl.umap(
        adata,
        color='cell_type',
        ax=ax2,
        show=False,
        size=8,
        alpha=0.4,
        palette=color_dict,
        frameon=False,
        legend_loc=None,
        title=''
    )
    for collection in ax2.collections:
        collection.set_rasterized(True)
    # 绘制图例
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis('off')
    handles = [Line2D(
        [0],
        [0],
        marker='o',
        color='w',
        markerfacecolor=color_dict[ct],
        markersize=10,
        label=ct,
        linestyle=None
    ) for ct in cell_types]
    ax3.legend(
        handles=handles,
        loc='center',
        frameon=False,
        ncol=2,
        fontsize=10,
        handletextpad=0.2,
        columnspacing=0.5
    )

    fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.05)
    plt.savefig("dataset_distribution_pie_chart.svg", bbox_inches='tight', pad_inches=0.02, format='svg', dpi=300)


def plot_confusion_matrix(cm, labels, save_path):
    """
    绘制混淆矩阵图
    """
    plt.figure(figsize=(10, 8), dpi=300)
    sns.heatmap(cm, annot=True, fmt='.2f', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.tight_layout()
    plt.savefig(save_path, format='svg', dpi=300)


def plot_sankey(counts, labels, save_path):
    """
    绘制桑基图
    """
    colors_palette = px.colors.qualitative.Plotly
    color_map = {label: colors_palette[i % len(colors_palette)] for i, label in enumerate(sorted(set(labels)))}
    node_colors = [color_map[label] for label in labels]
    link_colors = [color_map[labels[source]] for source in counts['source']]

    def hex_to_rgba(hex_color, alpha=0.4):
        hex_color = hex_color.lstrip('#')
        r, g, b = tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        return f'rgba({r}, {g}, {b}, {alpha})'

    link_colors = [hex_to_rgba(color) for color in link_colors]

    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels,
            color=node_colors
        ),
        link=dict(
            source=counts['source'],
            target=counts['target'],
            value=counts['count'],
            color=link_colors
        )
    )])
    fig.update_layout(width=1000, height=800, margin=dict(l=50, r=50, t=50, b=50))
    fig.write_image(save_path, format='svg')


def plot_umap(adata, use_rep, columns, save_path):
    """
    绘制UMAP图
    """
    plt.figure(figsize=(10, 8), dpi=300)
    sc.pp.neighbors(adata, use_rep=use_rep)
    sc.tl.umap(adata, spread=5.0)

    all_categories = set()
    for col in columns:
        all_categories.update(adata.obs[col].unique())
    all_categories = sorted(all_categories)
    palette = list(sc.pl.palettes.vega_20_scanpy) + list(sc.pl.palettes.godsnot_102)
    color_dict = {cat: palette[i % len(palette)] for i, cat in enumerate(all_categories)}

    axes = sc.pl.umap(adata, color=columns, wspace=0.2, hspace=0.3, size=20, ncols=1, show=False, palette=color_dict)
    for ax in axes:
        for collection in ax.collections:
            collection.set_rasterized(True)
    plt.tight_layout()
    plt.savefig(save_path, format='svg', dpi=300, bbox_inches='tight')


def plot_bar(df):
    """
    绘制柱状图
    """
    min_val = df['value'].min()
    max_val = df['value'].max()
    y_start = max(0, min_val - 0.1)
    y_end = min(1.0, max_val * 1.1)

    plt.figure(figsize=(12, 6), dpi=300)
    sns.barplot(x='dataset', y='value', hue='model', data=df, palette='tab10')
    plt.ylim(y_start, y_end)
    plt.tight_layout()
    plt.savefig('bar.svg', format='svg', dpi=300)


def plot_box(df):
    """
    绘制箱线图
    """
    plt.figure(figsize=(12, 12))
    sns.boxplot(data=df, x='dataset', y='value', hue='model', showfliers=False)
    plt.tight_layout()
    plt.savefig('box.svg', format='svg', dpi=300)


def plot_box_perturbation(truth, pred, pert_gene, genes):
    sns.set_theme(style="ticks", rc={"axes.facecolor": (0, 0, 0, 0)}, font_scale=1.5)

    plt.figure(figsize=[16.5, 5.5])
    plt.title(pert_gene)
    plt.boxplot(truth, showfliers=False, medianprops=dict(linewidth=0))

    x_coords = np.arange(1, len(genes) + 1)
    plt.scatter(x_coords, pred, color="red", label='GOFormer')

    plt.axhline(0, linestyle="dashed", color="green")

    ax = plt.gca()
    ax.xaxis.set_ticklabels(genes, rotation=90)

    plt.legend(loc='upper right', fontsize=12, facecolor='white')
    plt.ylabel("基因扰动变化量", labelpad=10)
    plt.tick_params(axis="x", which="major", pad=5)
    plt.tick_params(axis="y", which="major", pad=5)
    sns.despine()

    plt.savefig(f'plot_{pert_gene}.svg', format='svg', bbox_inches="tight")


def plot_density_scatter(df, x_col, y_col):
    """
    绘制密度散点图
    """
    # 计算点的密度
    x = df[x_col].values
    y = df[y_col].values
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    z = (z - z.min()) / (z.max() - z.min())
    idx = z.argsort()
    x_sorted, y_sorted, z_sorted = x[idx], y[idx], z[idx]

    # 绘制散点图
    fig, ax = plt.subplots(figsize=(7, 7))
    scatter = ax.scatter(x_sorted, y_sorted, c=z_sorted, s=2,
                         cmap='viridis', edgecolor='none',
                         rasterized=True, alpha=0.8)
    cbar = plt.colorbar(scatter, ax=ax)

    # 绘制对角线 y = x
    max_val = max(x.max(), y.max())
    ax.plot([0, max_val], [0, max_val],
            'r--', lw=1.5, label='y = x', alpha=0.7)

    # 设置坐标轴等比例
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)

    plt.tight_layout()
    plt.savefig('density_scatter.svg', dpi=300, format='svg')


def plot_reverse_perturbation_heatmap(split_info, top1_prediction=None):
    """
    绘制反向扰动预测热图
    """
    train_conditions = split_info['pert_train']
    val_conditions = split_info['pert_val']
    test_conditions = split_info['pert_test']
    all_genes = set()
    for cond in train_conditions + val_conditions + test_conditions:
        all_genes.update(cond.split('_'))
    all_genes = sorted(all_genes)
    df = pd.DataFrame(
        np.full((len(all_genes), len(all_genes)), 'Unseen'), index=all_genes, columns=all_genes
    )

    def mark_conditions(conditions, label):
        for cond in conditions:
            genes = cond.split('_')
            if len(genes) == 1:
                df.loc[genes[0], genes[0]] = label
            else:
                df.loc[genes[0], genes[1]] = label
                df.loc[genes[1], genes[0]] = label

    mark_conditions(train_conditions, 'Train')
    mark_conditions(val_conditions, 'Valid')
    mark_conditions(test_conditions, 'Test')

    plt.figure(figsize=(12, 10))
    value_to_int = {j: i for i, j in enumerate(['Unseen', 'Train', 'Valid', 'Test'])}
    n = len(value_to_int)
    cmap = sns.color_palette("light:slateblue", as_cmap=True)
    matrix = np.triu(df.values, 1)
    ax = sns.heatmap(df.replace(value_to_int), cmap=mpl.colors.ListedColormap(cmap(np.linspace(0, 1, 4))),
                     linewidths=0.05, mask=matrix)

    if top1_prediction:
        for pred in top1_prediction:
            pred_genes = pred.split('_')
            gene1 = pred_genes[0]
            gene2 = pred_genes[1] if len(pred_genes) > 1 else pred_genes[0]
            idx1 = all_genes.index(gene1)
            idx2 = all_genes.index(gene2)
            row_idx = max(idx1, idx2)
            col_idx = min(idx1, idx2)
            rect = patches.Rectangle((col_idx, row_idx), 1, 1, fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)
            legend_box = patches.Patch(edgecolor='red', fill=False, lw=3, label='Top-1预测命中')
            ax.legend(handles=[legend_box], loc='upper right', frameon=True, fontsize=12, handlelength=1, handleheight=1)

    ax.tick_params(axis='y', rotation=0)
    ax.tick_params(axis='x', rotation=90)
    colorbar = ax.collections[0].colorbar
    r = colorbar.vmax - colorbar.vmin
    colorbar.set_ticks([colorbar.vmin + r / n * (0.5 + i) for i in range(n)])
    colorbar.set_ticklabels(list(value_to_int.keys()))
    plt.savefig('reverse_perturbation.svg', format='svg', dpi=300)


def plot_reverse_perturbation_line(df, model_a, model_b):
    color_red = '#8a3336'
    color_blue = '#345a8b'

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(
        df['top_k'],
        df[f'{model_a}_1/2'],
        marker='o', markersize=4,
        linestyle='-',
        color=color_red,
        linewidth=1,
        label=f'{model_a} 1/2命中率'
    )
    ax.plot(
        df['top_k'],
        df[f'{model_a}_2/2'],
        marker='s', markersize=4,
        linestyle='--',
        color=color_red,
        linewidth=1,
        label=f'{model_a} 2/2命中率'
    )
    ax.plot(
        df['top_k'],
        df[f'{model_b}_1/2'],
        marker='o', markersize=4,
        linestyle='-',
        color=color_blue,
        linewidth=1,
        label=f'{model_b} 1/2命中率'
    )
    ax.plot(
        df['top_k'],
        df[f'{model_b}_2/2'],
        marker='s', markersize=4,
        linestyle='--',
        color=color_blue,
        linewidth=1,
        label=f'{model_b} 2/2命中率'
    )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Top K', fontsize=12)
    ax.set_ylabel('命中率', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    ax.legend(loc='lower right', frameon=False, fontsize=12, handlelength=2.5)
    plt.tight_layout()
    plt.savefig('reverse_line.svg', format='svg', dpi=300)


if __name__ == '__main__':
    # import json
    #
    # with open("/mnt/g/data/finetune/gene_perturbation/norman/processed_reverse/norman_reverse_split_info.json",
    #           'r') as f:
    #     split_info = json.load(f)
    # plot_reverse_perturbation_heatmap(split_info, top1_prediction=['FOSB_IKZF3', 'FOXA1_HOXB9', 'IGDCC3_MAPK1'])
    #                 0            1               2   ground_truth
    # 0      CNN1_MAPK1  KLF1_MAP2K6  UBASH3B_ZBTB25     CNN1_MAPK1
    # 1            OSR2   FOSB_IKZF3           IKZF3     FOSB_IKZF3
    # 2  UBASH3B_ZBTB25  KLF1_MAP2K6           PTPN9   FOSB_UBASH3B
    # 3           IKZF3  KLF1_TGFBR2     FOXF1_HOXB9    FOXA1_HOXB9
    # 4    IGDCC3_MAPK1       IGDCC3   TGFBR2_IGDCC3   IGDCC3_MAPK1
    # 5     KLF1_MAP2K6   MAPK1_PRTG  UBASH3B_ZBTB25     MAPK1_PRTG
    # 6  UBASH3B_ZBTB25  KLF1_TGFBR2          IGDCC3  UBASH3B_PTPN9

    df = pd.DataFrame(columns=['top_k', 'goformer_1/2', 'goformer_2/2', 'scgpt_1/2', 'scgpt_2/2'])
    df['top_k'] = np.arange(1, 16)
    df['goformer_1/2'] = [0.657142857, 0.8, 0.857142857, 0.885714286, 0.942857143, 0.942857143, 0.971428571, 1, 1, 1, 1,
                          1, 1, 1, 1]
    df['goformer_2/2'] = [0.4, 0.542857143, 0.6, 0.657142857, 0.685714286, 0.714285714, 0.771428571, 0.8, 0.828571429,
                          0.857142857, 0.885714286, 0.914285714, 0.971428571, 0.971428571, 0.971428571]
    df['scgpt_1/2'] = [0.4, 0.571428571, 0.628571429, 0.657142857, 0.828571429, 0.828571429, 0.885714286, 0.971428571,
                       1, 1, 1, 1, 1, 1, 1]
    df['scgpt_2/2'] = [0.142857143, 0.171428571, 0.2, 0.314285714, 0.371428571, 0.428571429, 0.4, 0.457142857,
                       0.485714286, 0.542857143, 0.542857143, 0.6, 0.657142857, 0.657142857, 0.657142857]
    plot_reverse_perturbation_line(df, 'goformer', 'scgpt')
