#!/usr/bin/env python3
"""GOFormer 细胞类型分类：五组消融独立微调、验证和测试。
直接修改顶部配置后运行；每个文件均包含完整任务流程，不依赖另一个任务脚本。
沿用原ablation_model、JSON、数据和各组预训练权重，不重新预训练。
默认五组消融×一个随机种子，保留嵌入词表兼容及进度条同一行刷新。
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("WANDB_DISABLED", "true")
import argparse, codecs, copy, csv, gc, hashlib, inspect, json, math, pickle, random, subprocess, sys, traceback
from functools import partial
from pathlib import Path

# ==================== 只需修改本配置区 ====================
PROJECT_ROOT = Path("/home/shishulin/clm")
project_name = "ms"
OUTPUT_ROOT = os.path.join(PROJECT_ROOT / "output_ablation/ablation_cell_type_annotation", project_name, f"ablation_output_{project_name}")
#CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints"


CHECKPOINTS_ROOT = Path("/mnt/g/model")

SEEDS = [42]                           # 多次实验：[42, 43, 44]
VARIANTS = ["no_graph", "no_transformer", "random_graph", "no_moco", "no_mgem"]
# 如需完整模型作第六组：VARIANTS.append("full")
RUN_TASKS = ["annotation"]  # 本文件只运行细胞类型分类
FAIL_FAST = False                      # 单组失败记录后继续；最终会返回非零退出码
NO_GRAPH_MAX_GENES = 2048              # 每个细胞按表达量取最多2048个基因

# 指向各自预训练输出根目录/指定 checkpoint 目录/单个 model.safetensors。
# 下面是根据截图填写的目录示例；请按实际绝对路径修改。
PRETRAIN_ROOT = PROJECT_ROOT / "output_ablation"
CHECKPOINTS = {
    "no_graph": CHECKPOINTS_ROOT / "trainer_output-nograph",
    "no_transformer": CHECKPOINTS_ROOT / "trainer_output-notransformer",
    "random_graph": CHECKPOINTS_ROOT / "trainer_output-random",
    "no_moco": CHECKPOINTS_ROOT / "trainer_output-nocl",
    "no_mgem": CHECKPOINTS_ROOT / "trainer_output-nomask",
    #"full": CHECKPOINTS_ROOT / "trainer_output_500k",
}
# 读取generate_random_graph.py生成的{"go_graph_state": ..., "generation": ...}。
# 同一随机图应贯穿对应预训练和微调；本脚本只微调，不重新生成图或预训练。
RANDOM_GRAPH_FILE = PROJECT_ROOT / "data/graph/random_graph_seed42/random_graph.pkl"
# 对应 generate_random_graph.py 的完整图状态；不传给GoGraph构造器重新过滤。
# 图种子42与下游SEEDS独立；对应的预训练权重也应使用同一张图。

# 每个条目对应一个原 training_args.json / model_args.json；可增加多个数据集。
# 每个数据集使用自己的训练与模型JSON；路径沿用上传脚本。
TASKS = {"annotation": [dict(name=project_name,
        training_args=PROJECT_ROOT / "args/cell_type_annotation/training_args_highacc.json",
        model_args=PROJECT_ROOT / "args/cell_type_annotation/model_args_highacc.json")]}
# 分类数据沿用 gene_id/gene_expr 及 cell_type（或label）列。
# 可在条目中设置 trainer_overrides=dict(num_train_epochs=..., learning_rate=...)。
# ========================================================
NAMES = {"no_graph": "w/o Graph", "no_transformer": "w/o Transformer",
         "random_graph": "Random Graph", "no_moco": "w/o MoCo", "no_mgem": "w/o MGEM", "full": "GOFormer"}


def read_json(path):
    with open(path, encoding="utf-8") as f: return json.load(f)


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows: return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def forward_output(pipe, log):
    """按字节转发输出，保留tqdm的回车刷新及跨块UTF-8字符。"""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while block := pipe.read(4096):
        text = decoder.decode(block)
        sys.stdout.write(text); sys.stdout.flush()
        log.write(text); log.flush()
    tail = decoder.decode(b"", final=True)
    if tail:
        sys.stdout.write(tail); sys.stdout.flush(); log.write(tail); log.flush()


def fresh_dir(base):
    base = Path(base); base.parent.mkdir(parents=True, exist_ok=True)
    i = 1
    while True:
        out = base.with_name(f"{base.name}_{i}")
        try: out.mkdir(); return out
        except FileExistsError: i += 1


def checkpoint_file(path):
    """根目录已保存的最终模型优先；否则读取 best，再选最大编号 checkpoint。"""
    p = Path(path).expanduser().resolve()
    if p.is_file():
        if p.suffix != ".safetensors": raise ValueError(f"仅支持 safetensors：{p}")
        return p
    if not p.is_dir(): raise FileNotFoundError(f"预训练路径不存在：{p}")
    if (p / "model.safetensors").is_file(): return p / "model.safetensors"
    state = p / "trainer_state.json"
    if state.exists():
        best = read_json(state).get("best_model_checkpoint")
        if best:
            for b in (Path(best), p / Path(best).name):
                if (b / "model.safetensors").is_file(): return (b / "model.safetensors").resolve()
    children = sorted((x for x in p.glob("checkpoint-*") if x.name[11:].isdigit()
                       and (x / "model.safetensors").is_file()), key=lambda x: int(x.name[11:]))
    if children: return children[-1] / "model.safetensors"
    raise FileNotFoundError(f"没有 model.safetensors：{p}；分片权重请先合并。")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def load_runtime():
    global np, torch, nn, F, Trainer, TrainingArguments
    global DatasetDict, load_from_disk, load_file
    global GeneIDEmbedding, ExpressionEmbedding, GlobalPooling
    global GraphConv, init_weights, GoGraph

    import sys
    from pathlib import Path

    # 将项目根目录 /home/shishulin/clm 加入模块搜索路径
    project_root = str(PROJECT_ROOT.resolve())
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    from datasets import DatasetDict, load_from_disk
    from safetensors.torch import load_file
    from transformers import Trainer, TrainingArguments

    from ablation_model.graph import GoGraph
    from ablation_model.model_cell_type_annotation import (
        GeneIDEmbedding,
        ExpressionEmbedding,
        GlobalPooling,
        GraphConv,
        init_weights,
    )

def graph_from_final_nx(nx_graph, num_genes):
    """复用原图类的最终转换步骤；不重新过滤、改边、排序或采样。"""
    import networkx as nx
    if not nx.is_directed_acyclic_graph(nx_graph): raise ValueError("Random Graph 必须是有向无环图。")
    missing = [i for i in range(num_genes) if i not in nx_graph]
    if missing:
        sample = [repr(n) for n in list(nx_graph.nodes)[:8]]
        raise ValueError(
            f"当前图缺少 {len(missing)}/{num_genes} 个整数gene token；"
            f"缺失示例={missing[:8]}，图节点示例={sample}。\n"
            "RANDOM_GRAPH_FILE 必须指向随机图预训练实际使用的最终图。"
            "普通原始图可能仍使用基因名称，不能直接当作最终随机图。"
            "请在原预训练环境导出 {'go_graph_state': vars(graph)}，"
            "保留实际使用的节点编号和前向/反向边，不在微调时重新随机生成。"
        )
    g = GoGraph.__new__(GoGraph); g.nx_graph = nx_graph
    g.pyg_graph, g.node_map_index, g.index_map_node = g._GoGraph__trans2pyg(nx_graph)
    for rev, tag in ((False, "forward"), (True, "backward")):
        src, dst, edge = g._GoGraph__generate_layer_info(g.pyg_graph, rev)
        setattr(g, f"nodes_src_{tag}", src); setattr(g, f"nodes_dst_{tag}", dst); setattr(g, f"edge_index_{tag}", edge)
    g.graph_size = g.pyg_graph.num_nodes; g.graph_layers = len(g.nodes_src_forward)
    g.gene_indices = [g.node_map_index[i] for i in range(num_genes)]
    g.go_indices = sorted(set(range(g.graph_size)) - set(g.gene_indices))
    g.target_indices = sorted(g.node_map_index[n] for n in nx_graph if nx_graph.out_degree(n) == 0)
    g.gene_num, g.go_num, g.target_num = num_genes, len(g.go_indices), len(g.target_indices)
    return g


def load_random_graph(path, num_genes):
    """读取预训练实际图；兼容原model.graph与ablation_model.graph的类名差异。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"未找到预训练最终随机图：{path}；请从原随机图预训练过程导出。")
    with open(path, "rb") as f: obj = pickle.load(f)
    generation = copy.deepcopy(obj.get("generation", {})) if isinstance(obj, dict) else {}
    if isinstance(obj, dict) and "graph" in obj: obj = obj["graph"]
    required = ("graph_size", "graph_layers", "gene_indices", "go_indices", "target_indices",
                "gene_num", "go_num", "nodes_src_forward", "nodes_dst_forward", "edge_index_forward",
                "nodes_src_backward", "nodes_dst_backward", "edge_index_backward")
    if isinstance(obj, dict) and "go_graph_state" in obj:
        state = obj["go_graph_state"]
        if not isinstance(state, dict): raise ValueError("go_graph_state必须是vars(graph)导出的字典。")
        absent = [key for key in required if key not in state]
        if absent: raise ValueError(f"随机图状态不完整，缺少：{absent}。请导出完整vars(graph)。")
        g = GoGraph.__new__(GoGraph); g.__dict__.update(state)
    elif all(hasattr(obj, key) for key in required):
        # 原GoGraph可能来自model.graph；复制状态以复用当前类的get_layer_info接口。
        g = GoGraph.__new__(GoGraph); g.__dict__.update(vars(obj))
    elif isinstance(obj, dict):
        raise ValueError("不支持的随机图字典格式；请使用generate_random_graph.py生成的random_graph.pkl。")
    else:
        g = graph_from_final_nx(obj, num_genes)
    if int(g.gene_num) != num_genes or len(g.gene_indices) != num_genes:
        raise ValueError(f"随机图基因数={g.gene_num}，当前模型num_genes={num_genes}；请核对同一预训练词表。")
    genes, gos = list(map(int, g.gene_indices)), list(map(int, g.go_indices))
    if len(set(genes)) != num_genes or len(gos) != int(g.go_num) or len(set(gos)) != int(g.go_num) or set(genes) & set(gos):
        raise ValueError("随机图gene/GO索引重复、重叠或数量不匹配；请重新导出预训练最终图。")
    indices = genes + gos + list(map(int, g.target_indices))
    if not indices or min(indices) < 0 or max(indices) >= int(g.graph_size):
        raise ValueError("随机图节点索引超出graph_size范围。")
    if set(genes) | set(gos) != set(range(int(g.graph_size))):
        raise ValueError("随机图gene/GO索引没有完整覆盖图节点。")
    g._random_graph_generation = generation
    if generation:
        print(f"随机图生成方法：{generation.get('method')} | 图种子：{generation.get('seed')}", flush=True)
    print(f"已加载保存的随机图：{path} | gene={g.gene_num}, GO={g.go_num}；保留原边及节点顺序。", flush=True)
    return g


def make_graph(ma, variant, num_genes, random_file):
    if variant == "no_graph": return None
    if variant == "random_graph": return load_random_graph(random_file, num_genes)
    a = copy.deepcopy(ma["graph"])
    with open(a["nx_graph"], "rb") as f: a["nx_graph"] = pickle.load(f)
    for k in ("gene_id_dict", "go_id_dict"): a[k] = read_json(a[k])
    g = GoGraph(**a)
    if g.gene_num != num_genes: raise ValueError("图的 gene_num 与模型不一致。")
    return g


def define_classes():
    class Backbone(nn.Module):
        def __init__(self, num_genes, d_model, heads, gat_layers, transformer_layers,
                     dropout, init_range, graph, variant, task, max_genes):
            super().__init__(); self.graph = graph; self.variant = variant; self.task = task
            self.max_genes = max_genes; self.num_genes = num_genes
            if max_genes < 1: raise ValueError("NO_GRAPH_MAX_GENES 必须 >= 1")
            self.dropout = nn.Dropout(dropout)
            self.gene_embedding = GeneIDEmbedding(num_genes, d_model)
            self.expr_encoder = ExpressionEmbedding(d_model)
            if variant != "no_graph":
                self.go_embedding = GeneIDEmbedding(graph.go_num, d_model)
                self.graph_encoder = GraphConv(graph, d_model, heads, gat_layers)
            if variant != "no_transformer":
                enc = nn.TransformerEncoderLayer(d_model, heads, d_model * 4, dropout,
                    activation="gelu", batch_first=True, norm_first=True)
                self.transformer = nn.TransformerEncoder(enc, transformer_layers)
            if variant != "no_graph": self.graph_decoder = GraphConv(graph, d_model, heads, gat_layers, reverse=True)
            self.final_norm = nn.LayerNorm(d_model); self.pooling = GlobalPooling(d_model, dropout)
            if variant == "no_graph": del self.pooling.go_pool
            self.apply(partial(init_weights, init_range=init_range))

        def forward(self, values):
            ids = None
            if self.variant == "no_graph":
                n = values.shape[1]; k = min(self.max_genes, n)
                # 仅分类：每个细胞取表达量最高的基因，保持全局token编号。
                ids = torch.argsort(values, dim=1, descending=True, stable=True)[:, :k]
                v = values.gather(1, ids); gid = self.gene_embedding.emb(ids)
                x = self.expr_encoder(v); x = self.dropout(x + gid.to(x.dtype))
                x = self.final_norm(self.transformer(x))
                w = torch.softmax(self.pooling.gene_pool(x).squeeze(-1), dim=-1)
                cell = self.pooling.out((x * w.unsqueeze(-1)).sum(1))
                return x, cell, ids
            x = self.expr_encoder(values)
            x = self.dropout(x + self.gene_embedding()[:self.num_genes].to(x.dtype)); b, _, d = x.shape
            z = torch.zeros((b, self.graph.graph_size, d), device=values.device, dtype=x.dtype)
            z[:, self.graph.gene_indices] = x
            z[:, self.graph.go_indices] = self.go_embedding().to(x.dtype)
            z = self.graph_encoder(z)
            if self.variant != "no_transformer":
                z[:, self.graph.target_indices] = self.transformer(z[:, self.graph.target_indices])
            z = self.graph_decoder(z)
            z = self.final_norm(z); x = z[:, self.graph.gene_indices]
            cell = self.pooling(x, z[:, self.graph.go_indices])
            return x, cell, ids

    class TaskModel(nn.Module):
        def __init__(self, graph, variant, task, max_genes, num_genes=21936, d_model=512, heads=8,
                     gat_layers=2, transformer_layers=12, dropout=0.02, init_range=0.02, num_classes=None):
            super().__init__(); self.task = task
            self.go_former = Backbone(num_genes, d_model, heads, gat_layers, transformer_layers,
                                      dropout, init_range, graph, variant, task, max_genes)
            if not num_classes or num_classes < 2: raise ValueError("注释模型需 num_classes >= 2")
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

        def forward(self, gene_expr, **kwargs):
            genes, cell, ids = self.go_former(gene_expr)
            logits = self.head(cell)
            return dict(logits=logits, gene_indices=ids)

    class Collator:
        def __init__(self, num_genes, task, **kwargs): self.num_genes = num_genes; self.task = task
        def __call__(self, examples):
            expr = torch.zeros(len(examples), self.num_genes)

            for i, e in enumerate(examples):
                ids = torch.as_tensor(e["gene_id"], dtype=torch.long)
                val = torch.as_tensor(e["gene_expr"], dtype=torch.float32)
                if len(ids) != len(val) or (ids.numel() and (ids.min() < 0 or ids.max() >= self.num_genes)):
                    raise ValueError("gene_id/gene_expr 长度或token范围错误。")
                if not torch.isfinite(val).all(): raise ValueError("gene_expr 有NaN/Inf。")
                expr[i, ids] = val

            label = torch.as_tensor([e["cell_type"] if "cell_type" in e else e["label"] for e in examples], dtype=torch.long)
            return dict(gene_expr=expr, label=label)

    class AblationTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            out = model(inputs["gene_expr"]); pred = out["logits"]; target = inputs["label"]
            loss = F.cross_entropy(pred, target)
            result = dict(loss=loss, logits=pred)
            return (loss, result) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad(), self.compute_loss_context_manager():
                loss, out = self.compute_loss(model, inputs, return_outputs=True)
            loss = loss.detach().mean()
            if prediction_loss_only: return loss, None, None
            return loss, out["logits"].detach(), inputs["label"].detach()
    return TaskModel, Collator, AblationTrainer


def classification_metrics(pred):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    logits, y = pred; yp = np.asarray(logits).argmax(-1)
    result = dict(accuracy=float(accuracy_score(y, yp)))
    for avg in ("macro", "weighted"):
        for name, fn in (("f1", f1_score), ("precision", precision_score), ("recall", recall_score)):
            result[f"{name}_{avg}"] = float(fn(y, yp, average=avg, zero_division=0))
    return result


def load_backbone(model, path, variant, out_dir):
    weights = load_file(str(path), device="cpu"); target = model.go_former.state_dict(); state = {}
    for key, value in weights.items():
        for prefix in ("module.", "_orig_mod."): key = key.removeprefix(prefix)
        if key.startswith("go_former."): state[key[len("go_former."):]] = value
    if not state: raise ValueError("checkpoint 不含 go_former.* backbone 参数。")
    # 兼容末尾多一个token的预训练词表；输入和图仍使用原num_genes个基因。
    # 前提：下游gene token与预训练前num_genes行一一对应，不在这里重排编号。
    adaptation = None
    key = "gene_embedding.emb.weight"
    if key in state and key in target:
        src, dst = state[key], target[key]
        if src.shape == (dst.shape[0] + 1, dst.shape[1]):
            model.go_former.gene_embedding.emb = nn.Embedding(
                src.shape[0], src.shape[1]
            ).to(device=dst.device, dtype=dst.dtype)
            target = model.go_former.state_dict()
            adaptation = dict(key=key, old_shape=list(dst.shape), new_shape=list(src.shape),
                              input_num_genes=model.go_former.num_genes,
                              gene_rows="0..num_genes-1; trailing token retained but not used")
            print(f"基因嵌入词表扩展：{dst.shape[0]} → {src.shape[0]}；输入基因数不变。", flush=True)
    missing = sorted(set(target) - set(state)); unexpected = sorted(set(state) - set(target))
    allowed = ("graph_encoder.", "graph_decoder.", "go_embedding.", "pooling.go_pool.") if variant == "no_graph" else (("transformer.",) if variant == "no_transformer" else ())
    wrong_extra = [k for k in unexpected if not k.startswith(allowed)]
    wrong_shape = {k: [list(state[k].shape), list(target[k].shape)] for k in target.keys() & state.keys() if state[k].shape != target[k].shape}
    log = dict(checkpoint=str(path), missing=missing, ignored_removed_parameters=unexpected,
               shape_mismatch=wrong_shape, embedding_adaptation=adaptation)
    save_json(out_dir / "backbone_load.json", log)
    if missing or wrong_extra or wrong_shape:
        raise RuntimeError(f"backbone不匹配，不能用随机参数掩盖：missing={missing[:8]}, unexpected={wrong_extra[:8]}, shape={wrong_shape}")
    model.go_former.load_state_dict({k: state[k] for k in target}, strict=True)
    print(f"已严格加载backbone {len(target)}项；忽略已移除模块 {len(unexpected)}项。", flush=True)


def training_arguments(cfg, job, task, variant):
    a = copy.deepcopy(cfg["trainer"]); a.update(job.get("trainer_overrides", {}))
    a.update(output_dir=job["output_dir"], seed=job["seed"], data_seed=job["seed"], report_to="none",
             label_names=["label"], remove_unused_columns=False, save_safetensors=True)
    a["do_eval"] = True; a["prediction_loss_only"] = False
    a["batch_eval_metrics"] = False
    accepted = inspect.signature(TrainingArguments).parameters
    if "eval_strategy" in accepted and "evaluation_strategy" in a: a["eval_strategy"] = a.pop("evaluation_strategy")
    if "evaluation_strategy" in accepted and "eval_strategy" in a: a["evaluation_strategy"] = a.pop("eval_strategy")
    if "batch_eval_metrics" not in accepted: a.pop("batch_eval_metrics")
    return TrainingArguments(**a)


def save_classification(out, result, ds, model_args, title):
    from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scores = np.asarray(result.predictions); y = np.asarray(result.label_ids).astype(int); yp = scores.argmax(1)
    labels = list(range(model_args["num_classes"]))
    np.savez_compressed(out / "test_predictions.npz", y_true=y, y_pred=yp, logits=scores)
    report = classification_report(y, yp, labels=labels, digits=6, zero_division=0)
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    dic = classification_report(y, yp, labels=labels, output_dict=True, zero_division=0)
    write_csv(out / "classification_report.csv", [dict(label=k, **v) for k, v in dic.items() if isinstance(v, dict)])
    cm = confusion_matrix(y, yp, labels=labels)
    write_csv(out / "confusion_matrix.csv", [dict(true_label=i, **{str(j): int(v) for j, v in enumerate(row)}) for i, row in enumerate(cm)])
    fig, ax = plt.subplots(figsize=(10, 9)); im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    ax.set_xticks(labels); ax.set_yticks(labels); ax.set_xticklabels(labels, rotation=90)
    fig.colorbar(im, ax=ax); fig.tight_layout()
    for ext in ("png", "pdf", "svg"): fig.savefig(out / f"confusion_matrix.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dict(test_balanced_accuracy=float(balanced_accuracy_score(y, yp)))


def worker(job_path):
    load_runtime(); TaskModel, Collator, AblationTrainer = define_classes()
    job = read_json(job_path); task = job["task"]; variant = job["variant"]
    if task != "annotation": raise ValueError("本文件只支持细胞类型分类任务。")
    out = Path(job["output_dir"]); seed_all(job["seed"])
    # 禁止Transformer eval快速路径物化全基因 NxN 注意力，交给原生SDPA执行。
    if variant == "no_graph" and hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    cfg, ma = read_json(job["training_args"]), read_json(job["model_args"])
    ds = load_from_disk(cfg["dataset"])
    if not isinstance(ds, DatasetDict) or not all(k in ds for k in ("train", "val", "test")):
        raise ValueError("数据必须是独立的 DatasetDict(train/val/test)，不自动重新划分。")
    for split in ("train", "val", "test"):
        required = {"gene_id", "gene_expr"}
        if required - set(ds[split].column_names): raise ValueError(f"{split}缺列：{required-set(ds[split].column_names)}")
        if not len(ds[split]): raise ValueError(f"{split}为空。")
    mcfg = dict(ma["model"]); num_genes = int(mcfg.get("num_genes", 21936))
    if int(cfg["collator"].get("num_genes", num_genes)) != num_genes: raise ValueError("collator与model的num_genes不一致。")
    for split in ds:
        col = "cell_type" if "cell_type" in ds[split].column_names else "label"
        y = np.asarray(ds[split][col])
        if not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= mcfg["num_classes"]:
            raise ValueError(f"{split}标签不在[0,num_classes)整数范围内。")
    graph = make_graph(ma, variant, num_genes, job["random_graph_file"])
    model = TaskModel(graph=graph, variant=variant, task=task, max_genes=NO_GRAPH_MAX_GENES, **mcfg)
    load_backbone(model, job["checkpoint"], variant, out)
    args = training_arguments(cfg, job, task, variant)
    trainer = AblationTrainer(model=model, args=args, data_collator=Collator(num_genes, task),
        train_dataset=ds["train"], eval_dataset=ds["val"],
        compute_metrics=classification_metrics)
    meta = dict(job, dataset=cfg["dataset"], split_sizes={k: len(ds[k]) for k in ("train", "val", "test")},
                model_args=mcfg, training_args=args.to_dict(), parameters=sum(p.numel() for p in model.parameters()),
                gene_embedding_vocab_size=model.go_former.gene_embedding.emb.num_embeddings,
                random_graph_generation=getattr(graph, "_random_graph_generation", None),
                no_graph_max_genes=NO_GRAPH_MAX_GENES,
                versions=dict(torch=torch.__version__, transformers=sys.modules["transformers"].__version__))
    save_json(out / "experiment.json", meta)
    print(f"\n{job['dataset_name']} | {NAMES[variant]} | seed={job['seed']} | {meta['split_sizes']}\n{out}", flush=True)
    train = trainer.train(); trainer.save_model(str(out)); trainer.save_state()
    save_json(out / "train_metrics.json", train.metrics)
    write_csv(out / "training_log.csv", trainer.state.log_history)
    result = trainer.predict(ds["test"], metric_key_prefix="test")
    metrics = dict(result.metrics)
    metrics.update(save_classification(out, result, ds, mcfg, f"{job['dataset_name']} - {NAMES[variant]}"))
    metrics = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}
    save_json(out / "test_metrics.json", metrics)
    (out / "test_results.txt").write_text("\n".join(f"{k}: {v}" for k, v in metrics.items()), encoding="utf-8")
    row = dict(task=task, dataset=job["dataset_name"], variant=variant, variant_name=NAMES[variant],
               seed=job["seed"], status="ok", output_dir=str(out), best_model_checkpoint=trainer.state.best_model_checkpoint, **metrics)
    save_json(out / "result.json", row); print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
    del trainer, model, graph; gc.collect(); torch.cuda.empty_cache()


def summarize(root, rows):
    write_csv(root / "summary.csv", rows)
    for task in RUN_TASKS:
        keys = ("test_accuracy", "test_f1_macro")
        groups = {}
        for r in rows:
            if r["task"] == task and r["status"] == "ok": groups.setdefault((r["dataset"], r["variant"]), []).append(r)
        records = []
        for (data, variant), group in groups.items():
            row = dict(dataset=data, variant=NAMES[variant], successful_runs=len(group))
            for k in keys:
                v = [r[k] for r in group if r.get(k) is not None]
                if not v: row.update({k+"_mean": None, k+"_std": None}); continue
                mean = sum(v)/len(v); sd = math.sqrt(sum((x-mean)**2 for x in v)/(len(v)-1)) if len(v)>1 else None
                row.update({k+"_mean": mean, k+"_std": sd})
            records.append(row)
        write_csv(root / f"{task}_mean_std.csv", records)


def main():
    if not SEEDS or len(SEEDS) != len(set(SEEDS)): raise ValueError("SEEDS须非空且不重复。")
    if not VARIANTS or len(VARIANTS) != len(set(VARIANTS)) or set(VARIANTS)-set(NAMES): raise ValueError("VARIANTS无效或重复。")
    if not RUN_TASKS or len(RUN_TASKS) != len(set(RUN_TASKS)) or set(RUN_TASKS)-set(TASKS): raise ValueError("RUN_TASKS无效或重复。")
    errors, files, hashes = [], {}, {}
    for v in VARIANTS:
        try:
            files[v] = str(checkpoint_file(CHECKPOINTS[v])); hashes[v] = sha256(files[v])
        except Exception as e: errors.append(f"{NAMES[v]}: {e}")
    if len(set(hashes.values())) != len(hashes): errors.append("至少两组消融权重内容完全相同，请提供各自预训练得到的权重。")
    if "random_graph" in VARIANTS and not Path(RANDOM_GRAPH_FILE).is_file():
        errors.append(f"缺少预训练时的随机图：{RANDOM_GRAPH_FILE}。请导出该图，不可微调时重新随机生成。")
    for task in RUN_TASKS:
        for data in TASKS[task]:
            for key in ("training_args", "model_args"):
                if not Path(data[key]).is_file(): errors.append(f"缺少配置：{data[key]}")
    if errors: raise RuntimeError("运行前检查未通过：\n" + "\n".join(errors))
    root = fresh_dir(OUTPUT_ROOT); rows = []
    save_json(root / "run_config.json", dict(variants=VARIANTS, seeds=SEEDS, tasks=TASKS,
        checkpoints=files, checkpoint_sha256=hashes, random_graph_file=str(RANDOM_GRAPH_FILE),
        random_graph_sha256=sha256(RANDOM_GRAPH_FILE) if "random_graph" in VARIANTS else None,
        no_graph_max_genes=NO_GRAPH_MAX_GENES))
    for task in RUN_TASKS:
        for data in TASKS[task]:
            if Path(data["name"]).name != data["name"]: raise ValueError("数据集name不可包含路径分隔符。")
            for variant in VARIANTS:
                for seed in SEEDS:
                    out = fresh_dir(root / task / data["name"] / f"{variant}_seed{seed}")
                    job = dict(task=task, dataset_name=data["name"], variant=variant, seed=seed,
                        output_dir=str(out), training_args=str(data["training_args"]), model_args=str(data["model_args"]),
                        trainer_overrides=data.get("trainer_overrides", {}), checkpoint=files[variant],
                        checkpoint_sha256=hashes[variant], random_graph_file=str(RANDOM_GRAPH_FILE))
                    save_json(out / "job.json", job)
                    env = dict(os.environ, PYTHONHASHSEED=str(seed))
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(out / "job.json")]
                    print(f"\n开始 {task}/{data['name']}/{NAMES[variant]}/seed={seed}\n{out}", flush=True)
                    with open(out / "run.log", "w", encoding="utf-8") as log:
                        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            bufsize=0, env=env)
                        try:
                            forward_output(p.stdout, log)
                            code = p.wait()
                        except KeyboardInterrupt:
                            p.terminate(); p.wait(); raise
                    if code == 0 and (out / "result.json").is_file(): row = read_json(out / "result.json")
                    else:
                        row = dict(task=task, dataset=data["name"], variant=variant, variant_name=NAMES[variant],
                                   seed=seed, status="failed", exit_code=code, output_dir=str(out))
                        save_json(out / "result.json", row)
                    rows.append(row); summarize(root, rows)
                    if row["status"] != "ok" and FAIL_FAST: raise RuntimeError(f"实验失败，见 {out/'run.log'}")
    print(f"\n完成：{sum(r['status']=='ok' for r in rows)}/{len(rows)}，汇总：{root/'summary.csv'}", flush=True)
    if any(r["status"] != "ok" for r in rows): raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--worker", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        try: worker(a.worker)
        except Exception: traceback.print_exc(); raise SystemExit(1)
    else: main()
