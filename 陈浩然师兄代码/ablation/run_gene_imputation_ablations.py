#!/usr/bin/env python3
"""GOFormer 基因表达数据插补：五组消融独立微调、验证和测试。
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
#OUTPUT_ROOT = PROJECT_ROOT / "output_ablation/five_ablations_imputation"
OUTPUT_ROOT = os.path.join(PROJECT_ROOT / "output_ablation/ablation_cell_type_annotation", project_name, f"ablation_output_{project_name}")

CHECKPOINTS_ROOT = Path("/mnt/g/model")

SEEDS = [42]                           # 多次实验：[42, 43, 44]
VARIANTS = ["no_graph", "no_transformer", "random_graph", "no_moco", "no_mgem"]
# 如需完整模型作第六组：VARIANTS.append("full")
RUN_TASKS = ["imputation"]  # 本文件只运行基因表达数据插补
FAIL_FAST = False                      # 单组失败记录后继续；最终会返回非零退出码
NO_GRAPH_MAX_GENES = 2048              # 去图分支训练随机采样；评估使用全基因
NO_GRAPH_IMPUTATION_EVAL_BATCH = 1     # 插补推理使用全基因，控制显存占用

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
# 必须是 Random Graph 预训练实际使用的 GoGraph 对象或最终处理好的 networkx 图。
# 权重文件不保存图拓扑，不能从权重恢复随机图，也不能在微调时重新随机生成。
RANDOM_GRAPH_FILE = PROJECT_ROOT / "data/graph/graph.pkl"

# 每个条目对应一个原 training_args.json / model_args.json；可增加多个数据集。
# 每个数据集使用自己的训练与模型JSON；路径沿用上传脚本。
TASKS = {"imputation": [dict(name="gene_imputation",
        training_args=PROJECT_ROOT / "args/gene_imputation/training_args.json",
        model_args=PROJECT_ROOT / "args/gene_imputation/model_args.json")]}
# 注意：30%缺失应在插补数据生成时固定；此处沿用 gene_id/gene_expr/gt_id/gt_expr 数据。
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
    if not all(i in nx_graph for i in range(num_genes)):
        raise ValueError("随机图必须包含所有 gene token 0..num_genes-1；请导出预训练最终图。")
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


def make_graph(ma, variant, num_genes, random_file):
    if variant == "no_graph": return None
    if variant == "random_graph":
        with open(random_file, "rb") as f: obj = pickle.load(f)
        if isinstance(obj, dict) and "graph" in obj: obj = obj["graph"]
        g = obj if isinstance(obj, GoGraph) else graph_from_final_nx(obj, num_genes)
        # 原 GraphConv 缓存属模型而非图；若图对象携带额外缓存则不参与使用。
        if g.gene_num != num_genes: raise ValueError("随机图 gene_num 与模型不一致。")
        return g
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
                # 仅插补：训练随机采样，验证/测试使用全基因。
                if self.training and k < n:
                    ids = torch.randperm(n, device=values.device)[:k].sort().values
                    v = values[:, ids]; gid = self.gene_embedding.emb(ids)
                else:
                    v = values; gid = self.gene_embedding()[:n]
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
            w = torch.softmax(self.pooling.gene_pool(x).squeeze(-1), dim=-1)
            cell = self.pooling.out((x * w.unsqueeze(-1)).sum(1))
            return x, cell, ids

    class TaskModel(nn.Module):
        def __init__(self, graph, variant, task, max_genes, num_genes=21936, d_model=512, heads=8,
                     gat_layers=2, transformer_layers=12, dropout=0.02, init_range=0.02, num_classes=None):
            super().__init__(); self.task = task
            self.go_former = Backbone(num_genes, d_model, heads, gat_layers, transformer_layers,
                                      dropout, init_range, graph, variant, task, max_genes)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))

        def forward(self, gene_expr, **kwargs):
            genes, cell, ids = self.go_former(gene_expr)
            logits = self.head(genes).squeeze(-1)
            return dict(logits=logits, gene_indices=ids)

    class Collator:
        def __init__(self, num_genes, task, **kwargs): self.num_genes = num_genes; self.task = task
        def __call__(self, examples):
            expr = torch.zeros(len(examples), self.num_genes)
            label = torch.zeros_like(expr); mask = torch.zeros_like(expr, dtype=torch.bool)
            for i, e in enumerate(examples):
                ids = torch.as_tensor(e["gene_id"], dtype=torch.long)
                val = torch.as_tensor(e["gene_expr"], dtype=torch.float32)
                if len(ids) != len(val) or (ids.numel() and (ids.min() < 0 or ids.max() >= self.num_genes)):
                    raise ValueError("gene_id/gene_expr 长度或token范围错误。")
                if not torch.isfinite(val).all(): raise ValueError("gene_expr 有NaN/Inf。")
                expr[i, ids] = val
                gt = torch.as_tensor(e["gt_id"], dtype=torch.long)
                target = torch.as_tensor(e["gt_expr"], dtype=torch.float32)
                if len(gt) != len(target) or (gt.numel() and (gt.min() < 0 or gt.max() >= self.num_genes)):
                    raise ValueError("gt_id/gt_expr 长度或token范围错误。")
                if not torch.isfinite(target).all(): raise ValueError("gt_expr 有NaN/Inf。")
                label[i, gt] = target; mask[i, gt] = True
                expr[i, gt] = 0  # 隐藏插补目标，零表达目标仍参与评价。
            return dict(gene_expr=expr, label=label, mask=mask)

    class AblationTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            out = model(inputs["gene_expr"]); pred = out["logits"]; target = inputs["label"]
            mask = inputs["mask"]; ids = out["gene_indices"]
            if ids is not None: target = target[:, ids]; mask = mask[:, ids]
            if not mask.any(): raise ValueError("当前批次选中基因没有插补目标；请增加采样基因数或检查gt_id。")
            loss = F.mse_loss(pred[mask], target[mask])
            result = dict(loss=loss, logits=pred)
            return (loss, result) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad(), self.compute_loss_context_manager():
                loss, out = self.compute_loss(model, inputs, return_outputs=True)
            loss = loss.detach().mean()
            if prediction_loss_only: return loss, None, None
            # 流式统计包含零目标的MAE/RMSE/PCC，不堆积全基因预测矩阵。
            mask = inputs["mask"]; y = inputs["label"].double(); p = out["logits"].double()
            if y.shape != p.shape: raise RuntimeError("评估插补必须使用全基因输出。")
            z = torch.where(mask, y, 0); q = torch.where(mask, p, 0); e = q - z
            stats = torch.stack([mask.sum(1).double(), e.abs().sum(1), (e*e).sum(1),
                z.sum(1), q.sum(1), (z*z).sum(1), (q*q).sum(1), (z*q).sum(1)], dim=1)
            return loss, stats.detach(), torch.zeros(len(y), device=y.device, dtype=torch.long)
    return TaskModel, Collator, AblationTrainer


def regression_metrics(pred):
    a, _ = pred; n, ae, se, sy, sp, sy2, sp2, syp = np.asarray(a, dtype=np.float64).sum(axis=0)
    if n < 1: raise ValueError("评价集没有插补目标。")
    vy, vp = max(0., sy2-sy*sy/n), max(0., sp2-sp*sp/n)
    pcc = float((syp-sy*sp/n)/math.sqrt(vy*vp)) if vy > 0 and vp > 0 and n >= 2 else None
    return dict(mae=float(ae/n), rmse=float(math.sqrt(max(0., se/n))),
                pearson=None if pcc is None else max(-1., min(1., pcc)), target_count=int(n))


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
    if variant == "no_graph": a["per_device_eval_batch_size"] = NO_GRAPH_IMPUTATION_EVAL_BATCH
    if a.get("metric_for_best_model") in ("pcc", "PCC", "eval_pcc"): a["metric_for_best_model"] = "pearson"
    return TrainingArguments(**a)


def worker(job_path):
    load_runtime(); TaskModel, Collator, AblationTrainer = define_classes()
    job = read_json(job_path); task = job["task"]; variant = job["variant"]
    if task != "imputation": raise ValueError("本文件只支持基因表达数据插补任务。")
    out = Path(job["output_dir"]); seed_all(job["seed"])
    # 禁止Transformer eval快速路径物化全基因 NxN 注意力，交给原生SDPA执行。
    if variant == "no_graph" and hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    cfg, ma = read_json(job["training_args"]), read_json(job["model_args"])
    ds = load_from_disk(cfg["dataset"])
    if not isinstance(ds, DatasetDict) or not all(k in ds for k in ("train", "val", "test")):
        raise ValueError("数据必须是独立的 DatasetDict(train/val/test)，不自动重新划分。")
    for split in ("train", "val", "test"):
        required = {"gene_id", "gene_expr", "gt_id", "gt_expr"}
        if required - set(ds[split].column_names): raise ValueError(f"{split}缺列：{required-set(ds[split].column_names)}")
        if not len(ds[split]): raise ValueError(f"{split}为空。")
    mcfg = dict(ma["model"]); num_genes = int(mcfg.get("num_genes", 21936))
    if int(cfg["collator"].get("num_genes", num_genes)) != num_genes: raise ValueError("collator与model的num_genes不一致。")
    graph = make_graph(ma, variant, num_genes, job["random_graph_file"])
    model = TaskModel(graph=graph, variant=variant, task=task, max_genes=NO_GRAPH_MAX_GENES, **mcfg)
    load_backbone(model, job["checkpoint"], variant, out)
    args = training_arguments(cfg, job, task, variant)
    trainer = AblationTrainer(model=model, args=args, data_collator=Collator(num_genes, task),
        train_dataset=ds["train"], eval_dataset=ds["val"],
        compute_metrics=regression_metrics)
    meta = dict(job, dataset=cfg["dataset"], split_sizes={k: len(ds[k]) for k in ("train", "val", "test")},
                model_args=mcfg, training_args=args.to_dict(), parameters=sum(p.numel() for p in model.parameters()),
                gene_embedding_vocab_size=model.go_former.gene_embedding.emb.num_embeddings,
                no_graph_max_genes=NO_GRAPH_MAX_GENES, imputation_metric_scope="gt_id, including zero targets",
                versions=dict(torch=torch.__version__, transformers=sys.modules["transformers"].__version__))
    save_json(out / "experiment.json", meta)
    print(f"\n{job['dataset_name']} | {NAMES[variant]} | seed={job['seed']} | {meta['split_sizes']}\n{out}", flush=True)
    train = trainer.train(); trainer.save_model(str(out)); trainer.save_state()
    save_json(out / "train_metrics.json", train.metrics)
    write_csv(out / "training_log.csv", trainer.state.log_history)
    result = trainer.predict(ds["test"], metric_key_prefix="test")
    metrics = dict(result.metrics)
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
        keys = ("test_mae", "test_rmse", "test_pearson")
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
