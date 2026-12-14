'''
# 完整 baseline
python ablation.py \
  --dataset "/home/xiaoyuchen/goformer/data" \
  --output-dir "./ablation_rsesult/baseline"

# Random Graph
python ablation.py \
  --dataset "/home/xiaoyuchen/goformer/data" \
  --final-go-graph data/graph/random_graph_seed42/random_graph_nx.pkl \
  --output-dir "./ablation_rsesult/random_graph"

# w/o Graph
python ablation.py \
  --variant no_graph \
  --dataset "/home/xiaoyuchen/goformer/data" \
  --output-dir "./ablation_rsesult/wo_graph"

# w/o Transformer
python ablation.py \
  --variant no_transformer \
  --dataset "/home/xiaoyuchen/goformer/data" \
  --output-dir "./ablation_rsesult/no_transformer"

# w/o MoCo，只用 MSE
python ablation.py \
  --objective no_moco \
  --dataset "/home/xiaoyuchen/goformer/data" \
  --output-dir "./ablation_rsesult/no_moco"

# w/o MGEM，只用对比损失
python ablation.py \
  --objective no_mgem \
  --dataset "/home/xiaoyuchen/goformer/data" \
  --output-dir "./ablation_rsesult/no_mgem"
'''

import argparse
import json
from pathlib import Path
from settings import base_folder


def project_path(value):
    return Path(base_folder).expanduser() / Path(value).expanduser()


def main():
    parser = argparse.ArgumentParser(description="Train GOFormer baseline and pretraining ablations.")
    parser.add_argument("--dataset", type=project_path, required=True, help="DatasetDict saved to disk with train and val splits")
    parser.add_argument("--output-dir", type=project_path, required=True)
    parser.add_argument("--model-args", type=project_path, default="args/model_args.json")
    parser.add_argument("--training-args", type=project_path, default="args/training_args.json")
    parser.add_argument("--gene-tokens", type=project_path, help="Override the gene_id2token.json path")
    parser.add_argument("--final-go-graph", type=project_path, help="Optional final, processed original GO graph as a NetworkX pickle")
    parser.add_argument("--batch-size", type=int, help="Override train and eval batch size per GPU")
    parser.add_argument("--max-steps", type=int, help="Limit training steps for a smoke run")
    parser.add_argument("--objective", choices=("full", "no_moco", "no_mgem"), default="full")
    parser.add_argument("--variant", choices=("full", "no_graph", "no_transformer"), default="full")
    args = parser.parse_args()
    if args.variant != "full" and (args.objective != "full" or args.final_go_graph is not None):
        parser.error("Structural ablations use the full objective without a graph replacement")
    if args.variant == "no_graph" and args.gene_tokens is not None:
        parser.error("w/o Graph does not read a graph token file")

    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("--output-dir must be new or empty")
    for name in ("batch_size", "max_steps"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    import pickle

    import torch
    import torch.distributed as dist
    from datasets import DatasetDict, load_from_disk
    from transformers import TrainingArguments, set_seed

    from model.graph import GoGraph
    from model.model import GoFormerForPreTraining
    from trainer.data_collator import GoDataCollator
    from trainer.pretrainer import GoPreTrainer

    class Baseline(GoFormerForPreTraining):
        def _momentum_update(self):
            if self.training:
                super()._momentum_update()

        @torch.no_grad()
        def _dequeue_and_enqueue(self, keys):
            if not self.training:
                return
            if dist.is_initialized():
                keys = self._concat_all_gather(keys)
            keys = keys[-self.k:]
            start = int(self.queue_ptr.item())
            first = min(len(keys), self.k - start)
            self.queue[:, start:start + first] = keys[:first].T
            self.queue[:, :len(keys) - first] = keys[first:].T
            self.queue_ptr[0] = (start + len(keys)) % self.k

    model_config = json.loads(args.model_args.read_text(encoding="utf-8"))
    train_config = json.loads(args.training_args.read_text(encoding="utf-8"))
    model_options = model_config["model"]
    collator_options = train_config["collator"]
    if not collator_options["mlm"] or not 0 < collator_options["mlm_prob"] <= 1:
        parser.error("Baseline requires collator.mlm=true and a positive mlm_prob")
    if collator_options["num_genes"] != model_options["num_genes"]:
        parser.error("Model and collator must use the same num_genes")

    run_name = f"goformer-{args.objective if args.variant == 'full' else args.variant}"
    options = dict(train_config["trainer"])
    options.update(output_dir=str(args.output_dir), run_name=run_name,
                   remove_unused_columns=False, save_safetensors=True, report_to=[])
    options["logging_dir"] = str(args.output_dir / "logs")
    if args.batch_size is not None:
        options.update(per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size)
    if args.max_steps is not None:
        options.update(max_steps=args.max_steps, logging_steps=1, eval_strategy="no",
                       save_strategy="steps", save_steps=args.max_steps, load_best_model_at_end=False)

    training_args = TrainingArguments(**options)
    if training_args.device.type != "cuda":
        parser.error("The repository's cuGraph model requires a CUDA environment")
    set_seed(training_args.seed)

    dataset = load_from_disk(str(args.dataset))
    if not isinstance(dataset, DatasetDict):
        parser.error("--dataset must point to a saved DatasetDict")
    for split in ("train", "val"):
        if split not in dataset or not len(dataset[split]):
            parser.error(f"The dataset must include a non-empty {split} split")
        if not {"gene_id", "gene_expr"}.issubset(dataset[split].column_names):
            parser.error(f"The {split} split must contain gene_id and gene_expr columns")

    graph = None
    if args.variant != "no_graph":
        graph_options = dict(model_config["graph"])
        for key in ("nx_graph", "gene_id_dict", "go_id_dict"):
            if isinstance(graph_options.get(key), str):
                graph_options[key] = str(project_path(graph_options[key]))
        if args.final_go_graph:
            from ablation.generate_random_graph import build_final_graph

            with args.final_go_graph.open("rb") as source:
                graph = build_final_graph(GoGraph, pickle.load(source), model_options["num_genes"])
        else:
            tokens_path = args.gene_tokens or Path(graph_options["gene_id_dict"])
            tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
            if len(tokens) != model_options["num_genes"]:
                parser.error("The gene token vocabulary size differs from model.num_genes")
            graph_options["gene_id_dict"] = tokens
            graph = GoGraph(**graph_options)

    if args.variant == "full":
        model = Baseline(graph=graph, **model_options)
    else:
        from no_graph import build_model

        model = build_model(Baseline, model_options, variant=args.variant, graph=graph)

    trainer = GoPreTrainer(
        model=model,
        type={"full": "all", "no_moco": "mse", "no_mgem": "cl"}[args.objective],
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["val"] if args.max_steps is None else None,
        data_collator=GoDataCollator(**collator_options),
    )
    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    main()
