"""Train the complete KCAL model and select a checkpoint by validation MAE."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import torch
import yaml
from tensorboardX import SummaryWriter

from core.dataset import MMDataLoader
from core.metric import MetricsTop
from core.scheduler import get_scheduler
from core.utils import AverageMeter, dict_to_namespace, setup_seed, to_serializable
from models import build_model


ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the complete KCAL model.")
    parser.add_argument("--config_file", default="configs/mosi.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu_id", type=int, default=None, help="CUDA device index; -1 selects CPU.")
    parser.add_argument("--data_path", help="Override dataset.dataPath.")
    parser.add_argument("--knowledge_tokens_path", help="Override the cached knowledge PT file.")
    parser.add_argument("--knowledge_path", help="Override raw knowledge JSON (also disable cached-token mode).")
    parser.add_argument("--bert_pretrained", help="Hugging Face encoder id or local encoder directory.")
    return parser.parse_args(argv)


def load_config(options):
    path = Path(options.config_file).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for key in ("seed", "gpu_id"):
        value = getattr(options, key)
        if value is not None:
            config["base"][key] = value
    if options.knowledge_path and options.knowledge_tokens_path:
        raise ValueError("Choose either --knowledge_path or --knowledge_tokens_path.")
    overrides = {
        "dataPath": options.data_path,
        "knowledge_path": options.knowledge_path,
        "knowledge_tokens_path": options.knowledge_tokens_path,
    }
    for key, value in overrides.items():
        if value is not None:
            config["dataset"][key] = value
    if options.knowledge_path:
        config["dataset"]["use_precomputed_tokens"] = False
    elif options.knowledge_tokens_path:
        config["dataset"]["use_precomputed_tokens"] = True
    if options.bert_pretrained:
        config["model"]["bert_pretrained"] = options.bert_pretrained
    for section, keys in (("base", ("ckpt_root", "log_root")),
                          ("dataset", ("dataPath", "knowledge_path", "knowledge_tokens_path"))):
        for key in keys:
            value = Path(config[section][key]).expanduser()
            config[section][key] = str(value if value.is_absolute() else ROOT / value)
    encoder = config["model"]["bert_pretrained"]
    if encoder.startswith(("./", "../", "~")):
        value = Path(encoder).expanduser()
        config["model"]["bert_pretrained"] = str(value if value.is_absolute() else ROOT / value)
    if config["base"]["n_epochs"] < 1:
        raise ValueError("n_epochs must be positive.")
    return config


def run_epoch(model, loader, metrics_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = AverageMeter()
    predictions, labels = [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            visual = batch["vision"].to(device)
            audio = batch["audio"].to(device)
            text = batch["text"].to(device)
            target = batch["labels"]["M"].to(device).view(-1, 1)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(
                visual, audio, text, knowledge_dict=batch.get("knowledge"),
                knowledge_tokens=batch.get("knowledge_tokens"),
            )
            loss = torch.nn.functional.mse_loss(output, target)
            if training:
                loss.backward()
                optimizer.step()
            losses.update(loss.item(), visual.size(0))
            predictions.append(output.detach().cpu())
            labels.append(target.detach().cpu())
    if not predictions:
        raise ValueError("Cannot evaluate an empty split.")
    return {
        "loss": losses.value_avg,
        "metrics": to_serializable(metrics_fn(torch.cat(predictions), torch.cat(labels))),
    }


def train_model(args, config, device):
    setup_seed(args.base.seed)
    run_name = f"{args.base.project_name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    log_dir = Path(args.base.log_root) / run_name
    checkpoint_dir = Path(args.base.ckpt_root) / run_name
    # Run outputs must stay inside this checkout.
    for directory in (log_dir, checkpoint_dir):
        directory.resolve().relative_to(ROOT.resolve())
        directory.mkdir(parents=True, exist_ok=False)
    with (log_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    model = build_model(args).to(device)
    loaders = MMDataLoader(args)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.base.lr, weight_decay=args.base.weight_decay,
    )
    scheduler = get_scheduler(optimizer, args)
    metrics_fn = MetricsTop().get_metrics(args.dataset.datasetName)
    result = {
        "model": "KCAL", "config": config,
        "start_time": datetime.now().isoformat(), "epochs": [],
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    best_mae, stale_epochs = float("inf"), 0
    patience = getattr(args.base, "early_stop_patience", None)
    if patience is not None and patience < 1:
        raise ValueError("early_stop_patience must be positive when set.")
    results_file = log_dir / "training_results.json"
    writer = SummaryWriter(logdir=str(log_dir))
    try:
        for epoch in range(1, args.base.n_epochs + 1):
            record = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"]}
            record["train"] = run_epoch(model, loaders["train"], metrics_fn, device, optimizer)
            record["valid"] = run_epoch(model, loaders["valid"], metrics_fn, device)
            record["test"] = run_epoch(model, loaders["test"], metrics_fn, device)
            valid_mae = float(record["valid"]["metrics"]["MAE"])
            if not math.isfinite(valid_mae):
                raise ValueError(f"Non-finite validation MAE at epoch {epoch}.")
            if valid_mae < best_mae:
                best_mae, stale_epochs = valid_mae, 0
                result["best_val_mae_results"] = {
                    "epoch": epoch, "validation": record["valid"]["metrics"],
                    "test": record["test"]["metrics"],
                }
                torch.save({
                    "epoch": epoch, "model": "KCAL", "config": config,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_valid_mae": best_mae,
                    "test_metrics": record["test"]["metrics"],
                }, checkpoint_dir / "best_model.pth")
            else:
                stale_epochs += 1
            result["epochs"].append(record)
            result["total_epochs"] = epoch
            result["best_validation_mae"] = best_mae
            for split in ("train", "valid", "test"):
                writer.add_scalar(f"{split}/loss", record[split]["loss"], epoch)
                for name, value in record[split]["metrics"].items():
                    writer.add_scalar(f"{split}/{name}", value, epoch)
            results_file.write_text(json.dumps(to_serializable(result), indent=2), encoding="utf-8")
            print(f"Epoch {epoch}: valid MAE={valid_mae:.4f}, best={best_mae:.4f}", flush=True)
            print(f"Test metrics: {record['test']['metrics']}", flush=True)
            scheduler.step()
            if patience is not None and stale_epochs >= patience:
                print(f"Early stopping after {stale_epochs} epochs without validation improvement.")
                break
        result["end_time"] = datetime.now().isoformat()
        results_file.write_text(json.dumps(to_serializable(result), indent=2), encoding="utf-8")
    finally:
        writer.close()
    print(f"Test metrics at best validation MAE: {result['best_val_mae_results']}")
    print(f"Results: {results_file}")
    return result


def main(argv=None):
    options = parse_args(argv)
    config = load_config(options)
    args = dict_to_namespace(config)
    gpu_id = args.base.gpu_id
    if gpu_id >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")
    print(f"Training KCAL on {device}")
    train_model(args, config, device)


if __name__ == "__main__":
    main()
