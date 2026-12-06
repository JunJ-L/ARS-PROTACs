import argparse
import csv
import datetime
import importlib
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
from torch.utils.data import DataLoader

from dataset import PROTACDataset, collater
from train import train
from test import THRESHOLDS, DEFAULT_THRESHOLD

DEFAULT_SEEDS = [42, 44, 46, 48, 50]
BATCH_SIZE = 2
EPOCH = 200
PATIENCE = 30
LEARNING_RATE = 0.0001

MODEL_MODULE = "model"

# Log timezone offset in hours. Default is UTC+8; use 0 for UTC.
LOG_TZ_OFFSET_HOURS = 8

# Random, cold-drug, and cold-target select checkpoints by validation AUROC;
# temporal selects checkpoints by training AUROC (patience=30).
SPLIT_CONFIGS = [
    {
        "name": "random",
        "prefix": "Random_",
        "test_csv": "data/Random_test.csv",
        "test_name": "Random_test",
        "selection_metric": "val_auroc",
    },
    {
        "name": "cold-drug",
        "prefix": "Cold_",
        "test_csv": "data/Cold_test_drug.csv",
        "test_name": "Cold_test_drug",
        "selection_metric": "val_auroc",
    },
    {
        "name": "cold-target",
        "prefix": "Cold_",
        "test_csv": "data/Cold_test_target.csv",
        "test_name": "Cold_test_target",
        "selection_metric": "val_auroc",
    },
    {
        "name": "temporal",
        "prefix": "Temporal_",
        "val_csv": None,  # No separate validation file; checkpoint selection uses train_auroc.
        "test_csv": "data/Temporal_test.csv",  # Held-out 490-sample temporal test set.
        "test_name": "Temporal",
        "selection_metric": "train_auroc",
    },
]

METRIC_KEYS = ["acc", "pre", "recall", "auroc", "aupr", "mcc"]
METRIC_LABELS = {
    "acc": "Accuracy",
    "pre": "Precision",
    "recall": "Recall",
    "auroc": "AUROC",
    "aupr": "AUPR",
    "mcc": "MCC",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _log_now():
    """Return the current time using LOG_TZ_OFFSET_HOURS."""
    tz = datetime.timezone(datetime.timedelta(hours=LOG_TZ_OFFSET_HOURS))
    return datetime.datetime.now(tz)


def get_next_demo_dir():
    """Create and return the next run directory under log/ (log/demo_001, log/demo_002, ...)."""
    log_root = Path("log")
    log_root.mkdir(exist_ok=True)
    max_idx = 0
    for p in log_root.glob("demo_*"):
        suffix = p.name[len("demo_"):]
        if p.is_dir() and suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    demo_dir = log_root / f"demo_{max_idx + 1:03d}"
    demo_dir.mkdir()
    return demo_dir


def _setup_logging(log_path):
    """Direct the root logger to the split-specific Markdown file and return its FileHandler."""
    logger = logging.getLogger()
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    logger.setLevel(logging.INFO)
    return fh


def _finalize_log_header(log_path, start_time, end_time):
    """Insert the end time and duration after the first log line when training completes."""
    duration = end_time - start_time
    total_seconds = int(duration.total_seconds())
    h = total_seconds // 3600
    m = (total_seconds % 3600) // 60
    s = total_seconds % 60

    with open(log_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    insert = [
        f"End time: {end_time:%Y-%m-%d %H:%M:%S}\n",
        f"Duration: {h:d}:{m:02d}:{s:02d}\n",
    ]
    lines[1:1] = insert
    with open(log_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def run_single_model(config, log_dir, seed, epochs=EPOCH, patience=PATIENCE,
                     lr=LEARNING_RATE, batch_size=BATCH_SIZE):
    name = config["name"]
    prefix = config["prefix"]
    test_name = config["test_name"]
    selection_metric = config["selection_metric"]

    seed_dir = Path(log_dir) / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(seed_dir / f"{name}.md")

    start_time = _log_now()
    fh = _setup_logging(log_path)
    logging.info(f"Start time: {start_time:%Y-%m-%d %H:%M:%S}")

    success = False
    best_score = None
    best_epoch = None
    test_metrics = None
    end_time = None

    try:
        # Import the model module before setting the random seed to preserve initialization order.
        mod = importlib.import_module(MODEL_MODULE)
        ESMWrapper = mod.ESMWrapper
        GraphTransformer = mod.GraphTransformer
        Model = mod.Model
        esm_model_name = getattr(mod, "ESM_MODEL_NAME", "esm2_t6_8M_UR50D")
        esm_repr_layer = getattr(mod, "ESM_REPR_LAYER", 6)

        set_seed(seed)

        train_csv = f"data/{prefix}train.csv"
        val_csv = config.get("val_csv", f"data/{prefix}val.csv")
        test_csv = config["test_csv"]

        mol2_dir = "data/mol2_files/"

        print(f"\n{'=' * 80}")
        print(f"  RUNNING: {name} | seed={seed} | selection={selection_metric} | patience={patience}")
        print(f"{'=' * 80}")

        desc_mode = "all"
        train_dataset = PROTACDataset(
            mol2_dir, train_csv, use_descriptors=True, desc_mode=desc_mode,
            esm_model_name=esm_model_name, esm_repr_layer=esm_repr_layer,
        )
        val_dataset = None
        if val_csv is not None:
            val_dataset = PROTACDataset(
                mol2_dir, val_csv, use_descriptors=True, desc_mode=desc_mode,
                esm_model_name=esm_model_name, esm_repr_layer=esm_repr_layer,
            )
        val_len = len(val_dataset) if val_dataset is not None else 0
        print(f"  Train: {len(train_dataset)}  |  Val: {val_len}")

        num_workers = 0
        trainloader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            collate_fn=collater, num_workers=num_workers, pin_memory=False, drop_last=True,
        )
        train_eval_loader = None
        if selection_metric == "train_auroc":
            train_eval_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=False,
                collate_fn=collater, num_workers=num_workers, pin_memory=False, drop_last=False,
            )
        valloader = None
        if val_dataset is not None:
            valloader = DataLoader(
                val_dataset, batch_size=batch_size,
                collate_fn=collater, num_workers=num_workers, pin_memory=False,
            )

        ligase_model = ESMWrapper()
        target_model = ESMWrapper()
        ESM_DIM = 128
        esm_protein_dim = getattr(mod, "ESM_PROTEIN_DIM", 320)

        target_ligand_model = GraphTransformer(num_embeddings=10, dim=ESM_DIM)
        ligase_ligand_model = GraphTransformer(num_embeddings=10, dim=ESM_DIM)
        linker_model = GraphTransformer(num_embeddings=10, dim=ESM_DIM)

        model = Model(
            ligase_ligand_model, ligase_model,
            target_ligand_model, target_model,
            linker_model, dim=esm_protein_dim,
        )

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}")

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"  Device: {device}")
        model = model.to(device)

        demo_name = os.path.basename(str(log_dir))
        if SummaryWriter is not None:
            writer = SummaryWriter(f"runs/{demo_name}/seed_{seed}/{name}")
            print(f"  TensorBoard logging to: runs/{demo_name}/seed_{seed}/{name}")
        else:
            writer = None
            print("  TensorBoard unavailable (tensorboard not installed), skipping")

        # Preserve RNG state because constructing the test dataset must not alter training randomness.
        if val_csv is not None and test_csv == val_csv:
            testloader = valloader
            test_size = len(val_dataset)
            print("  test_csv == val_csv, reusing valloader")
        else:
            rng_state = random.getstate()
            np_rng_state = np.random.get_state()
            torch_rng_state = torch.random.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None

            test_dataset = PROTACDataset(
                mol2_dir, test_csv, use_descriptors=True, desc_mode=desc_mode,
                esm_model_name=esm_model_name, esm_repr_layer=esm_repr_layer,
            )
            test_size = len(test_dataset)
            print(f"  Test: {len(test_dataset)}")
            testloader = DataLoader(
                test_dataset, batch_size=batch_size,
                collate_fn=collater, num_workers=num_workers, pin_memory=False,
            )

            random.setstate(rng_state)
            np.random.set_state(np_rng_state)
            torch.random.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state)

        sep = "=" * 60
        logging.info(sep)
        logging.info(f"  Split      : {name}   [prefix = {prefix}]")
        logging.info(f"  Model      : {MODEL_MODULE}")
        logging.info(f"  Selection  : {selection_metric} (patience={patience})")
        logging.info(f"  Train CSV  : {train_csv}   (N={len(train_dataset)})")
        logging.info(f"  Val   CSV  : {val_csv}   (N={val_len})")
        logging.info(f"  Test  CSV  : {test_csv}   (N={test_size})")
        logging.info(f"  Threshold  : {THRESHOLDS.get(test_name, DEFAULT_THRESHOLD)}")
        logging.info(
            f"  Config     : BATCH={batch_size}  |  EPOCH={epochs}  |  LR={lr:.1e}  |  "
            f"SEED={seed}  |  accum=8  |  patience={patience}"
        )
        logging.info(f"  Device     : {device}")
        logging.info(f"  Params     : total={total_params:,}  |  trainable={trainable_params:,}")
        logging.info(sep)

        model_dir = str(seed_dir / f"{name}-model")
        print(f"  STARTING TRAINING: {name} (seed={seed})\n")

        model, best_score, best_epoch, test_metrics = train(
            model,
            train_loader=trainloader,
            train_eval_loader=train_eval_loader,
            valid_loader=valloader,
            test_loader=testloader,
            device=device,
            writer=writer,
            LOSS_NAME=name,
            epoch=epochs,
            lr=lr,
            accumulation_steps=8,
            patience=patience,
            model_dir=model_dir,
            test_name=test_name,
            random_seed=seed,
            selection_metric=selection_metric,
        )

        if writer is not None:
            writer.close()
        end_time = _log_now()
        success = True
        print(f"\n  DONE: {name} (seed={seed})")
        print(f"{'=' * 80}\n")

    except Exception as e:
        print(f"\n[ERROR] {name} (seed={seed}) failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if success and end_time is not None:
        _finalize_log_header(log_path, start_time, end_time)

    return {
        "split": name,
        "seed": seed,
        "selection_metric": selection_metric,
        "best_selection_score": best_score,
        "best_epoch": best_epoch,
        "metrics": test_metrics,
    }


def aggregate_and_save_results(run_records, log_dir):
    """Save per-run metrics and aggregated mean ± SD summary across seeds."""
    valid_records = [r for r in run_records if r.get("metrics") is not None]
    if not valid_records:
        print("No completed runs to aggregate.")
        return

    per_run_csv = Path(log_dir) / "per_run_metrics.csv"
    with open(per_run_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "seed", "selection_metric", "best_epoch", *METRIC_KEYS])
        for r in valid_records:
            m = r["metrics"]
            writer.writerow([
                r["split"],
                r["seed"],
                r["selection_metric"],
                r["best_epoch"],
                *[f"{m[k]:.6f}" for k in METRIC_KEYS],
            ])

    summary_csv = Path(log_dir) / "summary_metrics.csv"
    summary_md = Path(log_dir) / "summary_metrics.md"

    by_split = {}
    for r in valid_records:
        by_split.setdefault(r["split"], []).append(r)

    summary_rows = []
    for split_name, records in by_split.items():
        row = {"split": split_name, "n_seeds": len(records)}
        for k in METRIC_KEYS:
            vals = np.array([rec["metrics"][k] for rec in records], dtype=np.float64)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{k}_mean"] = mean
            row[f"{k}_sd"] = sd
        summary_rows.append(row)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["split", "n_seeds"] + [
            f"{k}_{stat}" for k in METRIC_KEYS for stat in ("mean", "sd")
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            formatted = {
                k: (f"{v:.6f}" if isinstance(v, float) else v)
                for k, v in row.items()
            }
            writer.writerow(formatted)

    md_lines = [
        "# Multi-Seed Benchmark Summary (mean ± SD)\n\n",
        "| Split | N | " + " | ".join(METRIC_LABELS[k] for k in METRIC_KEYS) + " |\n",
        "| :--- | :---: | " + " | ".join([":---:" for _ in METRIC_KEYS]) + " |\n",
    ]
    for row in summary_rows:
        cells = [f"{row[f'{k}_mean']:.4f} ± {row[f'{k}_sd']:.4f}" for k in METRIC_KEYS]
        md_lines.append(f"| {row['split']} | {row['n_seeds']} | " + " | ".join(cells) + " |\n")

    with open(summary_md, "w", encoding="utf-8") as f:
        f.writelines(md_lines)

    print("\n" + "".join(md_lines))
    print(f"Saved per-run metrics to: {per_run_csv}")
    print(f"Saved summary metrics to: {summary_csv} and {summary_md}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate ARS-PROTACs across splits and random seeds.")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
        help="Random seeds to run (default: 42 44 46 48 50)",
    )
    parser.add_argument(
        "--splits", nargs="+", default=[c["name"] for c in SPLIT_CONFIGS],
        choices=[c["name"] for c in SPLIT_CONFIGS],
        help="Evaluation splits to run (default: all four splits)",
    )
    parser.add_argument("--epochs", type=int, default=EPOCH, help="Maximum training epochs")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="Early-stopping patience")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Physical batch size")
    return parser.parse_args()


def main():
    args = parse_args()
    demo_dir = get_next_demo_dir()
    print(f"\nLog directory: {demo_dir}")
    print(f"Seeds: {args.seeds} | Splits: {args.splits} | Patience: {args.patience}")

    selected_configs = [c for c in SPLIT_CONFIGS if c["name"] in args.splits]
    run_records = []

    for config in selected_configs:
        for seed in args.seeds:
            rec = run_single_model(
                config,
                log_dir=demo_dir,
                seed=seed,
                epochs=args.epochs,
                patience=args.patience,
                lr=args.lr,
                batch_size=args.batch_size,
            )
            run_records.append(rec)

    aggregate_and_save_results(run_records, demo_dir)


if __name__ == "__main__":
    main()
