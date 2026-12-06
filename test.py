import argparse
import importlib
import logging
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

from dataset import PROTACDataset, collater

# Test-set decision thresholds for each split. These affect only ACC, precision, recall, and MCC;
# AUROC and AUPR are threshold independent. Register new splits here by test_name.
DEFAULT_THRESHOLD = 0.5
THRESHOLDS = {
    "Random_test": 0.50,
    "Cold_test_drug": 0.50,
    "Cold_test_target": 0.50,
    "Temporal": 0.50,
}


def run_inference(model, loader, device):
    """Run inference on a loader and return (y_true, y_score) without consuming global RNG state."""
    model.eval()
    y_true, y_score = [], []
    with torch.no_grad():
        for data_sample in loader:
            y = data_sample['label'].to(device)
            outputs = model(
                data_sample['target_embed'].to(device),
                data_sample['target_tokens'].to(device),
                data_sample['warhead_graph'].to(device),
                data_sample['linker_graph'].to(device),
                data_sample['e3_ligand_graph'].to(device),
                data_sample['ligase_embed'].to(device),
                data_sample['ligase_tokens'].to(device),
                mol_descriptors=data_sample['mol_descriptors'].to(device),
            )
            probs = torch.nn.functional.softmax(outputs, dim=1)
            y_score.extend(probs[:, 1].cpu().tolist())
            y_true.extend(y.cpu().tolist())
    return y_true, y_score


def compute_metrics(y_true, y_score, threshold):
    """Compute AUROC/AUPR from scores and threshold-dependent metrics from TP/FP/TN/FN counts."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    preds = (y_score >= threshold).astype(np.int32)

    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())

    n = len(y_true)
    acc = (tp + tn) / n if n > 0 else 0.0
    pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0

    auroc = roc_auc_score(y_true, y_score)
    aupr = average_precision_score(y_true, y_score)

    return {
        "acc": float(acc), "pre": float(pre), "recall": float(recall),
        "auroc": float(auroc), "aupr": float(aupr), "mcc": float(mcc),
    }


def _load_state_dict(ckpt_path, device):
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


def evaluate_checkpoint(model, ckpt_path, test_loader, test_name, device):
    """Load the single selected checkpoint and evaluate it on the test set."""
    threshold = THRESHOLDS.get(test_name, DEFAULT_THRESHOLD)
    state_dict = _load_state_dict(ckpt_path, device)
    model.load_state_dict(state_dict)
    y_true, y_score = run_inference(model, test_loader, device)
    m = compute_metrics(y_true, y_score, threshold)

    ckpt_name = os.path.basename(ckpt_path)
    msg = (
        f"[eval] {ckpt_name} ({test_name}, thr={threshold:.2f}): "
        f"ACC={m['acc']:.6f}  |  Precision={m['pre']:.6f}  |  "
        f"Recall={m['recall']:.6f}  |  AUROC={m['auroc']:.6f}  |  "
        f"AUPR={m['aupr']:.6f}  |  MCC={m['mcc']:.6f}"
    )
    print(" ", msg)
    logging.info("TRAINING COMPLETE")
    logging.info(f"best-model: {ckpt_name}")
    logging.info(msg)
    return m


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved ARS-PROTACs checkpoint.")
    parser.add_argument("--ckpt", required=True, help="Path to saved .pt checkpoint")
    parser.add_argument("--test-csv", required=True, help="Path to test CSV")
    parser.add_argument("--test-name", default="Random_test", help="Split name for threshold lookup")
    parser.add_argument("--mol2-dir", default="data/mol2_files/", help="Directory containing component .mol2 files")
    parser.add_argument("--batch-size", type=int, default=2, help="Evaluation batch size")
    args = parser.parse_args()

    mod = importlib.import_module("model")
    esm_model_name = getattr(mod, "ESM_MODEL_NAME", "esm2_t6_8M_UR50D")
    esm_repr_layer = getattr(mod, "ESM_REPR_LAYER", 6)
    esm_protein_dim = getattr(mod, "ESM_PROTEIN_DIM", 320)

    test_dataset = PROTACDataset(
        args.mol2_dir, args.test_csv, use_descriptors=True, desc_mode="all",
        esm_model_name=esm_model_name, esm_repr_layer=esm_repr_layer,
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collater, num_workers=0)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = mod.Model(
        mod.GraphTransformer(num_embeddings=10, dim=128),
        mod.ESMWrapper(),
        mod.GraphTransformer(num_embeddings=10, dim=128),
        mod.ESMWrapper(),
        mod.GraphTransformer(num_embeddings=10, dim=128),
        dim=esm_protein_dim,
    ).to(device)

    evaluate_checkpoint(model, args.ckpt, test_loader, args.test_name, device)


if __name__ == "__main__":
    main()
