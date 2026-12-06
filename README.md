# ARS-PROTACs

ARS-PROTACs is an asymmetric, role-specific deep-learning model for binary PROTAC degradation prediction. It combines SE(3)-encoded 3D structures of the warhead, linker and E3 ligand with ESM-2 protein representations, ligand-conditioned protein processing, role-specific component routing, and component-level molecular fingerprints and physicochemical descriptors.

## Data

The random, cold-target and temporal partitions follow the data splits released with [SE(3)-PROTACs](https://github.com/drugparadigm/SE3-protacs). `Cold_test_drug.csv` is included in `data/`.

Place the remaining split files in `data/`:

```text
data/
├── Random_train.csv   Random_val.csv   Random_test.csv
├── Cold_train.csv     Cold_val.csv     Cold_test_target.csv
├── Cold_test_drug.csv
├── Temporal_train.csv Temporal_test.csv
└── mol2_files/
    ├── warhead_<compound id>.mol2
    ├── linker_<compound id>.mol2
    └── e3_ligand_<compound id>.mol2
```

Note: For the temporal split, `Temporal_test.csv` is loaded exclusively as the 490-sample held-out test set (`val_csv=None` in `main.py`, so `valid_loader` is `None` and checkpoint selection uses `train_auroc`).

Each CSV must contain `compound id`, `label`, `target_sequence`, `e3_ligase_sequence`, `warhead_smiles`, `linker_smiles` and `e3_ligase_smiles`. Before training, run [`prepare_data.py`](prepare_data.py) to generate the component `.mol2` files from the SMILES columns:

```bash
python prepare_data.py
```

## Installation

Install PyTorch for your CUDA version, then install the remaining dependencies:

```bash
conda install -c conda-forge rdkit openbabel
pip install -r requirements.txt
```

## Training and Evaluation

Run the full five-seed benchmark across all four splits (`seeds: 42 44 46 48 50`, `patience: 30`):

```bash
python main.py
```

- **Checkpoint selection and early stopping (`patience=30`):**
  - `random`, `cold-drug`, and `cold-target` monitor **validation AUROC** (`val_auroc`) for early stopping and save the single best checkpoint (`best-ep<N>.pt`) for test evaluation.
  - `temporal` monitors **training AUROC** (`train_auroc`) for early stopping and saves the single best checkpoint (`best-ep<N>.pt`) for evaluation on `Temporal_test.csv`.

To run a specific subset of splits or seeds (e.g., seed 42 only):

```bash
python main.py --seeds 42 --splits random cold-drug
```

To evaluate a saved checkpoint directly:

```bash
python test.py --ckpt log/demo_001/seed_42/random-model/best-ep120.pt --test-csv data/Random_test.csv --test-name Random_test
```

## Outputs and Metric Aggregation

Each run writes per-seed logs and checkpoints to `log/demo_###/seed_<seed>/` and automatically aggregates all seeds into:
- `log/demo_###/per_run_metrics.csv` (individual seed metrics)
- `log/demo_###/summary_metrics.csv` (mean and sample SD per split)
- `log/demo_###/summary_metrics.md` (formatted `mean ± SD` summary table)

Training uses Adam (`lr=1e-4`, `weight_decay=1e-5`), dropout `0.2`, physical batch size `2`, and eight-step gradient accumulation (`effective batch size=16`).

## Citation

Please cite the ARS-PROTACs manuscript when available.

Repository: [JunJ-L/ARS-PROTACs](https://github.com/JunJ-L/ARS-PROTACs)
