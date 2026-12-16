# Dataset Protocol — DeLTA Image Dehazing

- **Primary Training Dataset**: `RESIDE-6K/` (`6,000` train pairs, `1,000` test pairs).
- **Deterministic Split**: `5,400` train / `600` val using `seed=42`, saved in `outputs/experiments/splits/reside6k_split_seed42.json`.
- **External Evaluation**: `data/raw/Haze1k/` (`Haze1k_thin`, `Haze1k_moderate`, `Haze1k_thick`), evaluated per subset without mixing into RESIDE-6K training. `NH-HAZE` is auto-detected if present.
- **Audit Command**: `python scripts/audit_all_datasets.py` -> outputs JSON, CSV, and Markdown under `outputs/dataset_audit/`.
