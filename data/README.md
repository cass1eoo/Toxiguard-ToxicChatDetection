# Data

This repository does **not** redistribute the CONDA dataset. To reproduce the notebooks:

1. Download `CONDA_train.csv`, `CONDA_valid.csv`, `CONDA_test.csv` from the authors' repository
   (https://github.com/usydnlp/CONDA) and check their terms of use.
2. Put them in `data/raw/`, together with the lexicon file used in Notebook 01 (`lexicon_refined_1209.csv`).
3. Run `notebooks/01_data_preparation.ipynb`; it writes `data/processed/conda_labeled_clean.csv`.

Summary tables of the cleaned data (class balance, official-split leakage) are in `data/processed/`.
See `DATA_DESCRIPTION.md` for variables and cleaning steps.

Reference: Weld, H., Huang, G., Lee, J., et al. (2021). *CONDA: a CONtextual Dual-Annotated dataset for in-game toxicity understanding and detection.* Findings of ACL-IJCNLP 2021.
