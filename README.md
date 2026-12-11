# ToxiGuard: Context-Aware Toxic Chat Detection for Online Game Moderation

Text-analytics group project (McGill MMA, INSY 669/670). ToxiGuard classifies every in-game chat message as **Explicit toxic / Implicit toxic / Action-report / Other**, ranks messages into a **moderation review queue** by risk, and **highlights the words** behind each flag so a human moderator can judge quickly.

<!-- TODO: add one line on your own contribution, e.g. "My part: baselines and model comparison (slides 4-5)". -->

**Team:** Siyu Liu, Zexi Liu, Cassie Yang, Zijia Zhang, Yawen Zhang

## Why it matters
Keyword filters catch explicit insults but miss sarcasm, blame and game-specific taunts, and generic toxicity scorers do not transfer to gaming language. Moderators cannot read everything, so the goal is to put the most harmful messages first and show why each was flagged.

## Data
[CONDA](https://github.com/usydnlp/CONDA) (Weld et al., 2021): human-annotated Dota 2 chat. After cleaning, **35,874 labeled messages from 1,917 matches** (E 13%, I 6%, A 6%, O 74%). The dataset is not redistributed here; see [`data/README.md`](data/README.md).

Key design choices:
- **Split by match (70/15/15)**, not by message. The official train/valid files share 92% of their matches, which inflates scores.
- **Macro-F1** as the main metric: a model that always predicts "Other" gets about 74% accuracy but macro-F1 of only about 0.21.
- Hyperparameters chosen with grouped cross-validation or on the validation set; the **test set is scored once**.

## Approach
| Family | Role |
|---|---|
| Lexicon + VADER rules, Detoxify | Baselines: a keyword filter and an off-the-shelf toxicity model |
| TF-IDF (word and character n-grams) + Naive Bayes / k-NN / Logistic Regression / linear SVM | Classical classifiers (149 tuned configurations) |
| TF-IDF + feed-forward neural network | Non-linear model on the same features (22 configurations) |
| Fine-tuned DistilBERT, with and without chat context | Transformer trained end to end (14 configurations + 6 extra-seed runs) |
| DistilBERT as a vectorizer (frozen / fine-tuned) + LogReg / FFNN | Transformer embeddings with a separate classifier (44 classifiers) |
| **ToxiGuard hybrid** = 0.8 x P(DistilBERT) + 0.2 x P(LogReg) | Final model: DistilBERT's accuracy plus word-level evidence from LogReg |

## Results (held-out test set, 5,376 messages from 287 matches)
| Model | Macro-F1 | Toxic F1 (E+I vs A+O) |
|---|---|---|
| Detoxify (off-the-shelf) | 0.397 | 0.611 |
| Lexicon + VADER | 0.592 | 0.623 |
| TF-IDF + LogReg | 0.840 | 0.832 |
| TF-IDF + linear SVM | 0.854 | 0.852 |
| DistilBERT | 0.856 | 0.855 |
| **ToxiGuard hybrid** | **0.858** (95% CI 0.836-0.877) | **0.860** |

- The **hybrid** was selected on validation. It is statistically equivalent to DistilBERT; its value is the word-level explanation.
- **Baselines miss implicit toxicity:** implicit-class F1 is 0.05 for lexicon + VADER and 0.00 for Detoxify, versus 0.777 for the hybrid.
- Adding prior chat lines gives no clear gain (+0.003 for DistilBERT, -0.001 for the SVM).
- **Review queue:** reviewing the top 20% of messages by risk finds **86% of toxic messages**, versus 60% for the lexicon and 61% for Detoxify. The top 500 flagged messages are 98% precise.
- **Generalization gap:** implicit-toxicity recall is 93% on wording seen in training and 61% on unseen wording.
- A linear SVM runs about 9x faster than DistilBERT (different hardware: CPU vs GPU), a practical option for real-time scoring.

![Model comparison](figures/fig07_model_comparison.png)
![Moderation queue](figures/fig09_moderation_queue.png)

## Limitations
Dota 2 only; highlights are an explanation of the linear component, not of the transformer; the revised highlight rules were evaluated on the same 200-message sample used to design them (in-sample); the final DistilBERT setting was not rerun with extra seeds and its best epoch is the upper limit of the tested range; identity words appear in 3.4% of flagged highlights (a fairness concern); business benefits (retention, cost savings) are expected, not measured.

## Repository structure
```
notebooks/   01 data prep, 02 EDA, 03 classical tuning, 03b FFNN, 04/04b DistilBERT + Detoxify (Colab GPU), 04c BERT vectors (Colab GPU), 05 final evaluation
src/         tg_text.py (preprocessing), tg_metrics.py (evaluation)
results/     all result tables, predictions and tuning logs
figures/     figures used in the report and slides
data/        data description and summary tables (raw data not included)
```

## Reproducing
1. Get the data as described in [`data/README.md`](data/README.md).
2. `pip install -r requirements.txt` (Python 3.10+).
3. Run the notebooks in numeric order. Notebooks 04, 04b and 04c need a GPU (Google Colab T4); unzip their outputs into `results/toxiguard_colab_outputs/`, `results/toxiguard_colab_outputs_ext/` and `results/toxiguard_colab_outputs_vec/`. Notebook 05 reads all of them and produces the final test scores.

## Reference
Weld, H., Huang, G., Lee, J., et al. (2021). *CONDA: a CONtextual Dual-Annotated dataset for in-game toxicity understanding and detection.* Findings of ACL-IJCNLP 2021.
