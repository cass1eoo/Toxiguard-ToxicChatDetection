# ToxiGuard — Data Description

## Source
**CONDA: a CONtextual Dual-Annotated dataset for in-game toxicity understanding and detection**
(Weld, Huang, Lee, Zhang, Wang, Guo, Long, Poon & Han, *Findings of ACL-IJCNLP 2021*).
Public download: <https://github.com/usydnlp/CONDA>. `data/raw/` holds unchanged copies of these files (not included in this repository; see `data/README.md`).
Platform: in-game text chat of **Dota 2**, a multiplayer online game (Valve).

## Raw files (`data/raw/`)
| File | Rows | Labeled? | Use in this project |
|---|---|---|---|
| `CONDA_train.csv` | 26,921 | Yes | pooled with valid, then re-split |
| `CONDA_valid.csv` | 8,974 | Yes | pooled with train, then re-split |
| `CONDA_test.csv` | 8,974 | **No** (leaderboard file) | conversation context only |
| `lexicon_refined_1209.csv` | 2,824 terms | n/a | keyword baseline; columns T toxic (1,627), S game slang (284), C character (355), D Dota-specific (386), P pronoun (172) |

One observation = **one chat message** with match ID, conversation ID, time in match (`chatTime`, seconds), player slot and player name.

## Variables in `data/processed/conda_labeled_clean.csv` (35,874 rows)
| Variable | Description |
|---|---|
| `Id`, `matchId`, `conversationId` | identifiers from CONDA |
| `chatTime`, `playerSlot` | seconds into the match; player position (0–9) |
| `utterance` | message text (`[SEPA]` marks consecutive lines merged by CONDA) |
| `context` | previous ≤3 lines of the same conversation, oldest first, each tagged `[SAME]` (same player) or `[OTHER]` |
| `n_context` | number of context lines (0–3) |
| `text_with_context` | `context [SEP] utterance` (reference only; models use the two fields separately) |
| `label` | human-annotated intent class: **E** explicit toxic, **I** implicit toxic, **A** action/request, **O** other |
| `risk_level` | E→High, I→Medium, A→Report signal, O→Low |
| `toxic` | 1 if E or I, else 0 |
| `toxic_tokens` | words tagged T (toxic) in CONDA's token labels. **Lexicon-generated, not human-labeled** |
| `slotTokens` | full original token-level tags |
| `n_words` | words in the message (`[SEPA]` not counted) |
| `fold`, `split` | grouped stratified fold (0–19) and split: train / val / test |

## Ground truth
Utterance labels were annotated by gamers who could see the conversation context (Fleiss' κ = 0.785, per the CONDA paper). "Toxic" means **targeted at others**, so untargeted cursing is labeled O. Token labels come from lexicon matching, so they are used only as a secondary check of the highlighting feature. The highlighting was also checked by our team on 200 messages (`results/highlight_manual_check_filled.csv`; criterion: at least one highlighted word is a genuine reason the message is toxic).

## Cleaning & transformation
1. Pooled the official train + valid files (**35,895** labeled rows). The 8,974 test-file rows are unlabeled and used only as context.
2. Removed **21 labeled rows**: 8 empty and 13 corrupted by a spreadsheet export (`#ERROR!`), leaving **35,874** labeled messages (35,895 − 21). Three more bad rows (1 empty, 2 `#ERROR!`) were removed from the unlabeled test file, so 24 rows were removed in total.
3. Kept real duplicates (e.g., "gg", "ez"), which reflect real chat. Their effect is measured in Notebook 05 (seen vs. unseen wording).
4. Built conversation context from all 44,845 remaining utterances, ordered by `chatTime`.
5. **Re-split by match.** The official split is random by message: **92%** of matches appear in both official train and valid, which would inflate test scores. We used `StratifiedGroupKFold` (20 folds, seed 42), grouped by `matchId` and stratified by label: 70% train / 15% val / 15% test. No match crosses splits.
6. Model-time preprocessing (not stored in the file, see `src/tg_text.py`): lower-casing, `[SEPA]` → space, and an optional gamer-spelling normaliser (*n00b → noob*, *ezzzz → ezz*, *f\*ck → fck*). The normaliser was selected by cross-validation for the linear models.

## Summary statistics
| | Train | Val | Test |
|---|---|---|---|
| Messages | 25,107 | 5,391 | 5,376 |
| Matches | 1,338 | 292 | 287 |
| E explicit | 13.1% | 13.2% | 13.1% |
| I implicit | 6.3% | 6.4% | 6.3% |
| A action | 6.4% | 6.4% | 6.4% |
| O other | 74.1% | 74.0% | 74.1% |

- Labeled data cover **1,917 matches / 10,900 conversations**. All data, including unlabeled rows, cover 1,921 / 12,152.
- Median message length: **2 words**; 34% of messages are a single word; 72.9% have at least one context line.
- 36% of test messages have an exact-text twin in train (mostly short phrases like "gg"). Results are therefore also reported separately for seen and unseen wording.
