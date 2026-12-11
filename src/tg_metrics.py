"""Shared evaluation code for ToxiGuard: every model is scored with exactly the same functions."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

LABELS = ["E", "I", "A", "O"]
LABEL_NAMES = {"E": "Explicit toxic", "I": "Implicit toxic", "A": "Action / report", "O": "Other"}
# Colors for the 4 classes (categorical slots 1-3 of the reference palette; "Other" is neutral gray)
COLORS = {"E": "#257de0", "I": "#f47230", "A": "#00b894", "O": "#9c9c9c"}


def classification_scores(y_true, y_pred):
    """Macro-F1, accuracy and per-class precision/recall/F1 for the 4-class task."""
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    out = {"macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
           "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))}
    for i, l in enumerate(LABELS):
        out[f"P_{l}"], out[f"R_{l}"], out[f"F1_{l}"] = p[i], r[i], f[i]
    # binary view: toxic = E or I
    yt = np.isin(y_true, ["E", "I"]); yp = np.isin(y_pred, ["E", "I"])
    out["toxic_F1"] = f1_score(yt, yp, zero_division=0)
    return out


def queue_scores(y_true, risk, top_frac=0.2, ks=(100, 500)):
    """Moderator view: sort messages by risk score (highest first).
    - capture@top20%: share of all toxic (E or I) messages found when reviewing only the top 20% of the queue
    - precision@K: share of the top-K messages that are truly toxic
    """
    yt = np.isin(y_true, ["E", "I"]).astype(int)
    order = np.argsort(-np.asarray(risk), kind="stable")
    ys = yt[order]
    cut = int(round(top_frac * len(ys)))
    out = {f"capture@top{int(top_frac*100)}%": ys[:cut].sum() / max(yt.sum(), 1)}
    for k in ks:
        out[f"precision@{k}"] = ys[:k].mean()
    # implicit toxicity specifically
    yi = (np.asarray(y_true) == "I").astype(int)[order]
    out[f"implicit_capture@top{int(top_frac*100)}%"] = yi[:cut].sum() / max(yi.sum(), 1)
    return out


def proba_to_outputs(P):
    """P: (n,4) probabilities in LABELS order -> predicted label and risk score (P(E)+P(I))."""
    P = np.asarray(P)
    return np.array(LABELS)[P.argmax(1)], P[:, 0] + P[:, 1]


def confusion(y_true, y_pred, normalize=True):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    if normalize:
        cm = cm / cm.sum(1, keepdims=True)
    return pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])


def per_match_capture(y_true, risk, match_ids, top_frac=0.2):
    """Alternative review policy: every match gets its own budget (top 20% of ITS messages by risk).
    Returns the share of all toxic messages found and the number of messages reviewed."""
    df = pd.DataFrame({"y": np.isin(y_true, ["E", "I"]).astype(int), "r": np.asarray(risk), "m": np.asarray(match_ids)})
    found = reviewed = 0
    for _, g in df.groupby("m"):
        k = int(round(top_frac * len(g)))                 # this match's review budget
        top = g.sort_values("r", ascending=False, kind="stable").head(k)
        found += top["y"].sum(); reviewed += k
    return found / max(df["y"].sum(), 1), reviewed
