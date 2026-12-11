"""Text preprocessing shared by all ToxiGuard notebooks (importable, so saved sklearn pipelines can be reloaded)."""
import re
import numpy as np

LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_TOKEN = re.compile(r"\S+")


def _norm_token(tok):
    # squeeze 3+ repeated LETTERS to 2: "ezzzz" -> "ezz", "noooob" -> "noob"; digits are left alone ("1000" stays)
    tok = re.sub(r"([a-z])\1{2,}", r"\1\1", tok)
    # leetspeak / masking only for symbols BETWEEN letters: "n00b" -> "noob", "sh1t" -> "shit", "f*ck" -> "fck".
    # Game formats are untouched: scores "4-0", ratings "1k" / "3.8k", "1v1", "ez4", pure numbers like "1000"
    tok = re.sub(r"(?<=[a-z])[0-9@$*]+(?=[a-z])", lambda m: m.group(0).translate(LEET).replace("*", ""), tok)
    return tok


def normalize_text(s):
    """Lower-case, turn CONDA's [SEPA] line separator into a space, normalise gamer spelling."""
    s = str(s).replace("[SEPA]", " ").replace("[sepa]", " ").lower()
    return " ".join(_norm_token(t) for t in _TOKEN.findall(s))


def normalize_series(x):
    """Vectorised version for sklearn FunctionTransformer (accepts a pandas Series or a list)."""
    return np.array([normalize_text(t) for t in x], dtype=object)
