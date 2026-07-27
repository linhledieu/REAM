"""
TF-IDF weighting / stopword filtering for retrieval-criticality scoring
(paper \\S3.1). Retrieval events are weighted by how informative the
retrieved token is, instead of counting every generated token equally.
Stopwords/punctuation are dropped outright (they trivially match almost
anywhere in the source region, inflating R_h with content-free
"successes"); surviving content tokens are weighted tf * idf, where the
"document" is each sample's own source text (user_history + target_item)
and the corpus is the full filtered sample set.
"""

import math
import re
from collections import Counter

import nltk
from nltk.corpus import stopwords as nltk_stopwords

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")
STOPWORDS = set(nltk_stopwords.words("english"))

_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_token_filter_cache = {}


def is_stopword_or_punct_token(token_id, tokenizer):
    """True if the decoded token is pure punctuation/whitespace or a stopword.
    Cached per token id since the same vocab entry always decodes to the same
    text -- safe to memoize for the life of the process."""
    cached = _token_filter_cache.get(token_id)
    if cached is not None:
        return cached
    text = tokenizer.decode([token_id]).strip().lower()
    result = (not _ALNUM_RE.search(text)) or (text in STOPWORDS)
    _token_filter_cache[token_id] = result
    return result


def extract_source_doc_text(prompt_text):
    """user_history + target_item free text -- the TF-IDF 'document'. Rating/tag
    fields are excluded since they carry no lexical content."""
    field_boundaries = [
        ("user_history:", "\n\n    user_avg_rating"),
        ("target_item:", "\n\n    target_item_avg_rating"),
    ]
    parts = []
    for start_marker, end_marker in field_boundaries:
        sc = prompt_text.find(start_marker)
        if sc == -1:
            continue
        sc += len(start_marker)
        ec = prompt_text.find(end_marker, sc)
        if ec == -1:
            ec = len(prompt_text)
        parts.append(prompt_text[sc:ec])
    return " ".join(parts)


def doc_token_counts(prompt_text, tokenizer):
    ids = tokenizer(extract_source_doc_text(prompt_text), add_special_tokens=False)["input_ids"]
    return Counter(tid for tid in ids if not is_stopword_or_punct_token(tid, tokenizer))


def build_idf_table(all_samples, tokenizer):
    """Corpus-level IDF over per-sample source documents, over the full
    calibration set."""
    n_docs = len(all_samples)
    df = Counter()
    for s in all_samples:
        for tid in doc_token_counts(s["prompt"], tokenizer):
            df[tid] += 1
    idf = {tid: math.log((1 + n_docs) / (1 + d)) + 1.0 for tid, d in df.items()}
    default_idf = math.log(1 + n_docs) + 1.0
    return idf, default_idf


def build_sample_tf(prompt_text, tokenizer):
    counts = doc_token_counts(prompt_text, tokenizer)
    total = sum(counts.values())
    if total == 0:
        return {}
    return {tid: c / total for tid, c in counts.items()}
