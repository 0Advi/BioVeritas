"""Optional biomedical sentence embeddings.

Why this exists
---------------
TF-IDF matches on shared tokens, so it sees no relationship between
"drinking bleach cures cancer" and "sodium hypochlorite ingestion eliminates
malignancies". That blindness is what made the PUBHEALTH corpus useless in
Phase 1: trained on fact-checked headlines, a TF-IDF model scored 15% on
academic-register fakes because it had never seen those words before.

Embeddings from a biomedical encoder transfer across register. On the sealed
probe the same corpus goes from 68% to 89% overall, and from 15% to 92% on
academic fakes.

Cost
----
torch and transformers, plus a ~400MB model download on first use. That is a
lot of machinery for a Flask app, so this backend is optional: the package is
not in requirements.txt and the app falls back to TF-IDF when it is absent.

    pip install -r requirements-embeddings.txt
"""

import hashlib
import os
import threading

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

MODEL_NAME = os.environ.get("BIOVERITAS_EMBEDDING_MODEL", "NeuML/pubmedbert-base-embeddings")
MAX_TOKENS = 256
BATCH_SIZE = 64


def is_available():
    """True when torch and transformers can be imported."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


class _Encoder:
    """Lazily-loaded encoder, shared across vectoriser instances."""

    _instances = {}
    _lock = threading.Lock()

    def __init__(self, model_name):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    @classmethod
    def get(cls, model_name):
        with cls._lock:
            if model_name not in cls._instances:
                cls._instances[model_name] = cls(model_name)
            return cls._instances[model_name]

    def encode(self, texts):
        torch = self._torch
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = self.tokenizer(
                texts[start : start + BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            with torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            # Mean-pool over real tokens only, then L2-normalise so a linear
            # model sees cosine geometry.
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vectors.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        return np.vstack(vectors)


# Cache keyed by (model, text hash), shared process-wide rather than held per
# instance. Cross-validation clones the pipeline for every fold, so an
# instance-level cache would re-encode the whole corpus once per fold -- five
# passes of several minutes each instead of one.
_VECTOR_CACHE = {}
_CACHE_LOCK = threading.Lock()
_CACHE_LIMIT = 65536


class EmbeddingVectorizer(BaseEstimator, TransformerMixin):
    """sklearn transformer producing biomedical sentence embeddings.

    The torch model is deliberately excluded from the pickle: it is hundreds of
    megabytes and reloads from the local Hugging Face cache in seconds. Only
    the model *name* is persisted, so a saved classifier stays small.
    """

    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = list(X)
        keys = [
            (self.model_name, hashlib.sha1(t.encode("utf-8")).hexdigest()) for t in texts
        ]

        # Resolve against a call-local map first. Evicting straight from the
        # shared cache could drop entries this very call still needs.
        with _CACHE_LOCK:
            resolved = {k: _VECTOR_CACHE[k] for k in set(keys) if k in _VECTOR_CACHE}

        missing = {k: t for k, t in zip(keys, texts) if k not in resolved}
        if missing:
            fresh = _Encoder.get(self.model_name).encode(list(missing.values()))
            resolved.update(zip(missing.keys(), fresh))

            with _CACHE_LOCK:
                if len(_VECTOR_CACHE) + len(missing) > _CACHE_LIMIT:
                    _VECTOR_CACHE.clear()
                _VECTOR_CACHE.update(resolved)

        return np.vstack([resolved[k] for k in keys])
