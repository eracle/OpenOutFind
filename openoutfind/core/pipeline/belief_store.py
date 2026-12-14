# openoutfind/core/pipeline/belief_store.py
"""The walk's last posterior, kept in the store, so a process that starts on it reads it
back instead of compiling the model and sampling again: 20 s to 2 min on a large store.

One row, ``core.SavedBelief``: the posterior's draws as an ``.npz`` and its keywords and
searches as JSON, never a pickle. The draws come back bit for bit, so a resumed run picks
what an unbroken one would have. The LLM's guesses are not written: their digest is in
both keys, so the caller's are the ones the posterior was fitted on.
"""
from __future__ import annotations

import io
import json

import numpy as np

from openoutfind.core.pipeline.belief import BeliefKeys, Guesses, Posterior

ARRAYS = ("log_market", "field_mean", "gamma", "alpha", "chol", "size", "lift", "own")


def save(keys: BeliefKeys, posterior: Posterior) -> None:
    """Keep ``posterior`` as the store's one saved belief, replacing the last."""
    from openoutfind.core.models import SavedBelief

    buffer = io.BytesIO()
    np.savez(buffer, **{name: getattr(posterior, name) for name in ARRAYS})
    SavedBelief.objects.update_or_create(pk=1, defaults={
        "pages_key": keys.pages, "evidence_key": keys.evidence,
        "keywords": json.dumps(posterior.keywords), "searches": json.dumps(posterior.searches),
        "draws": buffer.getvalue()})


def load(guesses: Guesses) -> tuple[BeliefKeys, Posterior] | None:
    """The saved posterior and the keys it was fitted on, ``None`` when none is kept."""
    from openoutfind.core.models import SavedBelief

    row = SavedBelief.objects.filter(pk=1).first()
    if row is None:
        return None
    with np.load(io.BytesIO(bytes(row.draws)), allow_pickle=False) as arrays:
        draws = {name: arrays[name] for name in ARRAYS}
    return (BeliefKeys(row.pages_key, row.evidence_key),
            Posterior(keywords=as_tuples(json.loads(row.keywords)),
                      searches=tuple(json.loads(row.searches)), guesses=guesses, **draws))


def as_tuples(value):
    """JSON's lists back to the tuples a keyword is made of (``("tag", ("cold", "brew"))``)."""
    return tuple(map(as_tuples, value)) if isinstance(value, list) else value
