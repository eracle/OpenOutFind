"""OpenOutFind as a library: start it in this process, find, read the leads.

What ``outfind find`` does from a shell, for a host that runs it in its own process
instead — a pipeline calling it per campaign, with a budget of its own. The CLI stays the
one entry point for a person; this is the same work with no argv, no stdout contract and
no exit code::

    import openoutfind

    openoutfind.setup(db="/data/campaign-7/store.sqlite3")
    openoutfind.exclude(already_shown)
    result = openoutfind.find(10, brief=rules, should_stop=over_budget)
    rows = openoutfind.leads()

**One store per process.** Django reads its settings once, so the store is fixed by the
first ``setup``; a host working several stores runs each in a process of its own. The
configuration is the environment, as for the CLI: ``OPENOUTFIND_*`` is read on every
``find``, so a host sets it before the call.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path


def setup(db: str | Path | None = None) -> None:
    """Start Django on this package's settings, on the store at *db*, migrated.

    The settings are ``openoutfind.settings`` unless ``DJANGO_SETTINGS_MODULE`` already
    names others (a host with its apps in its own registry). *db* is what ``--db`` sets;
    without it the default store under the state dir. Migration narration goes to
    stderr, as the CLI's does.
    """
    if db is not None:
        os.environ["OPENOUTFIND_DB"] = str(db)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "openoutfind.settings")

    import django

    django.setup()

    from openoutfind.core.management.bootstrap import ensure_database

    ensure_database(sys.stderr)


def exclude(profile_urls: Iterable[str]) -> None:
    """Keep these LinkedIn profiles out of every verdict and every export from now on,
    as ``--exclude`` does; a later call replaces the list."""
    from openoutfind.core import exclude as excluded

    excluded.enable(frozenset(excluded.normalize_linkedin_url(url) for url in profile_urls))


def find(count: int, *, brief: str | None = None,
         should_stop: Callable[[], bool] | None = None):
    """Find *count* more leads, as ``outfind find`` does: the job's ``JobResult``.

    *brief* replaces the store's judging rules, as ``--brief`` does. *should_stop* is
    asked before every action; ``True`` ends the run with the rows produced standing
    (``goal_unreached``). A configuration that can't run raises ``OpenOutFindError``
    before any work; a provider's refusal ends the run and names itself in
    ``stopped_because``.
    """
    from openoutfind.core.config import SiteConfig
    from openoutfind.core.job import Goal, run_job
    from openoutfind.core.readiness import check_ready

    check_ready()
    if brief is not None:
        from openoutfind.core.pipeline.brief import adopt

        adopt(brief)
    return run_job(SiteConfig.load(), Goal(count), should_stop=should_stop)


def leads() -> list[dict]:
    """Every lead the store's qualifier accepted, excluded profiles left out: the
    records ``find --json`` prints."""
    from openoutfind.core.export import lead_records

    return list(lead_records())
