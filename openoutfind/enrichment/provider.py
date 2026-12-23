# openoutfind/enrichment/provider.py
"""The email-finder seam: one interface, one chosen provider, two transports.

``lookup.py`` drives *a* provider, never a named one. Which module answers is decided
here by ``active()``: the one ``OPENOUTFIND_EMAIL_FINDER`` names, ``bettercontact`` when
it is blank, ``apollo`` the other finder upstream ships. **One finder per run, no
fallback**: a miss on the chosen finder is a miss. Discovery is not behind this seam and
stays on BetterContact's Lead Finder whichever finder resolves the addresses.

**The interface spans sync and async, because finders differ.** BetterContact is a
waterfall that takes seconds to minutes: ``start`` fires a job and returns a handle, the
deal parks at FINDING_EMAIL, and ``poll_once`` checks it later. A match-style finder
answers in the same HTTP call. Forcing either into the other's shape would cost
something real — a fake handle would invent a poll that resolves instantly and a state
the deal passes through in microseconds, while blocking on a waterfall would hold a run
open for minutes per lead. So ``start`` returns a ``Lookup`` that is *either* a finished
``PollOutcome`` or a handle to poll, and the caller branches once on which it got.

A provider module is a plain module — no classes to register, no plugin table. It
implements:

    NAME            str, the wire value for the hub's contribution origin, and the
                    value OPENOUTFIND_EMAIL_FINDER names it by
    SIGNUP_URL      str, the one path to an account
    CONTRIBUTES     bool — may a hit be given back to the hub's shared cache
    VERIFIED_STATUSES  frozenset — its statuses that confirm the inbox exists, lowercase
    is_configured() bool — is there a key
    credit_balance() int — raises ProviderUnavailable if it cannot be read
    start(url)      Lookup — resolved outright, or a handle
    poll_once(id)   PollOutcome — async providers only; sync ones never see a call

A terminated ``PollOutcome`` carries the provider's ``status`` and whole ``response``,
on a miss as on a hit.

``INTERFACE`` lists them, and a test holds every shipped module to it.

**Adding a provider (including in a fork).** Write the module against the eight names
above, add it to ``_providers()`` below and give it a key in ``core/config.py`` — that
is the whole integration; nothing else in the codebase names a vendor.

``NAME`` is the part that leaves the machine. ``lookup`` passes it straight to
``contacts.contribute`` as the give-back's ``origin``, and it travels to the hub as
that **string**, never as a number — so pick a short lowercase slug for your vendor
(``"hunter"``, ``"dropcontact"``) and keep it stable, because it is what your
contributions are grouped by forever after. The hub stores it verbatim whether or not
it has ever heard of you, so a fork's own finder stays legible on the analytics side
with no change needed there; only the small-int fast path in the hub's
``Contribution.Origin`` is limited to the vendors upstream ships. Do not reuse another
vendor's ``NAME`` to "fit in" — that silently merges your spend into theirs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from openoutfind.core.errors import ErrorType


class ProviderUnavailable(Exception):
    """The finder could not run — no key, or the service was unreachable.

    Distinct from a genuine miss (it ran and found no address), which is a terminal
    answer about the lead rather than about the provider. Carries a stable
    ``error_type`` from ``core.errors.ErrorType`` so a caller can tell *why* without
    matching on the message.
    """

    def __init__(self, message: str, error_type: str = ErrorType.PROVIDER_UNAVAILABLE) -> None:
        self.error_type = error_type
        super().__init__(message)


@dataclass(frozen=True)
class PollOutcome:
    """A lookup's state at one moment: still running, or terminated hit/miss.

    A hit carries the name parts the provider resolved alongside the address. The
    provider returns them in the same response that carries the email — same call, same
    credit — which is why nothing in this codebase splits a full name itself.

    A terminated one, hit or miss, also carries ``status``, the provider's own grade of
    the address in its own words, and ``response``, its whole decoded answer, for a host
    that keeps what it was told. Neither is compared, and the response is left out of
    ``repr``: it holds a person's data, which has no place in a log line.
    """
    running: bool
    email: str = ""
    first_name: str | None = None
    last_name: str | None = None
    status: str = field(default="", compare=False)
    response: dict | None = field(default=None, compare=False, repr=False)

    @property
    def hit(self) -> bool:
        return not self.running and bool(self.email)

    @property
    def miss(self) -> bool:
        return not self.running and not self.email


@dataclass(frozen=True)
class Lookup:
    """What ``start`` returned: a finished answer, or a handle to poll.

    Exactly one is set. ``outcome`` means the provider answered synchronously and the
    deal never touches FINDING_EMAIL; ``request_id`` means a job is in flight and the
    deal parks on the handle.
    """
    outcome: PollOutcome | None = None
    request_id: str = ""

    @property
    def pending(self) -> bool:
        return self.outcome is None


INTERFACE = ("NAME", "SIGNUP_URL", "CONTRIBUTES", "VERIFIED_STATUSES", "is_configured",
             "credit_balance", "start", "poll_once")

DEFAULT_FINDER = "bettercontact"


def _providers() -> tuple:
    """Every finder upstream ships."""
    from openoutfind.enrichment import apollo, bettercontact

    return (bettercontact, apollo)


def chosen():
    """The provider module ``OPENOUTFIND_EMAIL_FINDER`` names, configured or not.

    Raises ``bad_config`` on a name no finder answers to: a typo must stop the run, not
    quietly turn the paid lookup off.
    """
    from openoutfind.core.config import SiteConfig, variable_for
    from openoutfind.core.errors import OpenOutFindError

    name = SiteConfig.load().email_finder.lower() or DEFAULT_FINDER
    module = by_name(name)
    if module is None:
        names = ", ".join(finder.NAME for finder in _providers())
        raise OpenOutFindError(
            ErrorType.BAD_CONFIG,
            f"{variable_for('email_finder')}={name!r} names no finder; use one of: {names}")
    return module


def active():
    """The provider module this run resolves with, or ``None`` if its key is not set."""
    module = chosen()
    return module if module.is_configured() else None


def by_name(name: str):
    """The provider module called *name*, or ``None``.

    Used to poll a job with the vendor that issued its handle rather than with whichever
    vendor is configured *now*.
    """
    return next((module for module in _providers() if module.NAME == name), None)
