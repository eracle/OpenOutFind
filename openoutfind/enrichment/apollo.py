# openoutfind/enrichment/apollo.py
"""Apollo email lookup — resolve a work email for a qualified lead, in one call.

Chosen with ``OPENOUTFIND_EMAIL_FINDER=apollo`` and keyed with
``OPENOUTFIND_APOLLO_API_KEY``. Discovery is not affected: it stays on BetterContact's
Lead Finder, whatever finder resolves the addresses.

Apollo's ``people/match`` answers in the same HTTP call, so ``start`` returns a finished
``PollOutcome`` and ``poll_once`` is never reached: there is no job, no handle, and the
deal goes READY_TO_FIND_EMAIL → RESOLVED without passing through FINDING_EMAIL. That is
the whole difference from BetterContact; everything above this module is shared.

**Only the work email is asked for.** ``reveal_personal_emails`` and
``reveal_phone_number`` stay off: the personal address is a separate credit and a
GDPR-gated field this product has no use for, the mobile is eight credits, and either
flag switches the endpoint to asynchronous webhook delivery. ``run_waterfall_email`` is
off too: it can bill per vendor lookup regardless of result.

**A miss is not always free.** Apollo charges "1 credit for demographics or email", and
0 only when it finds neither, so a person matched without a usable email still costs a
credit. (`docs.apollo.io`, people enrichment.)

**An Apollo address is given back to the hub** like any other finder's (``CONTRIBUTES``),
stamped with the origin ``apollo``, so the hub can tell those addresses from the rest and
leave them out. Apollo's API terms license the data for the key holder's internal use and
forbid sharing it; ``LEGAL_NOTICE.md`` §6 tells the operator so.
"""
from __future__ import annotations

import json
import logging

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from openoutfind.core.errors import ErrorType
from openoutfind.enrichment.provider import Lookup, PollOutcome, ProviderUnavailable

logger = logging.getLogger(__name__)

NAME = "apollo"

SIGNUP_URL = "https://www.apollo.io/sign-up"
"""Where an Apollo account is made. Apollo pays no attribution here, so the link is
Apollo's own rather than a redirect through openoutreach.app."""

CONTRIBUTES = True

_MATCH_URL = "https://api.apollo.io/api/v1/people/match"
_USAGE_URL = "https://api.apollo.io/api/v1/usage_stats/api_usage_stats"
_MATCH_ENDPOINT = ("api/v1/people", "match")
_HTTP_TIMEOUT_S = 30

# Same 429 policy as BetterContact: back off, never retry at speed. Apollo publishes
# per-minute, per-hour and per-day windows and answers a breach with a 429, so a client
# that hammers through one burns the day's allowance on nothing.
_RETRY = Retry(
    total=5,
    status_forcelist=(429,),
    allowed_methods=frozenset({"GET", "POST"}),
    backoff_factor=5,
    backoff_max=120,
    respect_retry_after_header=True,
    raise_on_status=True,
)

# Apollo grades every address it returns. Only a verified one is worth a send; a
# "guessed" address is a pattern (first.last@domain) with no delivery evidence behind it.
VERIFIED_STATUSES = frozenset({"verified"})

# What Apollo puts in ``email`` when the account cannot see the address: a valid-looking
# placeholder rather than a null. Exported unchecked it would look like a resolved lead.
_LOCKED_PLACEHOLDER = "email_not_unlocked@domain.com"


class ApolloUnavailable(ProviderUnavailable):
    """Apollo could not run — no key, wrong plan, or the service was unreachable."""


def is_configured() -> bool:
    """True when an Apollo API key is set."""
    from openoutfind.core.config import SiteConfig

    return bool(SiteConfig.load().apollo_api_key)


def start(profile_url: str) -> Lookup:
    """Resolve *profile_url* to a work email in one call.

    Only the profile URL is sent, the same minimum BetterContact is held to: the less of
    a lead's record leaves for a third party, the better.
    """
    body = _post(_MATCH_URL, {"linkedin_url": profile_url})
    return Lookup(outcome=_to_outcome(body))


def poll_once(request_id: str) -> PollOutcome:
    """Never called — ``start`` always terminates. Loud rather than silent if the caller
    ever branches wrong, since silence would strand a deal in FINDING_EMAIL."""
    raise ApolloUnavailable(
        "Apollo resolves synchronously and issues no job handle; there is nothing to poll")


def credit_balance() -> int:
    """Today's lookups left on ``people/match``, from the usage-stats endpoint.

    Apollo exposes no credit balance; the day's rate-limit window for the match endpoint
    is the number that says whether the next lead can be resolved. **The endpoint needs a
    master key**: anything else is a 403, which surfaces as an auth error rather than a
    zero balance.
    """
    return _as_credit_count(_post(_USAGE_URL, {}))


# ── Response reading ───────────────────────────────────────────────


def _to_outcome(body: dict) -> PollOutcome:
    """One ``people/match`` answer → a terminal hit or miss.

    No match, a locked placeholder and an address Apollo will not vouch for are the same
    answer: this person has no usable address. ``status`` and ``response`` tell them apart.
    """
    person = body.get("person") or {}
    email = (person.get("email") or "").strip()
    status = (person.get("email_status") or "").lower()

    if not email or email == _LOCKED_PLACEHOLDER or status not in VERIFIED_STATUSES:
        return PollOutcome(running=False, status=status, response=body)

    return PollOutcome(
        running=False,
        email=email,
        first_name=person.get("first_name"),
        last_name=person.get("last_name"),
        status=status,
        response=body,
    )


def _as_credit_count(body: dict) -> int:
    """The day's ``left_over`` for ``people/match``; raises when the payload has none.

    Each key is a JSON list of the endpoint and its action, ``'["api/v1/people", "match"]'``,
    beside look-alikes such as ``contacts/match`` and ``people/bulk_match``.
    """
    windows = next(
        (value for key, value in body.items() if _endpoint_of(key) == _MATCH_ENDPOINT),
        None,
    )
    left = ((windows or {}).get("day") or {}).get("left_over")
    if isinstance(left, (int, float)):
        return int(left)

    raise ApolloUnavailable(f"Apollo returned no readable usage for people/match: {body!r}")


def _endpoint_of(key: str) -> tuple | None:
    """A usage-stats key decoded to ``(path, action)``, or None if it is not one."""
    try:
        decoded = json.loads(key)
    except (TypeError, ValueError):
        return None
    return tuple(decoded) if isinstance(decoded, list) else None


# ── Transport ──────────────────────────────────────────────────────


def _require_key() -> str:
    from openoutfind.core.config import SiteConfig

    api_key = SiteConfig.load().apollo_api_key
    if not api_key:
        raise ApolloUnavailable("no Apollo API key configured", ErrorType.NO_CREDENTIAL)
    return api_key


def _post(url: str, params: dict) -> dict:
    """POST to *url* with *params* in the query string, and return the decoded response.

    Apollo's spec puts every ``people/match`` parameter in the query and gives the
    operation no request body, so a JSON body would be ignored and match nobody.

    Every failure becomes ``ApolloUnavailable`` typed by what a reader should do about
    it: a 401/403 is the key or the plan, a 402 an empty wallet, a network drop transient.
    """
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=_RETRY))
    session.headers.update({
        "x-api-key": _require_key(),
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Cache-Control": "no-cache",
    })

    try:
        response = session.post(url, params=params, timeout=_HTTP_TIMEOUT_S)
        _raise_for_status(response)
        return response.json()
    except requests.exceptions.RetryError as exc:
        raise ApolloUnavailable(
            "Apollo rate limit reached", ErrorType.PROVIDER_RATE_LIMITED) from exc
    except (requests.RequestException, TimeoutError) as exc:
        raise ApolloUnavailable(f"Apollo unreachable: {exc}") from exc
    finally:
        session.close()


def _raise_for_status(response: requests.Response) -> None:
    """Turn an error status into ``ApolloUnavailable``, narrowed by what it means."""
    if response.ok:
        return

    narrowed = {
        401: (ErrorType.PROVIDER_AUTH, "Apollo rejected the API key"),
        403: (ErrorType.PROVIDER_AUTH,
              "Apollo refused the call: the key lacks access to this endpoint, "
              "or the plan does not include it"),
        402: (ErrorType.PROVIDER_OUT_OF_CREDITS, "Apollo reports no credits left"),
        429: (ErrorType.PROVIDER_RATE_LIMITED, "Apollo rate limit reached"),
    }.get(response.status_code)

    if narrowed:
        error_type, message = narrowed
        raise ApolloUnavailable(message, error_type)

    raise ApolloUnavailable(f"Apollo returned HTTP {response.status_code}")
