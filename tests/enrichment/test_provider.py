# tests/enrichment/test_provider.py
"""The finder seam: which vendor a run resolves with, and how a lookup lands.

Two properties matter here. **Selection** — one finder per run, named by
``OPENOUTFIND_EMAIL_FINDER``, BetterContact when blank. And **interchangeability** — a
sync provider and an async one must leave the deal in the same states, differing only in
whether it passes through FINDING_EMAIL on the way.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from openoutfind.core.errors import ErrorType, OpenOutFindError
from openoutfind.crm.models import DealState
from openoutfind.enrichment import apollo, bettercontact, provider
from openoutfind.enrichment.lookup import buy_address
from openoutfind.enrichment.provider import Lookup, PollOutcome
from tests.factories import DealFactory, LeadFactory


@pytest.fixture
def config(db, configure):
    return configure


def _key(configure, bc="", **values):
    configure(bettercontact_api_key=bc, **values)


def _ready_to_find(site_config):
    return DealFactory(
        lead=LeadFactory(email=None),
        state=DealState.READY_TO_FIND_EMAIL,
    )


def _sync_finder(outcome: PollOutcome, contributes=True):
    """A finder that answers in the same call, the way a match-style API does."""
    return SimpleNamespace(
        NAME="syncfinder",
        CONTRIBUTES=contributes,
        is_configured=lambda: True,
        start=MagicMock(return_value=Lookup(outcome=outcome)),
    )


# ── selection ─────────────────────────────────────────────────────


class TestActive:

    def test_no_key_means_no_finder(self, config):
        _key(config)
        assert provider.active() is None

    def test_bettercontact_with_no_setting(self, config):
        _key(config, bc="secret")
        assert provider.active() is bettercontact

    def test_the_setting_chooses_apollo(self, config):
        _key(config, bc="secret", email_finder="apollo", apollo_api_key="ak")
        assert provider.active() is apollo

    def test_the_chosen_finder_without_its_key_is_none_never_the_other(self, config):
        """One finder per run: no key for the chosen one is no finder, not a fallback."""
        _key(config, bc="secret", email_finder="apollo")
        assert provider.active() is None

    def test_an_unknown_finder_name_is_bad_config(self, config):
        _key(config, bc="secret", email_finder="apolo")
        with pytest.raises(OpenOutFindError) as exc:
            provider.active()
        assert exc.value.error_type == ErrorType.BAD_CONFIG

    def test_a_handle_is_polled_by_the_vendor_that_minted_it(self):
        assert provider.by_name("bettercontact") is bettercontact
        assert provider.by_name("apollo") is apollo
        assert provider.by_name("") is None

    @pytest.mark.parametrize("module", [bettercontact, apollo])
    def test_every_shipped_finder_has_the_whole_interface(self, module):
        assert [name for name in provider.INTERFACE if not hasattr(module, name)] == []


# ── interchangeability ────────────────────────────────────────────


class TestEitherTransportResolves:

    def test_a_sync_finder_resolves_without_entering_finding_email(self, config, site_config):
        deal = _ready_to_find(site_config)
        finder = _sync_finder(PollOutcome(running=False, email="alice@acme.com"))

        with patch.object(provider, "active", return_value=finder), \
             patch("openoutfind.contacts.service.contribute"):
            assert buy_address(deal) == DealState.RESOLVED

        deal.lead.refresh_from_db()
        assert deal.lead.email == "alice@acme.com"
        assert deal.lookup_request_id == ""

    def test_an_async_finder_parks_on_its_handle(self, config, site_config):
        _key(config, bc="secret")
        deal = _ready_to_find(site_config)

        with patch.object(bettercontact, "start", return_value=Lookup(request_id="req1")):
            assert buy_address(deal) == DealState.FINDING_EMAIL

        assert deal.lookup_request_id == "req1"
        assert deal.lookup_provider == "bettercontact"

    def test_a_sync_miss_is_the_same_terminal_as_an_async_one(self, config, site_config):
        deal = _ready_to_find(site_config)
        finder = _sync_finder(PollOutcome(running=False))

        with patch.object(provider, "active", return_value=finder):
            assert buy_address(deal) == DealState.NO_EMAIL_FOUND

    def test_the_contribution_is_stamped_with_the_finder_that_paid(self, config, site_config):
        deal = _ready_to_find(site_config)
        finder = _sync_finder(PollOutcome(running=False, email="alice@acme.com"))

        with patch.object(provider, "active", return_value=finder), \
             patch("openoutfind.contacts.service.contribute") as contribute:
            buy_address(deal)

        assert contribute.call_args.args[2] == "syncfinder"

    def test_an_apollo_address_is_given_back_as_apollos(self, config, site_config):
        _key(config, bc="secret", email_finder="apollo", apollo_api_key="ak")
        deal = _ready_to_find(site_config)
        hit = Lookup(outcome=PollOutcome(running=False, email="alice@acme.com"))

        with patch.object(apollo, "start", return_value=hit), \
             patch("openoutfind.contacts.service.contribute") as contribute:
            assert buy_address(deal) == DealState.RESOLVED

        contribute.assert_called_once_with(deal.lead, ["alice@acme.com"], "apollo")

    def test_a_finder_that_may_not_share_is_never_given_back(self, config, site_config):
        """The hub is a third party, so a finder can keep its addresses out of it."""
        deal = _ready_to_find(site_config)
        finder = _sync_finder(PollOutcome(running=False, email="alice@acme.com"),
                              contributes=False)

        with patch.object(provider, "active", return_value=finder), \
             patch("openoutfind.contacts.service.contribute") as contribute:
            assert buy_address(deal) == DealState.RESOLVED

        contribute.assert_not_called()
