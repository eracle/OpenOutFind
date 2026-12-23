# tests/enrichment/test_apollo.py
"""Apollo — mocked at the HTTP boundary (``requests.Session.post``).

Apollo is the synchronous finder: ``start`` returns a terminated ``Lookup`` and there is
no handle to poll. The cases worth pinning are the ones that cost money or put a bad
address in the export: a locked placeholder and a guessed address must both read as
misses, because either one exported as a hit is a bounce.
"""
from unittest.mock import MagicMock, patch

import pytest
import requests

from openoutfind.core.errors import ErrorType
from openoutfind.enrichment import apollo
from openoutfind.enrichment.apollo import ApolloUnavailable

URL = "https://www.linkedin.com/in/alice/"


@pytest.fixture
def keyed(configure):
    return configure(apollo_api_key="secret")


@pytest.fixture
def unkeyed(configure):
    return configure()


def _response(payload, status=200):
    response = MagicMock(spec=requests.Response)
    response.ok = 200 <= status < 300
    response.status_code = status
    response.json.return_value = payload
    return response


def _person(**overrides):
    person = {
        "email": "alice@acme.com",
        "email_status": "verified",
        "first_name": "Alice",
        "last_name": "Ng",
    }
    person.update(overrides)
    return {"person": person}


def _post(payload, status=200, **kwargs):
    return patch.object(requests.Session, "post",
                        return_value=_response(payload, status), **kwargs)


# ── start ─────────────────────────────────────────────────────────


class TestStart:

    def test_a_verified_address_terminates_as_a_hit(self, keyed):
        with _post(_person()):
            lookup = apollo.start(URL)

        assert not lookup.pending
        assert lookup.outcome.hit
        assert lookup.outcome.email == "alice@acme.com"

    def test_a_hit_carries_the_name_apollo_resolved(self, keyed):
        with _post(_person()):
            outcome = apollo.start(URL).outcome

        assert (outcome.first_name, outcome.last_name) == ("Alice", "Ng")

    def test_no_match_is_a_terminal_miss(self, keyed):
        with _post({"person": None}):
            outcome = apollo.start(URL).outcome

        assert outcome.miss

    def test_a_locked_placeholder_is_a_miss_not_an_address(self, keyed):
        with _post(_person(email="email_not_unlocked@domain.com")):
            assert apollo.start(URL).outcome.miss

    def test_a_guessed_address_is_a_miss(self, keyed):
        with _post(_person(email_status="guessed")):
            assert apollo.start(URL).outcome.miss

    @pytest.mark.parametrize("answer, status", [
        (_person(), "verified"),
        (_person(email_status="guessed"), "guessed"),
        ({"person": None}, ""),
    ])
    def test_hit_or_miss_carries_the_status_and_the_whole_answer(self, keyed, answer, status):
        with _post(answer):
            outcome = apollo.start(URL).outcome

        assert (outcome.status, outcome.response) == (status, answer)

    def test_only_the_profile_url_is_sent_in_the_query(self, keyed):
        """The spec takes it as a query parameter, with no request body. No reveal or
        waterfall flag: each costs credits or forces webhook delivery."""
        with _post(_person()) as post:
            apollo.start(URL)

        assert post.call_args.kwargs["params"] == {"linkedin_url": URL}
        assert "json" not in post.call_args.kwargs

    def test_the_key_rides_the_header(self, keyed):
        with patch.object(requests.Session, "post", autospec=True,
                          return_value=_response(_person())) as post:
            apollo.start(URL)

        session = post.call_args.args[0]
        assert session.headers["x-api-key"] == "secret"


# ── failure modes ─────────────────────────────────────────────────


class TestFailureModes:

    def test_no_key_raises_with_the_credential_error_type(self, unkeyed):
        with pytest.raises(ApolloUnavailable) as exc:
            apollo.start(URL)

        assert exc.value.error_type == ErrorType.NO_CREDENTIAL

    @pytest.mark.parametrize("status, error_type", [
        (401, ErrorType.PROVIDER_AUTH),
        (403, ErrorType.PROVIDER_AUTH),
        (402, ErrorType.PROVIDER_OUT_OF_CREDITS),
        (429, ErrorType.PROVIDER_RATE_LIMITED),
        (500, ErrorType.PROVIDER_UNAVAILABLE),
    ])
    def test_an_error_status_is_typed_by_what_it_means(self, keyed, status, error_type):
        with _post({}, status=status):
            with pytest.raises(ApolloUnavailable) as exc:
                apollo.start(URL)

        assert exc.value.error_type == error_type

    def test_an_unreachable_service_is_provider_unavailable(self, keyed):
        with patch.object(requests.Session, "post",
                          side_effect=requests.ConnectionError("boom")):
            with pytest.raises(ApolloUnavailable) as exc:
                apollo.start(URL)

        assert exc.value.error_type == ErrorType.PROVIDER_UNAVAILABLE

    def test_polling_apollo_is_refused_loudly(self, keyed):
        with pytest.raises(ApolloUnavailable):
            apollo.poll_once("req1")


# ── credit balance ────────────────────────────────────────────────


class TestCreditBalance:

    def test_the_day_window_for_the_match_endpoint_is_the_balance(self, keyed):
        # The live payload's shape: each key a JSON list of the endpoint and its action.
        payload = {
            '["api/v1/contacts", "match"]': {
                "day": {"limit": 600, "consumed": 0, "left_over": 600},
            },
            '["api/v1/people", "bulk_match"]': {
                "day": {"limit": 600, "consumed": 0, "left_over": 600},
            },
            '["api/v1/people", "match"]': {
                "minute": {"limit": 50, "consumed": 1, "left_over": 49},
                "day": {"limit": 600, "consumed": 100, "left_over": 500},
            },
        }
        with _post(payload):
            assert apollo.credit_balance() == 500

    def test_a_key_that_is_not_a_json_list_is_skipped(self, keyed):
        payload = {
            "people/match": {"day": {"left_over": 7}},
            '["api/v1/people", "match"]': {"day": {"left_over": 500}},
        }
        with _post(payload):
            assert apollo.credit_balance() == 500

    def test_an_unreadable_payload_raises_rather_than_reporting_zero(self, keyed):
        with _post({}):
            with pytest.raises(ApolloUnavailable):
                apollo.credit_balance()
