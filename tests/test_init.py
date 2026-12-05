"""OpenOutFind as a library: exclude, find and leads, in this process."""
from unittest.mock import patch

import pytest

import openoutfind
from openoutfind.core.errors import ErrorType, OpenOutFindError
from openoutfind.core.pipeline import brief
from tests.factories import exportable_deal


@pytest.fixture(autouse=True)
def _nothing_excluded():
    yield
    openoutfind.exclude([])


def _finds():
    """A cycle that produces one exportable lead per action."""
    def action(_config, buy_addresses=False, max_new_lookups=None):
        exportable_deal()
        return True
    return patch("openoutfind.core.cycle.run_one_action", side_effect=action)


@pytest.mark.django_db
def test_find_runs_the_job_to_its_goal_on_the_given_brief(site_config):
    with patch("openoutfind.core.readiness.check_ready"), _finds():
        result = openoutfind.find(2, brief="A fit is: a roaster.")

    assert result.reached and result.produced == 2  # noqa: PLR2004
    assert brief.stored().rules == "A fit is: a roaster."


@pytest.mark.django_db
def test_find_ends_when_the_caller_says_stop(site_config):
    with patch("openoutfind.core.readiness.check_ready"), _finds():
        result = openoutfind.find(5, should_stop=lambda: True)

    assert result.stopped_because == ErrorType.GOAL_UNREACHED
    assert result.produced == 0


@pytest.mark.django_db
def test_find_refuses_a_configuration_that_cannot_run():
    refusal = OpenOutFindError(ErrorType.BAD_CONFIG, "set OPENOUTFIND_AI_MODEL")
    with patch("openoutfind.core.readiness.check_ready", side_effect=refusal), \
            pytest.raises(OpenOutFindError):
        openoutfind.find(1)


@pytest.mark.django_db
def test_leads_are_the_accepted_records_less_the_excluded():
    kept = exportable_deal()
    left_out = exportable_deal()

    openoutfind.exclude([left_out.lead.profile_url + "/"])
    urls = [row["linkedin_url"] for row in openoutfind.leads()]

    assert urls == [kept.lead.profile_url]
