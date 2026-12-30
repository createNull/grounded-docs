import pytest

from grounded_docs.validate.evidence import Evidence
from grounded_docs.validate.values import has_unknown_value


def evidence(text: str, header: str | None = None, heading: str = "Garden") -> Evidence:
    return Evidence(heading_path=(heading,), header=header, text=text)


NO_QUESTION = ""

KNOWN = [
    # numbers
    ("It holds 300 bulbs.", "The box holds 300 bulbs."),
    ("It runs v2.3.", "Version 2.3 runs."),
    ("Call /v1/lamps.", "The path is /v1/lamps."),
    ("Uptime is 99.95.", "Uptime: 99.95."),
    ("It opens at 10:30.", "Open from 10:30."),
    ("Made on 2031-04-05.", "Date: 2031-04-05."),
    ("It holds 1000 bulbs.", "It holds 1,000 bulbs."),
    ("It holds 1,250,000 bulbs.", "It holds 1250000 bulbs."),
    ("There are 3 lamps.", "There are three lamps."),
    ("Wait between two retries.", "Wait between retries."),
    ("No numbers here.", "There are 9 lamps."),
    ("It holds 30\u200b0 bulbs.", "It holds 300 bulbs."),
    ("Room 80 and 443.", "Rooms 80,443 are open."),
    ("Rooms 80,443 are open.", "Room 80 and 443."),
    ("Rooms 502 and 503.", "Rooms 502,503,504."),
    ("It holds 10,000 bulbs.", "It holds 10\u00a0000 bulbs."),
    ("It holds 10 000 bulbs.", "It holds 10,000 bulbs."),
    ("It holds 10000 bulbs.", "It holds 10 000 bulbs."),
    ("Rooms 80 443 are open.", "Room 80 and 443."),
    ("Room 440 is open.", "Rooms 80 440 are open."),
    ("Room 1234 is open.", "Rooms 1234,560 are open."),
    ("Room 5 is open.", "Rooms 5,6700 are open."),
    ("Use port 80.", "Open http://127.0.0.1:80 first."),
    ("Use port 5432.", "Open db1:5432 first."),
    ("It opens at 127.0.0.1:80.", "Open http://127.0.0.1:80 first."),
    ("It holds 10000 MB.", "It holds 10,000MB."),
    ("It costs 1000 USD.", "Price: USD1,000."),
    ("It opens at 9:00.", "Open from 09:00."),
    ("It costs $49.", "Price: $49.00."),
    ("It costs $49.00.", "Price: $49."),
    ("There are 24 lamps.", "There are twenty-four lamps."),
    ("There are 30 lamps.", "There are thirty lamps."),
    # units
    ("Wait 30 days.", "Wait 30 d."),
    ("A 30-day wait.", "Wait 30 days."),
    ("It takes 5MB.", "It takes 5 megabytes."),
    ("It takes 2 GiB.", "It takes 2GiB."),
    ("It is 99% full.", "It is 99 percent full."),
    ("It is 99 per cent full.", "It is 99 % full."),
    ("Wait 3 days.", "Wait three days."),
    ("Wait two days.", "Wait 2 days."),
    ("Wait fifteen minutes.", "Wait 15 minutes."),
    ("Wait twenty-four hours.", "Wait 24 hours."),
    ("Wait 30 days.", "A thirty-day wait."),
    ("Wait 1 hour.", "Wait an hour."),
    ("Wait one day.", "Wait a day."),
    ("Wait a day.", "Wait."),
    ("Wait 5 minutes.", "Wait 5m."),
    ("It takes 512 MB.", "Memory in MB: 512M"),
    ("It is 20%.", "Percentage: 20"),
    ("Wait 5 s.", "Wait 5 seconds."),
    ("Wait 5 s or 30 s.", "Wait 5 or 30s."),
    ("Wait 10 min.", "Wait 10 minutes."),
    ("Wait 2 H.", "Wait 2 hours."),
    ("The timeout is 30 seconds.", "Timeout in seconds: 30"),
    ("It is 40 percent.", "Share (%): 40"),
    # A number without a unit, and the unit somewhere: not clearly wrong.
    ("Wait 30 days.", "Wait 30 lamps for 2 days."),
    # per time unit
    ("It allows 600 calls per minute.", "Calls per minute: 600"),
    ("It allows 600 calls per minute.", "It allows 600 requests/min."),
    ("It allows 600/min.", "It allows 600 every minute."),
    ("It allows 600 calls per minute.", "Limit: 600 RPM."),
    ("It allows 50 calls per second.", "Limit: 50rps."),
    ("It allows 50 QPS.", "It allows 50 calls per second."),
    ("It allows 50 rps.", "Limit (rps): 50"),
    ("It allows 50 rpm.", "The RPM is 50."),
    ("Backups run per day.", "Backups run daily."),
    ("Billed per month.", "Billed monthly."),
    ("Billed per year.", "An annual bill."),
    ("Counted per hour.", "Counted hourly."),
    ("Sent per week.", "A weekly mail."),
    ("It allows 5 per session.", "It allows 5 in a session."),
    ("Read /v1/d first.", "Read /v1/d."),
    ("Use the day/month format.", "Use it."),
    # months
    ("It ends on 5 April 2031.", "It ends on April 5, 2031."),
    ("It ends on April 5.", "It ends on 5 Apr."),
    ("It ends in April 2031.", "It ends in APRIL 2031."),
    ("It ends on 5 April 2031.", "It ends on 2031-04-05."),
    ("It ends in 2031.", "It ends on 2031-04-05."),
    ("It ends on 2031-04-05.", "It ends on April 5, 2031."),
    ("It ends on 5 September.", "It ends on 5 Sept."),
    ("You may 5 times.", "Try 5 times."),
    ("April is nice.", "It is nice."),
    ("The 5th of the month.", "Day 5 of the month."),
]

UNKNOWN = [
    # numbers
    ("It holds 301 bulbs.", "The box holds 300 bulbs."),
    ("Uptime is 99.9.", "Uptime: 99.90."),
    ("It runs 2.1.", "It runs 2.10."),
    ("It runs 2.4.", "It runs 2.4.1."),
    ("It opens at 10:30.", "Open from 10:00."),
    ("Made on 2031-04-05.", "Date: 2031-04-06."),
    ("Made on 2031-04-05.", "Date: 2031-05-04."),
    ("Made on 2031-04-05.", "Date: 5 May 2031."),
    ("Made on 2031-04-05.", "Date: 6 April 2031."),
    ("Made on 2031-04-05.", "Date: 5 April 2032."),
    ("It opens at 9:30.", "Open from 09:00."),
    ("It runs 1.0.", "It runs 1.0.0."),
    ("It runs 10.", "It runs 10.5."),
    ("Rooms 80,444 are open.", "Room 80 and 443."),
    ("Room 443 is open.", "Room 1443 is open."),
    ("It holds 10 bulbs.", "It holds 10,000 bulbs."),
    ("It holds 500 bulbs.", "It holds 2,500 bulbs."),
    ("It holds 10,000 bulbs.", "It holds 10 bulbs and 5,000 lamps."),
    ("It takes 30 minutes.", "It starts at 02:30 and takes 5 minutes."),
    ("There are 24 lamps.", "There are twenty-five lamps."),
    ("There are 10 lamps.", "The lamps are often on."),
    ("There are 3 lamps.", "There are four lamps."),
    ("It holds 1,000 bulbs.", "It holds 100 bulbs."),
    # units
    ("Wait 30 hours.", "Wait 30 days."),
    ("A 30-day wait.", "Wait 30 hours."),
    ("Wait 30 days.", "Wait 30 hours, for 2 days."),
    ("Wait two days.", "Wait 2 weeks."),
    ("Wait two days.", "Wait a while."),
    ("Wait two days.", "Wait a day."),
    ("Wait 1 hour.", "Wait 12 hours. It allows 600 calls per hour."),
    ("Wait twenty days.", "Wait 24 days."),
    ("It takes 5m.", "It takes 6m."),
    ("It takes 5 MB.", "It takes 5 MiB."),
    ("It is 30 percent.", "It is 30 lamps."),
    ("The timeout is 30 seconds.", "Timeout: 30"),
    ("Wait 30 minutes.", "Set min to 30."),
    ("Wait 30 seconds.", "The lamp's number is 30."),
    # per time unit
    ("It allows 600 calls per minute.", "It allows 600 calls per hour."),
    ("It allows 600 calls/minute.", "It allows 600 calls."),
    ("Backups run per day.", "Backups run weekly."),
    ("It allows 50 rps.", "It allows 50 calls per minute."),
    ("It allows 50 calls per second.", "The corps has 50 lamps."),
    # months
    ("It ends on 5 April 2031.", "It ends on 5 May 2031."),
    ("It ends on April 5.", "It ends on day 5."),
    ("It ends on Apr. 5.", "It ends on May 5."),
    ("It ends on 5 May 2031.", "It ends on 2031-04-05."),
    ("It ends on 6 April 2031.", "It ends on 2031-04-05."),
    ("It ends on 5 April 2032.", "It ends on 2031-04-05."),
    ("It ends in Mar 2031.", "It ends in 2031."),
    ("It ends on 5th June.", "It ends on 5 July."),
]


@pytest.mark.parametrize(("claim", "text"), KNOWN)
def test_what_the_evidence_has_is_not_unknown(claim: str, text: str) -> None:
    assert not has_unknown_value(claim, [evidence(text)], NO_QUESTION)


@pytest.mark.parametrize(("claim", "text"), UNKNOWN)
def test_what_the_evidence_does_not_have_is_unknown(claim: str, text: str) -> None:
    assert has_unknown_value(claim, [evidence(text)], NO_QUESTION)


def test_the_header_and_the_heading_give_no_numbers() -> None:
    assert has_unknown_value("It is 30.", [evidence("Hall", header="Lamp | 30")], NO_QUESTION)
    assert has_unknown_value("It is 30.", [evidence("Hall", heading="Part 30")], NO_QUESTION)
    row = evidence("The oldest is 2.4.", header="Lamp | 2.5")
    assert has_unknown_value("2.5 fits, as 2.4 is the oldest.", [row], NO_QUESTION)


def test_the_header_names_units_and_months() -> None:
    row = evidence("Hall | 30", header="Lamp | Seconds | April")
    assert not has_unknown_value("The hall waits 30 seconds.", [row], NO_QUESTION)
    assert not has_unknown_value("The hall counts per second.", [row], NO_QUESTION)
    assert not has_unknown_value("The hall has April 30.", [row], NO_QUESTION)


def test_each_value_can_come_from_another_evidence() -> None:
    both = [evidence("Wait 3 days."), evidence("Wait 5 hours.")]
    assert not has_unknown_value("Wait 3 days and 5 hours.", both, NO_QUESTION)


def test_a_number_and_its_unit_come_from_one_evidence() -> None:
    split = [evidence("Lamp 30."), evidence("Wait some days.")]
    assert has_unknown_value("Wait 30 days.", split, NO_QUESTION)


# claim, evidence, question
REPEATED = [
    ("Lamp 2.5 fits, as 2.4 is the oldest.", "The oldest lamp is 2.4.", "Does lamp 2.5 fit?"),
    ("No, 700 bulbs are over 500.", "It holds 500 bulbs.", "Can it hold 700 bulbs?"),
    ("20 days are over, and it takes 14 days.", "It takes 14 days.", "I asked 20 days ago. Ready?"),
    ("Not three days: it waits 24 hours.", "Wait 24 hours.", "Can I wait 3 days?"),
    ("Not 3 days: it waits 24 hours.", "Wait 24 hours.", "Can I wait three days?"),
    ("Not 1 week: it waits 24 hours.", "Wait 24 hours.", "Does it wait a week?"),
    ("Not 24 days: it waits 24 hours.", "Wait 24 hours.", "Does it wait 24 days?"),
    ("No, 10,000 bulbs are over 500.", "It holds 500 bulbs.", "Can it hold 10000 bulbs?"),
    ("Made on 2031-04-05, it lasts 9 days.", "It lasts 9 days.", "I made it on 5 April 2031."),
    ("Lamp v2.5 fits: the oldest is v2.4.", "The oldest lamp is 2.4.", "Does lamp 2.5 fit?"),
    ("700 bulbs are outside of 1-500.", "It holds 1 to 500 bulbs.", "Can it hold 700 bulbs?"),
    ("700/500 is too much.", "It holds 500 bulbs.", "Can it hold 700 bulbs?"),
    ("500/700 bulbs fit.", "It holds 500 bulbs.", "Can it hold 700 bulbs?"),
    ("No:\n-500 bulbs fit\n-700 do not", "It holds 500 bulbs.", "Can it hold 700 bulbs?"),
    ("Not 2 hours: it waits 1 hour.", "Wait an hour.", "Does it wait 2 hours?"),
    ("As 2.4 is the oldest of /v1/x, 2.5 fits.", "Of /v1/x, 2.4 is oldest.", "Does 2.5 fit?"),
]

NOT_ONLY_REPEATED = [
    # nothing in the claim comes from the evidence
    ("It lasts 30 days.", "It lasts 7 days.", "Does it last 30 days?"),
    ("It lasts 30 days.", "It lasts.", "Does it last 30 days?"),
    ("Not 30 days.", "It lasts 7 days.", "Does it last 30 days?"),
    # or only what the question has too
    ("It lasts 30 days in 3 rooms.", "There are 3 rooms.", "Does it last 30 days in 3 rooms?"),
    # a third number
    ("2.5 fits, as 2.4 to 2.9 fit.", "The oldest lamp is 2.4.", "Does lamp 2.5 fit?"),
    # another unit than in the question
    ("700 hours are over 500.", "It holds 500 bulbs.", "Can it hold 700 bulbs?"),
    ("700 days are over 500.", "It holds 500 bulbs.", "Can it hold 700 bulbs for some days?"),
    # the number of a name says nothing
    ("GET /v2/lamps gives 100 lamps.", "Call GET /v2/lamps.", "Do I get 100 lamps?"),
    ("GET /2/lamps gives 100 lamps.", "Call GET /2/lamps.", "Do I get 100 lamps?"),
    ("The v2 path gives 100 lamps.", "Call GET /v2/lamps.", "Do I get 100 lamps?"),
    ("Hall a-2 has 100 lamps.", "Hall a-2 has lamps.", "Are there 100 lamps?"),
    ("A 5xx stops 100 lamps.", "A 5xx stops lamps.", "Does it stop 100 lamps?"),
    # nor does a 1 that can be a list number or the article "one"
    ("1. It holds 700 bulbs.", "It holds bulbs in one box.", "Can it hold 700 bulbs?"),
    # the evidence has the number, and the question gives it another rate or month
    ("It allows 600 per 10 minutes.", "It allows 600 per minute.", "How many per 10 minutes?"),
    ("It allows 600/10 minutes.", "It allows 600/minute.", "How many in 10 minutes?"),
    ("It allows 600 per 1 second.", "It allows 600 per minute.", "How many in a second?"),
    ("It allows 600 calls per second.", "It allows 600 calls per minute.", "How many per second?"),
    ("It ends on 5 April.", "It ends on 5 May.", "When in April does it end?"),
]


@pytest.mark.parametrize(("claim", "text", "question"), REPEATED)
def test_a_claim_with_a_number_of_the_evidence_can_repeat_the_question(
    claim: str, text: str, question: str
) -> None:
    assert has_unknown_value(claim, [evidence(text)], NO_QUESTION)
    assert not has_unknown_value(claim, [evidence(text)], question)


@pytest.mark.parametrize(("claim", "text", "question"), NOT_ONLY_REPEATED)
def test_a_number_of_the_question_does_not_confirm_a_claim(
    claim: str, text: str, question: str
) -> None:
    assert has_unknown_value(claim, [evidence(text)], question)
