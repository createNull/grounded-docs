"""Numbers, dates, versions and units of a claim that its evidence does not have. No model.

A false alarm costs a repair and maybe a true claim, and the model check comes after this one.
So a case that is not clearly wrong is not reported.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from grounded_docs.domain.text import visible_text
from grounded_docs.validate.evidence import Evidence

_TIME = {
    "ms": ("ms", "msec", "msecs", "millisecond", "milliseconds"),
    "second": ("s", "sec", "secs", "second", "seconds"),
    "minute": ("min", "mins", "minute", "minutes"),
    "hour": ("h", "hr", "hrs", "hour", "hours"),
    "day": ("d", "day", "days"),
    "week": ("wk", "wks", "week", "weeks"),
    "month": ("mo", "mos", "month", "months"),
    "year": ("y", "yr", "yrs", "year", "years"),
}
_SIZE = {
    "byte": ("byte", "bytes"),
    **{
        short: (short, f"{long}byte", f"{long}bytes")
        for short, long in [
            ("kb", "kilo"),
            ("mb", "mega"),
            ("gb", "giga"),
            ("tb", "tera"),
            ("kib", "kibi"),
            ("mib", "mebi"),
            ("gib", "gibi"),
            ("tib", "tebi"),
        ]
    },
}
_UNITS = {**_TIME, **_SIZE, "percent": ("%", "percent", "per cent", "percentage")}
_UNIT_OF = {alias: unit for unit, aliases in _UNITS.items() for alias in aliases}
_ONLY_AFTER_A_NUMBER = ("s", "min")  # also words and parts of names
_RATES = {
    "second": ("rps", "qps"),
    "minute": ("rpm", "qpm"),
    "hour": ("hourly",),
    "day": ("daily",),
    "week": ("weekly",),
    "month": ("monthly",),
    "year": ("yearly", "annual", "annually"),
}


def _any_of(words: Sequence[str]) -> str:
    return "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))


_UNIT = rf"(?:%|(?:{_any_of([a for a in _UNIT_OF if a != '%'])})(?!\w))"
_VALUE = re.compile(
    r"(?P<number>(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)|\d+(?:[.:]\d+)*)"
    rf"(?:[ -]?(?P<unit>{_UNIT}))?"
)
_TIME_UNIT = _any_of([alias for aliases in _TIME.values() for alias in aliases])
# "per day" or "600/day", but not a part of a path or of a format such as "day/month".
_PER = re.compile(
    rf"(?:\bper |(?<![^\s(])(?!(?:{_TIME_UNIT})/)[^\s/]+ ?/ ?)({_TIME_UNIT})(?![\w/])"
)
# fmt: off
_BELOW_TWENTY = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
# fmt: on
_WORDS = {
    **{word: number for number, word in enumerate(_BELOW_TWENTY)},
    **{word: number for number, word in zip(range(20, 100, 10), _TENS, strict=True)},
}
_WORD_NUMBER = re.compile(
    rf"\b(?:(?:{_any_of(_TENS)})[ -](?:{_any_of(_BELOW_TWENTY[1:10])})|{_any_of(list(_WORDS))})\b"
)
# In a claim, "between two retries" says no value.
_COUNTED_WORD_NUMBER = re.compile(rf"{_WORD_NUMBER.pattern}(?=[ -]?{_UNIT})")
_THOUSANDS = re.compile(r"(?<!\d)\d{1,3}(?:(?:,\d{3})+|(?: \d{3})+)(?!\d)")
_RATE = re.compile(r"(?<=\d) ?[rq]p([sm])\b")  # "600 rpm", "50 qps"
_RATE_UNIT = {"s": "second", "m": "minute"}
_BEFORE_A_RATE = re.compile(r"(?:\bper |/ ?)\Z")  # "600 per 10 minutes"
# In evidence only.
_ONE_UNIT = re.compile(rf"\ban? (?={_UNIT})")
_MINUTES = re.compile(r"(?<=\d)m\b")  # "5m", which can also be 5 million
_PORT = re.compile(r"(\.\d+):(?=\d)|:(?=\d{3})")  # of "127.0.0.1:80" and "db1:5432", not "10:30"

_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
# With their case, or "may" and "march" would be months.
_MONTH = _any_of(
    list({form for m in _MONTHS for name in (m, m[:3]) for form in (name, name.upper())})
    + ["Sept", "SEPT"]
)
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(0[1-9]|1[0-2])-(\d{2})(?!\d)")
_ANY_MONTH = re.compile(rf"(?<!\w)({_MONTH})(?!\w)")
_MONTH_AT_A_NUMBER = re.compile(
    rf"\d(?:st|nd|rd|th)?[ -]?({_MONTH})(?!\w)|(?<!\w)({_MONTH})\.?[ -]?(?=\d)"
)


def _spaced(text: str) -> str:
    return re.sub(r"[^\S\n]+", " ", visible_text(text))


def _number(words: re.Match[str]) -> str:
    return str(sum(_WORDS[word] for word in re.split("[ -]", words.group())))


def _readings(text: str, word_numbers: re.Pattern[str]) -> tuple[str, str]:
    """As it is compared: no letter case, and digits for number words. "80,443" can be one number
    or two, so there is a reading for each. "10,000" is always one."""

    def joined(found: re.Match[str]) -> str:
        return re.sub("[, ]", "", found.group())

    def listed(found: re.Match[str]) -> str:
        number = found.group()
        return joined(found) if "," in number and number.endswith("0") else number

    plain = word_numbers.sub(_number, _spaced(text).casefold())
    return _THOUSANDS.sub(joined, plain), _THOUSANDS.sub(listed, plain)


def _same_form(number: str) -> str:
    """ "09:00" is "9:00", and "49.00" is "49"."""
    if ":" in number:
        return number.removeprefix("0")
    whole, _, fraction = number.partition(".")
    return number if fraction.strip("0") else whole


def _value(found: re.Match[str]) -> tuple[str, str | None]:
    """A number with its unit, if it has one."""
    return _same_form(found["number"]), _UNIT_OF[found["unit"]] if found["unit"] else None


def _values(text: str) -> list[tuple[str, str | None]]:
    return [_value(found) for found in _VALUE.finditer(text)]


def _in_a_name(found: re.Match[str]) -> bool:
    """As in "/v1/lamps", "zone-1" or "5xx", but not in "v2.4" or "1-500"."""
    before, after = found.string[: found.start()], found.string[found.end() :]
    if "." in found["number"]:
        before = re.sub(r"(?<![\w/-])v\Z", "", before)
    in_front = re.search(r"(?:\w|(?<=[^\W\d])-|(?<!\d)/)\Z", before)
    return in_front is not None or re.match(r"\w", after) is not None


def _says_little(found: re.Match[str]) -> bool:
    """A name, or a 1 that can be a list number or the "one" of the evidence."""
    return _in_a_name(found) or _value(found) == ("1", None)


@dataclass(frozen=True)
class _Source:
    """What one evidence says, or the question."""

    values: frozenset[tuple[str, str | None]]  # of its text only
    words: str  # its text and table header, for what may stand anywhere
    months: frozenset[str]

    def names(self, unit: str) -> bool:
        aliases = [a for a in _UNITS[unit] if a not in _ONLY_AFTER_A_NUMBER and a != "%"]
        pattern = (
            rf"(?<!\w)(?:{_any_of(aliases)})(?!\w)|(?:/ ?|\bper )(?:{_any_of(_UNITS[unit])})\b"
        )
        return (
            re.search(pattern, self.words) is not None
            or (unit == "percent" and "%" in self.words)
            or any(said == unit for _, said in _values(self.words))
        )

    def names_a_rate(self, unit: str) -> bool:
        rates = _RATES.get(unit)
        return self.names(unit) or (
            rates is not None
            and re.search(rf"(?<![^\W\d_])(?:{_any_of(rates)})\b", self.words) is not None
        )

    def has_number(self, number: str) -> bool:
        if any(said == number for said, _ in self.values):
            return True
        date = _ISO_DATE.fullmatch(number)
        return date is not None and self._has_date(*date.groups())

    def _has_date(self, year: str, month: str, day: str) -> bool:
        name = _MONTHS[int(month) - 1][:3].casefold()
        return name in self.months and self.has_number(year) and self.has_number(str(int(day)))

    def has_value(self, number: str, unit: str) -> bool:
        if (number, unit) in self.values:
            return True
        return (number, None) in self.values and self.names(unit)

    def repeats(self, number: str, unit: str | None) -> bool:
        """For the question. A unit elsewhere in it is about something else."""
        return (number, unit) in self.values if unit else self.has_number(number)


def _source(text: str, header: str | None = None) -> _Source:
    whole = f"{text}\n{header or ''}"
    values: list[tuple[str, str | None]] = []
    for reading in _readings(text, _WORD_NUMBER):
        plain = _ONE_UNIT.sub("1 ", reading)
        for form in (_MINUTES.sub(" min", plain), _PORT.sub(r"\1 ", plain)):
            values += _values(form)
    months = _ANY_MONTH.findall(_spaced(whole))
    # "2031-04-05" also says "5 April 2031".
    for year, month, day in _ISO_DATE.findall(visible_text(text)):
        values += [(year, None), (str(int(day)), None)]
        months.append(_MONTHS[int(month) - 1])
    return _Source(
        values=frozenset(values),
        words=_readings(whole, _WORD_NUMBER)[0],
        months=frozenset(name[:3].casefold() for name in months),
    )


def _months_of_dates(claim: str) -> set[str]:
    return {
        (before or after)[:3].casefold()
        for before, after in _MONTH_AT_A_NUMBER.findall(_spaced(claim))
    }


def _has_all(sources: Sequence[_Source], asked: _Source, claim: str) -> bool:
    claim = _RATE.sub(lambda found: f" requests per {_RATE_UNIT[found.group(1)]}", claim)
    only_asked = answers = False
    for found in _VALUE.finditer(claim):
        number, unit = _value(found)
        repeated = asked.repeats(number, unit)
        if any(
            source.has_value(number, unit) if unit else source.has_number(number)
            for source in sources
        ):
            answers = answers or not (repeated or _says_little(found))
        elif repeated and not (unit in _TIME and _BEFORE_A_RATE.search(claim[: found.start()])):
            only_asked = True
        else:
            return False
    if only_asked and not answers:
        return False
    rates = {_UNIT_OF[alias] for alias in _PER.findall(claim)}
    return all(any(source.names_a_rate(unit) for source in sources) for unit in rates)


def has_unknown_value(claim: str, evidence: Sequence[Evidence], question: str) -> bool:
    """Whether the claim has a number, date, version or unit that its evidence does not have.

    It may repeat a number of the question ("2.5 is supported, because the minimum is 2.4"), but
    only next to a number that the evidence has and the question does not. Else it could confirm
    a wrong number of the question. The time of a rate ("per second", "per 10 minutes") and the
    month of a date must always be in the evidence: "how many per second?" is no reason to say
    "600 per second" when the evidence says "600 per minute".
    """
    sources = [_source(one.text, one.header) for one in evidence]
    asked = _source(question)
    readings = _readings(claim, _COUNTED_WORD_NUMBER)
    if not any(_has_all(sources, asked, reading) for reading in readings):
        return True
    return not _months_of_dates(claim) <= {m for source in sources for m in source.months}
