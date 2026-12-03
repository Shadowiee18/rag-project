"""Today's date where the students are: BUas is in Breda, so Dutch time (Europe/Amsterdam: CET, CEST in summer).

Not the computer's own time zone: a container runs in UTC, where from midnight until 01:00 (02:00 in summer) Dutch
time it is still yesterday, so a Monday-morning question would get last week, or the last day of the previous block.
The time zone rules come from the system or, where it has none (Windows), from the tzdata package.
"""

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

TIME_ZONE = ZoneInfo("Europe/Amsterdam")


def today(now: datetime | None = None) -> date:
    """Today's date in Dutch time. now: a moment with a time zone, instead of this one (tests)."""
    return (now or datetime.now(timezone.utc)).astimezone(TIME_ZONE).date()
