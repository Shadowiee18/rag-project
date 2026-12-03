"""Today's date is the Dutch one, whatever the computer's time zone (a container runs in UTC)."""

from datetime import date, datetime, timedelta, timezone

from ragapp import clock


def test_just_after_midnight_in_breda_is_already_the_next_day():
    winter = datetime(2026, 11, 29, 23, 30, tzinfo=timezone.utc)  # 00:30 on Monday 30 November in Breda (CET)
    assert clock.today(winter) == date(2026, 11, 30)
    summer = datetime(2027, 6, 30, 22, 30, tzinfo=timezone.utc)  # 00:30 on 1 July (CEST, two hours ahead)
    assert clock.today(summer) == date(2027, 7, 1)


def test_before_midnight_in_breda_it_is_still_today():
    assert clock.today(datetime(2026, 11, 29, 22, 59, tzinfo=timezone.utc)) == date(2026, 11, 29)


def test_any_time_zone_gives_the_dutch_date():
    tokyo = timezone(timedelta(hours=9))
    assert clock.today(datetime(2026, 11, 30, 8, 0, tzinfo=tokyo)) == date(2026, 11, 30)  # 00:00 in Breda
