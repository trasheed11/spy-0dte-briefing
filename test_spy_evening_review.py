"""Offline data and scheduling checks; never call providers, Gemini, or SMTP."""

import importlib.util
import unittest
from datetime import date, datetime

import pandas as pd

import spy_evening_review as review


REVIEWED = date(2026, 12, 11)
PREVIOUS = date(2026, 12, 10)


def frame(rows):
    """Make the same dated daily-index shape that the data provider supplies."""
    dates, values = zip(*rows)
    return pd.DataFrame(
        values,
        index=pd.DatetimeIndex(dates, tz="America/New_York"),
        columns=["Open", "High", "Low", "Close", "Volume"],
    )


def twenty_prior_dates():
    candidates = pd.bdate_range(end="2026-12-10", periods=30)
    # Thanksgiving is not an NYSE session. The shortened Nov 27 session is.
    return [d.date() for d in candidates if d.date() != date(2026, 11, 26)][-20:]


def supplied_history():
    return frame([
        (date(2026, 12, 9), [722.22, 727.64, 714.55, 724.75, 46_578_773]),
        (PREVIOUS, [717.96, 725.58, 702.75, 703.50, 69_841_453]),
        (REVIEWED, [702.84, 711.43, 701.79, 705.29, 61_104_900]),
    ])


def matching_lines(text, *words):
    return "\n".join(
        line for line in text.splitlines()
        if all(word.lower() in line.lower() for word in words)
    )


class DailyEvidenceTests(unittest.TestCase):
    def test_friday_keeps_two_return_definitions_and_closing_location(self):
        close, text = review.spy_summary(
            supplied_history(), REVIEWED, prior_dates=twenty_prior_dates()
        )
        self.assertAlmostEqual(close, 705.29)
        open_return = matching_lines(text, "open-to-close")
        close_return = matching_lines(text, "close-to-close")
        self.assertIn("+2.45", open_return)
        self.assertIn("+0.35%", open_return)
        self.assertIn("+1.79", close_return)
        self.assertIn("+0.25%", close_return)
        self.assertIn("9.64", text)
        self.assertIn("6.14", text)
        self.assertRegex(text, r"36\.3\d*%")
        self.assertIn("61,104,900", text)

    def test_missing_immediate_prior_close_is_not_replaced_with_older_close(self):
        history = supplied_history().drop(pd.Timestamp(PREVIOUS, tz="America/New_York"))
        close, text = review.spy_summary(history, REVIEWED, prior_dates=twenty_prior_dates())
        self.assertAlmostEqual(close, 705.29)
        self.assertIn("UNAVAILABLE", matching_lines(text, "close-to-close"))
        self.assertNotIn("-19.46", matching_lines(text, "close-to-close"))

    def test_comparisons_use_exactly_prior_sessions_excluding_current_and_future(self):
        prior = twenty_prior_dates()
        rows = [(day, [100, 105, 95, 100, 1_000]) for day in prior]
        rows += [
            (REVIEWED, [100, 110, 90, 105, 2_000]),
            (date(2026, 12, 14), [100, 1_000, 1, 900, 9_999_999]),
        ]
        _, text = review.spy_summary(frame(rows), REVIEWED, prior_dates=prior)
        range_line = matching_lines(text, "range", "prior")
        volume_line = matching_lines(text, "volume", "prior")
        self.assertIn("10.00", range_line)
        self.assertIn("1,000", volume_line)
        for line in (range_line, volume_line):
            self.assertRegex(line, r"2\.0+\s*[x×]")

    def test_missing_baseline_day_does_not_silently_shorten_comparison(self):
        prior = twenty_prior_dates()
        rows = [(day, [100, 105, 95, 100, 1_000]) for day in prior[1:]]
        rows.append((REVIEWED, [100, 110, 90, 105, 2_000]))
        _, text = review.spy_summary(frame(rows), REVIEWED, prior_dates=prior)
        self.assertIn("UNAVAILABLE", matching_lines(text, "range", "prior"))
        self.assertIn("UNAVAILABLE", matching_lines(text, "volume", "prior"))

    def test_missing_or_duplicate_reviewed_bar_is_rejected(self):
        history = supplied_history()
        missing = history.drop(pd.Timestamp(REVIEWED, tz="America/New_York"))
        duplicate = pd.concat([history, history.iloc[[-1]]])
        for broken in (missing, duplicate):
            with self.subTest(kind="missing" if broken is missing else "duplicate"):
                with self.assertRaises(ValueError):
                    review.exact_daily_row(broken, REVIEWED)

    def test_inconsistent_ohlc_is_rejected_and_zero_range_is_handled(self):
        bad = frame([(REVIEWED, [100, 101, 99, 102, 1000])])
        with self.assertRaises(ValueError):
            review.spy_summary(bad, REVIEWED, prior_dates=twenty_prior_dates())
        flat = frame([(REVIEWED, [100, 100, 100, 100, 1000])])
        close, text = review.spy_summary(flat, REVIEWED, prior_dates=twenty_prior_dates())
        self.assertEqual(close, 100)
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("inf%", text.lower())

    def test_vix_change_requires_the_exact_previous_session(self):
        history = frame([
            (date(2026, 12, 9), [20, 20, 20, 20, 1]),
            (PREVIOUS, [24, 24, 24, 24, 1]),
            (REVIEWED, [23.25, 23.25, 23.25, 23.25, 1]),
        ])
        level, text = review.vix_summary(history, REVIEWED, PREVIOUS)
        self.assertEqual(level, 23.25)
        self.assertIn("-0.75", text)
        self.assertIn(str(REVIEWED), text)
        missing = history.drop(pd.Timestamp(PREVIOUS, tz="America/New_York"))
        level, text = review.vix_summary(missing, REVIEWED, PREVIOUS)
        self.assertEqual(level, 23.25)
        self.assertIn("UNAVAILABLE", text)
        self.assertNotIn("+3.25", text)


@unittest.skipUnless(importlib.util.find_spec("exchange_calendars"), "exchange_calendars required")
class SessionCalendarTests(unittest.TestCase):
    def test_friday_evening_and_weekend_review_friday_for_monday(self):
        for reference in ("2026-12-11T19:58:00", "2026-12-12T05:00:00"):
            with self.subTest(reference=reference):
                reviewed, target, opens, closes = review.session_pair(
                    datetime.fromisoformat(reference).replace(tzinfo=review.AZ_TZ)
                )
                self.assertEqual((reviewed, target), (REVIEWED, date(2026, 12, 14)))
                self.assertEqual(opens.strftime("%H:%M"), "07:30")
                self.assertEqual(closes.strftime("%H:%M"), "14:00")

    def test_short_session_close_buffer_uses_exchange_hours(self):
        before_buffer = datetime(2026, 11, 27, 11, 29, tzinfo=review.AZ_TZ)
        at_buffer = datetime(2026, 11, 27, 11, 30, tzinfo=review.AZ_TZ)
        reviewed, target, _, closes = review.session_pair(before_buffer)
        self.assertEqual((reviewed, target), (date(2026, 11, 25), date(2026, 11, 27)))
        self.assertEqual(closes.strftime("%H:%M"), "11:00")
        reviewed, target, _, _ = review.session_pair(at_buffer)
        self.assertEqual((reviewed, target), (date(2026, 11, 27), date(2026, 11, 30)))

    def test_prior_window_has_twenty_expected_sessions_and_excludes_holiday(self):
        actual = review.previous_session_dates(REVIEWED, count=20)
        self.assertEqual(actual, twenty_prior_dates())


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeRequests:
    def __init__(self, payload):
        self.payload = payload

    def get(self, *args, **kwargs):
        return FakeResponse(self.payload)


def calendar_payload(events=None):
    if events is None:
        events = [{
            "currency": "USD", "impact": "medium",
            "time": "2026-12-14T13:30:00Z", "title": "Fed's Musalem speech",
            "status": "scheduled", "confidence": "official",
            "forecast": 0, "previous": 0,
        }]
    return {
        "events": events, "count": len(events),
        "from": "2026-12-14T07:00:00Z", "to": "2026-12-15T07:00:00Z",
    }


class EconomicCalendarTests(unittest.TestCase):
    def test_provider_official_label_does_not_become_independent_verification(self):
        text = review.economic_calendar(FakeRequests(calendar_payload()), date(2026, 12, 14))
        self.assertIn("06:30 AM MST", text)
        self.assertRegex(text.lower(), r"not independently verified|time unverified")
        self.assertRegex(text, r"Forecast:\s*0\b")
        self.assertRegex(text, r"Previous:\s*0\b")

    def test_naive_release_timestamp_cannot_be_presented_as_known_phoenix_time(self):
        payload = calendar_payload()
        payload["events"][0]["time"] = "2026-12-14T06:30:00"
        text = review.economic_calendar(FakeRequests(payload), date(2026, 12, 14))
        self.assertNotIn("06:30 AM MST", text)
        self.assertRegex(text.lower(), r"unavailable|missing|invalid|skipped|could not be validated")

    def test_partial_empty_feed_is_not_a_claim_of_no_catalysts(self):
        payload = calendar_payload(events=[])
        payload["to"] = "2026-12-14T12:00:00Z"
        text = review.economic_calendar(FakeRequests(payload), date(2026, 12, 14))
        self.assertRegex(text.lower(), r"does not cover|partial|incomplete")
        self.assertRegex(text.lower(), r"verify|unverified|not establish")


if __name__ == "__main__":
    unittest.main()
