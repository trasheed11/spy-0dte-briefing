"""Offline retry regressions: fake history only, with no waits or outbound calls."""

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, call, patch

import pandas as pd

import spy_evening_review as review
from test_spy_evening_review import (
    PREVIOUS,
    REVIEWED,
    frame,
    supplied_history,
    twenty_prior_dates,
)


class DailyDataRetryTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.capture = redirect_stdout(self.output)
        self.capture.__enter__()
        self.addCleanup(self.capture.__exit__, None, None, None)
        self.sleep_patch = patch.object(review.time, "sleep")
        self.sleep = self.sleep_patch.start()
        self.addCleanup(self.sleep_patch.stop)
        self.prior_dates = twenty_prior_dates()

    def summarize_spy(self, history):
        return review.spy_summary(history, REVIEWED, prior_dates=self.prior_dates)

    def test_first_success_returns_summary_without_waiting(self):
        history = supplied_history()
        fetch = Mock(return_value=history)
        summarize = Mock(side_effect=self.summarize_spy)

        result = review.read_daily_with_retry("SPY", REVIEWED, fetch, summarize)

        self.assertEqual(result, self.summarize_spy(history))
        fetch.assert_called_once_with()
        summarize.assert_called_once_with(history)
        self.sleep.assert_not_called()
        self.assertIn("validated on attempt=1/3", self.output.getvalue())

    def test_fetch_failure_then_success_fetches_again(self):
        history = supplied_history()
        fetch = Mock(side_effect=[ValueError("Temporary provider parse failure"), history])
        summarize = Mock(side_effect=self.summarize_spy)

        close, _ = review.read_daily_with_retry("SPY", REVIEWED, fetch, summarize)

        self.assertAlmostEqual(close, 705.29)
        self.assertEqual(fetch.call_count, 2)
        summarize.assert_called_once_with(history)
        self.assertEqual(self.sleep.call_args_list, [call(20)])
        log = self.output.getvalue()
        self.assertIn("symbol=SPY", log)
        self.assertIn(f"session={REVIEWED}", log)
        self.assertIn("attempt=1/3 stage=fetch", log)
        self.assertIn("ValueError: Temporary provider parse failure", log)
        self.assertIn("validated on attempt=2/3", log)

    def test_missing_session_then_success_retries_validation_with_fresh_history(self):
        history = supplied_history()
        stale = history.drop(pd.Timestamp(REVIEWED, tz="America/New_York"))
        fetch = Mock(side_effect=[stale, history])
        summarize = Mock(side_effect=self.summarize_spy)

        close, text = review.read_daily_with_retry("SPY", REVIEWED, fetch, summarize)

        self.assertAlmostEqual(close, 705.29)
        self.assertIn(f"SPY regular-session data ({REVIEWED}", text)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(summarize.call_count, 2)
        self.assertIs(summarize.call_args_list[0].args[0], stale)
        self.assertIs(summarize.call_args_list[1].args[0], history)
        self.assertEqual(self.sleep.call_args_list, [call(20)])
        log = self.output.getvalue()
        self.assertIn("attempt=1/3 stage=validation", log)
        self.assertIn(f"Expected exactly one daily bar for {REVIEWED}; found 0", log)
        self.assertIn("rows=2", log)
        self.assertIn(f"latest_session={PREVIOUS}", log)
        self.assertIn("matching_rows=0", log)
        self.assertIn("failure location:", log)

    def test_third_attempt_can_recover_after_fetch_and_validation_failures(self):
        history = supplied_history()
        stale = history.drop(pd.Timestamp(REVIEWED, tz="America/New_York"))
        fetch = Mock(side_effect=[TimeoutError("Provider timeout"), stale, history])

        close, _ = review.read_daily_with_retry("SPY", REVIEWED, fetch, self.summarize_spy)

        self.assertAlmostEqual(close, 705.29)
        self.assertEqual(fetch.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(20), call(60)])
        log = self.output.getvalue()
        self.assertIn("attempt=1/3 stage=fetch", log)
        self.assertIn("attempt=2/3 stage=validation", log)
        self.assertIn("validated on attempt=3/3", log)

    def test_exhausted_fetches_raise_last_exception_after_three_total_attempts(self):
        failures = [ValueError(f"Provider failure {number}") for number in range(1, 4)]
        fetch = Mock(side_effect=failures)
        summarize = Mock()

        with self.assertRaises(ValueError) as caught:
            review.read_daily_with_retry("SPY", REVIEWED, fetch, summarize)

        self.assertIs(caught.exception, failures[-1])
        self.assertEqual(fetch.call_count, 3)
        summarize.assert_not_called()
        self.assertEqual(self.sleep.call_args_list, [call(20), call(60)])
        log = self.output.getvalue()
        for attempt in (1, 2, 3):
            self.assertIn(f"attempt={attempt}/3 stage=fetch", log)
        self.assertIn("all 3 attempts failed", log)
        self.assertIn("UNAVAILABLE", log)
        self.assertNotIn("validated on", log)

    def test_retries_never_accept_stale_duplicate_or_invalid_daily_evidence(self):
        history = supplied_history()
        reviewed_row = history.iloc[[-1]]
        histories = {
            "empty": history.iloc[:0],
            "stale": history.drop(pd.Timestamp(REVIEWED, tz="America/New_York")),
            "duplicate": pd.concat([history, reviewed_row]),
            "inconsistent_ohlc": frame([(REVIEWED, [100, 101, 99, 102, 1000])]),
            "nan_close": frame([(REVIEWED, [100, 101, 99, float("nan"), 1000])]),
            "zero_open": frame([(REVIEWED, [0, 101, 99, 100, 1000])]),
        }
        for kind, broken in histories.items():
            with self.subTest(kind=kind):
                self.sleep.reset_mock()
                fetch = Mock(return_value=broken)
                with self.assertRaises(ValueError):
                    review.read_daily_with_retry("SPY", REVIEWED, fetch, self.summarize_spy)
                self.assertEqual(fetch.call_count, 3)
                self.assertEqual(self.sleep.call_args_list, [call(20), call(60)])

    def test_vix_retry_preserves_exact_session_and_change_calculation(self):
        history = frame([
            (PREVIOUS, [24.61, 24.61, 24.61, 24.61, 1]),
            (REVIEWED, [25.40, 25.40, 25.40, 25.40, 1]),
        ])
        fetch = Mock(side_effect=[history.iloc[:-1], history])

        level, text = review.read_daily_with_retry(
            "^VIX", REVIEWED, fetch,
            lambda data: review.vix_summary(data, REVIEWED, PREVIOUS),
        )

        self.assertAlmostEqual(level, 25.40)
        self.assertIn("+0.79 points", text)
        self.assertIn(str(REVIEWED), text)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(self.sleep.call_args_list, [call(20)])

    def test_error_diagnostics_redact_secrets_urls_and_authentication_text(self):
        credentials = {
            "GEMINI_API_KEY": "offline-gemini-credential-92831",
            "GMAIL_APP_PASSWORD": "offline-mail-password-61347",
        }
        message = (
            "Provider parse failure: " + credentials["GEMINI_API_KEY"] + " "
            + credentials["GMAIL_APP_PASSWORD"]
            + " https://user:private-password@data.example.test/history?token=url-token-9183"
            + "\nAuthorization: Bearer header-token-3279"
            + "\nCookie: session=cookie-token-7283"
        )
        fetch = Mock(side_effect=[ValueError(message), supplied_history()])

        with patch.dict(os.environ, credentials):
            close, _ = review.read_daily_with_retry("SPY", REVIEWED, fetch, self.summarize_spy)

        self.assertAlmostEqual(close, 705.29)
        log = self.output.getvalue()
        for secret in [*credentials.values(), "private-password", "url-token-9183",
                       "header-token-3279", "cookie-token-7283", "data.example.test"]:
            self.assertNotIn(secret, log)
        self.assertIn("Provider parse failure", log)
        self.assertIn("REDACTED", log)
        self.assertNotIn("Traceback (most recent call last)", log)
        self.assertLessEqual(len(review.safe_error_detail(ValueError("x" * 5000))), 500)

    def test_process_interrupt_is_not_retried_or_swallowed(self):
        fetch = Mock(side_effect=KeyboardInterrupt())
        summarize = Mock()

        with self.assertRaises(KeyboardInterrupt):
            review.read_daily_with_retry("SPY", REVIEWED, fetch, summarize)

        fetch.assert_called_once_with()
        summarize.assert_not_called()
        self.sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
