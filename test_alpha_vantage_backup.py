"""Offline regression tests for SPY provider failover; no network or real keys."""
import os
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import spy_evening_review as review
from test_spy_evening_review import REVIEWED, frame, twenty_prior_dates


def valid_history():
    return frame([(day, [100, 105, 95, 101, 1000])
                  for day in [*twenty_prior_dates(), REVIEWED]])


def payload():
    return {"Meta Data": {"2. Symbol": "SPY"}, "Time Series (Daily)": {
        day.date().isoformat(): {"1. open": str(row.Open), "2. high": str(row.High),
                                 "3. low": str(row.Low), "4. close": str(row.Close),
                                 "5. volume": str(row.Volume)}
        for day, row in valid_history().iterrows()
    }}


class AlphaVantageTests(unittest.TestCase):
    def setUp(self):
        self.key = patch.dict(os.environ, {"ALPHA_VANTAGE_API_KEY": "fake-test-key"})
        self.key.start()
        self.addCleanup(self.key.stop)
        self.sleep = patch.object(review.time, "sleep")
        self.sleep.start()
        self.addCleanup(self.sleep.stop)
        self.prior = twenty_prior_dates()

    def fake_requests(self, data):
        requests = Mock()
        requests.get.return_value.json.return_value = data
        return requests

    def test_compact_raw_endpoint_preserves_dates_and_ohlcv(self):
        requests = self.fake_requests(payload())
        data = review.alpha_vantage_spy_history(requests)
        expected = valid_history().astype(float).tz_convert(review.NY_TZ)
        pd.testing.assert_frame_equal(data, expected, check_freq=False)
        params = requests.get.call_args.kwargs["params"]
        self.assertEqual(params["function"], "TIME_SERIES_DAILY")
        self.assertEqual(params["symbol"], "SPY")
        self.assertEqual(params["outputsize"], "compact")
        requests.get.return_value.raise_for_status.assert_called_once()

    def test_provider_error_rate_limit_and_wrong_symbol_rejected(self):
        for data in [{"Note": "limit"}, {"Information": "premium"}, {"Error Message": "bad"},
                     {"Meta Data": {"2. Symbol": "QQQ"}, "Time Series (Daily)": {}}]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                review.alpha_vantage_spy_history(self.fake_requests(data))

    def test_missing_secret_never_calls_provider(self):
        requests = Mock()
        with patch.dict(os.environ, {"ALPHA_VANTAGE_API_KEY": ""}), self.assertRaises(ValueError):
            review.alpha_vantage_spy_history(requests)
        requests.get.assert_not_called()

    def test_bad_price_and_invalid_date_cannot_replace_reviewed_bar(self):
        data = payload()
        series = data["Time Series (Daily)"]
        series["not-a-date"] = dict(series[REVIEWED.isoformat()])
        series[REVIEWED.isoformat()]["4. close"] = "NaN"
        history = review.alpha_vantage_spy_history(self.fake_requests(data))
        with self.assertRaises(ValueError):
            review.checked_alpha_spy_summary(history, REVIEWED, self.prior)

    def test_damage_outside_comparison_window_does_not_hide_good_prices(self):
        data = payload()
        data["Time Series (Daily)"]["2026-10-15"] = {"4. close": "NaN"}
        history = review.alpha_vantage_spy_history(self.fake_requests(data))
        close, text = review.checked_alpha_spy_summary(history, REVIEWED, self.prior)
        self.assertEqual(close, 101)
        self.assertIn("1.00x", text)

    def test_missing_prior_session_disables_comparisons_without_substitution(self):
        data = payload()
        del data["Time Series (Daily)"][self.prior[-1].isoformat()]
        history = review.alpha_vantage_spy_history(self.fake_requests(data))
        close, text = review.checked_alpha_spy_summary(history, REVIEWED, self.prior)
        self.assertEqual(close, 101)
        self.assertIn("19/20 expected bars usable", text)
        self.assertIn("no older bar substituted", text)
        self.assertNotIn("1.00x", text)

    def test_yahoo_success_never_calls_backup(self):
        alpha = Mock()
        close, text, source = review.read_spy_with_backup(
            REVIEWED, self.prior, Mock(return_value=valid_history()), alpha)
        self.assertEqual(close, 101)
        self.assertIn("Yahoo", source)
        self.assertNotIn("Volume caution", text)
        alpha.assert_not_called()

    def test_three_failed_yahoo_attempts_then_alpha(self):
        yahoo = Mock(side_effect=TimeoutError("offline"))
        alpha = Mock(return_value=valid_history())
        close, text, source = review.read_spy_with_backup(REVIEWED, self.prior, yahoo, alpha)
        self.assertEqual(yahoo.call_count, 3)
        alpha.assert_called_once()
        self.assertEqual(close, 101)
        self.assertIn("Alpha Vantage", source)
        self.assertIn("Volume caution", text)
        self.assertIn("Alpha Vantage only", text)
        self.assertIn("1.00x", text)

    def test_yahoo_recovers_without_alpha(self):
        history = valid_history()
        alpha = Mock()
        yahoo = Mock(side_effect=[history.iloc[:-1], history])
        self.assertIn("Yahoo", review.read_spy_with_backup(REVIEWED, self.prior, yahoo, alpha)[2])
        alpha.assert_not_called()

    def test_backup_rejects_stale_duplicate_or_invalid_reviewed_bar(self):
        history = valid_history()
        bad_ohlc = history.copy()
        bad_ohlc.iloc[-1, 1] = 99
        bad_vol = history.copy()
        bad_vol.iloc[-1, -1] = 0
        for data in (history.iloc[:-1], pd.concat([history, history.iloc[-1:]]),
                     bad_ohlc, bad_vol):
            with self.subTest(data=data):
                result = review.read_spy_with_backup(
                    REVIEWED, self.prior, Mock(side_effect=ValueError("Yahoo failed")),
                    Mock(return_value=data))
                self.assertIsNone(result[0])
                self.assertIn("UNAVAILABLE", result[1])
                self.assertIn("no older quote substituted", result[1])

    def test_both_fail_explicit_unavailable(self):
        result = review.read_spy_with_backup(
            REVIEWED, self.prior, Mock(side_effect=TimeoutError("offline")),
            Mock(side_effect=ValueError("backup failed")))
        self.assertIsNone(result[0])
        self.assertIn("UNAVAILABLE", result[2])


if __name__ == "__main__":
    unittest.main()
