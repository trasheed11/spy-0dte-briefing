"""Manual smoke test: one authenticated backup request, no Gmail or Gemini."""
from datetime import datetime
from unittest.mock import Mock, patch

import requests
import spy_evening_review as review


def main():
    reviewed, _, _, _ = review.session_pair(datetime.now(review.AZ_TZ))
    prior = review.previous_session_dates(reviewed)
    try:
        history = review.alpha_vantage_spy_history(requests)
        close, _ = review.checked_alpha_spy_summary(history, reviewed, prior)
        # Require complete coverage in this diagnostic. In production, gaps
        # disable the affected comparisons while retaining valid daily prices.
        for day in prior:
            bar = review.exact_daily_row(history, day)
            review.checked_ohlc(bar)
            review.valid_price(bar["Volume"], "Volume")
        row = review.exact_daily_row(history, reviewed)
        # Exercise failover with the real, already validated response.
        yahoo = Mock(side_effect=TimeoutError("simulated Yahoo failure"))
        with patch.object(review.time, "sleep"):
            recovered, _, source = review.read_spy_with_backup(
                reviewed, prior, yahoo, lambda: history)
        if recovered != close or yahoo.call_count != 3 or "Alpha Vantage" not in source:
            raise ValueError("Failover did not return the validated backup")
        print(f"Alpha Vantage authenticated daily data: PASS ({reviewed})")
        print("All 21 required sessions and failover after three Yahoo failures: PASS")
        for field in ("Open", "High", "Low", "Close"):
            print(f"{field}: {row[field]:.2f}")
        print(f"Volume: {row['Volume']:.0f}")
        print("No evening email sent; no Gemini or Gmail call made.")
    except Exception as exc:
        print(f"Backup verification FAILED: {type(exc).__name__}: {review.safe_error_detail(exc)}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
