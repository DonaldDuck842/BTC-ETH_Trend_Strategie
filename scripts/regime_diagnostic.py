#!/usr/bin/env python3
"""Regime diagnostic: can any standard indicator tell when the strategy loses?

Pure diagnosis. The live specification is frozen and is not changed here; a
finding would be a hypothesis to confirm on fresh data, not a rule to adopt.

Five textbook indicators, default parameters, no tuning. Each is oriented so
that a LOW value means "sideways / quiet":

  bb_width    Bollinger band width (20, 2): (upper - lower) / middle
  bb_expand   change of the band width over 5 days (bands opening up)
  bb_dist     distance of the close from the middle band, in band units (|z|)
  adx         Wilder's ADX (14)
  anti_chop   negative Choppiness Index (14)

Every indicator is measured at the close of day t-1 (shift marked below),
turned into a rolling 365-day percentile rank (no full-sample look-ahead) and
cut into five fixed buckets: Q1 = most sideways, Q5 = most trending.

Target: net PnL of the live specification (ensemble long/short + volatility
targeting, 10 bps) on day t and over the next 10 days, BTC and ETH legs pooled.

Pre-registered criterion "a filter has a chance", per indicator (all three):
  (a) the strategy loses money net in Q1,
  (b) one-sided block-bootstrap test of (Q1 - rest) < 0 at the 99 % level
      (Bonferroni for five indicators, 20-day blocks, 2000 draws),
  (c) Q1 is worse than the rest in at least 3 of 4 sub-periods.
Otherwise: no filter. No second run with other windows or thresholds.

Also reported, as a ceiling: how much return the portfolio would gain per year
if it were simply flat in Q1 (ignores the extra trading costs of stepping out
and back in, so the real benefit of any filter is smaller).

    python scripts/regime_diagnostic.py               # real run (Colab)
    python scripts/regime_diagnostic.py --synthetic   # smoke test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from btc_predict.daily import backtest, build_positions, load_daily  # noqa: E402
from btc_predict.data import make_synthetic, resample  # noqa: E402

SYMBOLS = ("BTCUSDT", "ETHUSDT")
COST = 10.0
FWD = 10
RANK_WINDOW = 365
RANK_MIN = 180
BOOT_DRAWS = 2000
BOOT_BLOCK = 20
N_INDICATORS = 5
ALPHA = 0.05 / N_INDICATORS          # Bonferroni: one-sided 1 % per indicator
SUBPERIODS = [("2018-2020", "2018-01-01", "2020-12-31"),
              ("2021-2022", "2021-01-01", "2022-12-31"),
              ("2023-2024", "2023-01-01", "2024-12-31"),
              ("2025-2026", "2025-01-01", "2026-12-31")]
LABELS = ["Q1 sideways", "Q2", "Q3", "Q4", "Q5 trend"]


def true_range(d: pd.DataFrame) -> pd.Series:
    pc = d["close"].shift(1)
    return pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(),
                      (d["low"] - pc).abs()], axis=1).max(axis=1)


def adx(d: pd.DataFrame, n: int = 14) -> pd.Series:
    up, dn = d["high"].diff(), -d["low"].diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    atr = true_range(d).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def choppiness(d: pd.DataFrame, n: int = 14) -> pd.Series:
    rng = (d["high"].rolling(n).max() - d["low"].rolling(n).min()).replace(0, np.nan)
    return 100 * np.log10(true_range(d).rolling(n).sum() / rng) / np.log10(n)


def indicators(d: pd.DataFrame) -> pd.DataFrame:
    """Raw indicators, oriented so that low = sideways."""
    mid = d["close"].rolling(20).mean()
    sd = d["close"].rolling(20).std()
    width = 4 * sd / mid
    return pd.DataFrame({
        "bb_width": width,
        "bb_expand": width / width.shift(5) - 1,
        "bb_dist": (d["close"] - mid).abs() / sd.replace(0, np.nan),
        "adx": adx(d),
        "anti_chop": -choppiness(d),
    })


def leg_panel(daily: pd.DataFrame, sym: str) -> pd.DataFrame:
    bt = backtest(build_positions(daily, None, allow_short=True, ensemble=True), COST)
    rank = indicators(daily).rolling(RANK_WINDOW, min_periods=RANK_MIN).rank(pct=True)
    rank = rank.shift(1)                                  # >>> SHIFT: no look-ahead
    out = rank.copy()
    out["sym"] = sym
    out["pnl_1d"] = bt["pnl"]
    out["pnl_10d"] = bt["pnl"][::-1].rolling(FWD, min_periods=FWD).sum()[::-1]
    out["turnover"] = bt["turnover"]
    out["abs_pos"] = bt["pos"].shift(1).abs()
    return out.dropna()


def boot_upper(q1: np.ndarray, rest: np.ndarray, seed: int = 7) -> float:
    """Upper end of the one-sided (1 - ALPHA) interval of mean(Q1) - mean(rest)."""
    rng = np.random.default_rng(seed)

    def draw(x: np.ndarray) -> float:
        n = len(x)
        k = int(np.ceil(n / BOOT_BLOCK))
        starts = rng.integers(0, max(n - BOOT_BLOCK, 1), size=k)
        idx = (starts[:, None] + np.arange(BOOT_BLOCK)).reshape(-1)[:n]
        return float(x[np.clip(idx, 0, n - 1)].mean())

    diffs = np.array([draw(q1) - draw(rest) for _ in range(BOOT_DRAWS)])
    return float(np.percentile(diffs, 100 * (1 - ALPHA)))


def analyse(df: pd.DataFrame, col: str, years: float) -> dict:
    bucket = pd.cut(df[col], [0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=LABELS,
                    include_lowest=True)
    total = df["pnl_1d"].sum()
    rows = []
    for q, g in df.groupby(bucket, observed=True):
        rows.append({
            "bucket": q, "days": len(g),
            "pnl_bps_day": round(g["pnl_1d"].mean() * 1e4, 2),
            "pnl_pa_%": round(g["pnl_1d"].mean() * 365 * 100, 1),
            "hit_rate": round(float((g["pnl_1d"] > 0).mean()), 3),
            "pnl_10d_%": round(g["pnl_10d"].mean() * 100, 2),
            "share_of_pnl_%": round(g["pnl_1d"].sum() / total * 100, 1),
            "turnover_day": round(g["turnover"].mean(), 3),
            "avg_abs_pos": round(g["abs_pos"].mean(), 2),
        })
    print(f"\n== {col} ==")
    print(pd.DataFrame(rows).to_string(index=False))

    is_q1 = bucket == LABELS[0]
    q1 = df.loc[is_q1, "pnl_1d"].to_numpy()
    rest = df.loc[~is_q1, "pnl_1d"].to_numpy()
    upper = boot_upper(q1, rest)
    hits = n_sub = 0
    for _, s, e in SUBPERIODS:
        seg, seg_q1 = df.loc[s:e], is_q1.loc[s:e]
        if len(seg) < 100 or seg_q1.sum() < 20:
            continue
        n_sub += 1
        hits += int(seg.loc[seg_q1, "pnl_1d"].mean() < seg.loc[~seg_q1, "pnl_1d"].mean())
    crit_a = q1.mean() < 0
    crit_b = upper < 0
    crit_c = hits >= 3 if n_sub >= 4 else (n_sub > 0 and hits == n_sub)
    # Portfolio return per year gained by being flat in Q1 (each leg is half the book).
    ceiling = -0.5 * q1.sum() / years * 100
    return {"indicator": col, "q1_bps_day": round(q1.mean() * 1e4, 2),
            "rest_bps_day": round(rest.mean() * 1e4, 2),
            "boot_upper_bps": round(upper * 1e4, 2),
            "worse_in_phases": f"{hits}/{n_sub}",
            "a": "yes" if crit_a else "no", "b": "yes" if crit_b else "no",
            "c": "yes" if crit_c else "no",
            "ceiling_gain_pa_%": round(ceiling, 1),
            "chance": "YES" if (crit_a and crit_b and crit_c) else "no"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-07-31")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    panels = []
    for i, sym in enumerate(SYMBOLS):
        if args.synthetic:
            daily = resample(make_synthetic("2019-01-01", "2023-01-01",
                                            seed=111 + i), "1d")
            panels.append(leg_panel(daily, sym))
        else:
            warm = max(pd.Timestamp(args.start) - pd.Timedelta(days=290),
                       pd.Timestamp("2017-08-01"))
            daily = load_daily(sym, warm.strftime("%Y-%m-%d"), args.end, Path("data"))
            panels.append(leg_panel(daily.loc[:args.end], sym).loc[args.start:args.end])
    df = pd.concat(panels).sort_index()
    years = df.index.normalize().nunique() / 365
    print(f"Sample: {df.index.min().date()} .. {df.index.max().date()}, "
          f"{len(df)} leg-days ({years:.1f} years)")

    cols = ["bb_width", "bb_expand", "bb_dist", "adx", "anti_chop"]
    summary = [analyse(df, c, years) for c in cols]
    pd.set_option("display.width", 250)
    print("\n== Summary (criterion per indicator; (b) is one-sided at "
          f"{100 * (1 - ALPHA):.0f} %) ==")
    print(pd.DataFrame(summary).to_string(index=False))
    winners = [s["indicator"] for s in summary if s["chance"] == "YES"]
    if winners:
        print(f"\n=> A filter has a chance for: {', '.join(winners)}. Next step: "
              "one pre-registered rule with a fixed threshold, confirmed on "
              "fresh data before anything goes live.")
    else:
        print("\n=> NO FILTER: none of the five indicators identifies the "
              "strategy's losing phases in advance. No rule, no second run "
              "with other windows.")
    print("Reading the ceiling: return per year the portfolio would gain by "
          "being flat in Q1, before the extra costs of stepping out and in. "
          "A negative value means Q1 was profitable and a filter would cost money.")


if __name__ == "__main__":
    main()
