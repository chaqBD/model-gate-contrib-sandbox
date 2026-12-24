"""Build one self-contained, readable HTML summary of the bdp-model-gate run
(results/bdp_gate_summary.csv + bdp_gate_all_checks.csv) and write it
straight to the user's Downloads folder.

This is the "punchy" top-level deliverable — the 16 detailed per-flow
reports from run_bdp_gate.py (bdp_model_gate's own report.to_html output)
stay in results/bdp_gate_reports/ for anyone who wants the full evidence.

Usage:
    python scripts/build_summary_report.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DOWNLOADS_DIR = Path.home() / "Downloads"
OUT_PATH = DOWNLOADS_DIR / "bdp_gate_report_synthetic_flows.html"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    summary = pd.read_csv(RESULTS_DIR / "bdp_gate_summary.csv")
    checks = pd.read_csv(RESULTS_DIR / "bdp_gate_all_checks.csv")

    n_flows = len(summary)
    n_blocked = int((summary["Gate_Status"] == "BLOCKED").sum())
    n_pass = int((summary["Gate_Status"] == "PASS").sum())
    n_review = int((summary["Gate_Status"] == "NEEDS_REVIEW").sum())
    r2_min, r2_max = summary["Score"].min(), summary["Score"].max()

    leakage = checks[checks["Check"] == "target_leakage"]
    n_leakage_flows = leakage["Flow_Column"].nunique()

    ae_band = checks[(checks["Check"] == "actual_vs_expected") & (checks["Flag"] == "AE_BAND_RISK")]
    n_ae_flows = ae_band["Flow_Column"].nunique()

    drift = checks[checks["Check"] == "feature_drift"]
    n_drift_flows = drift["Flow_Column"].nunique()

    rows_html = "\n".join(
        f"""<tr>
            <td>{r.Site}</td><td>{r.Flow_Column}</td><td>{r.Champion_Model}</td>
            <td class="num">{r.Score:.3f}</td>
            <td class="num">{r.Blocking_Flags}</td>
            <td class="num">{r.Review_Flags}</td>
            <td><span class="pill blocked">{r.Gate_Status}</span></td>
        </tr>"""
        for r in summary.itertuples()
    )

    leakage_example = leakage.iloc[0]
    ae_example = ae_band.loc[ae_band["Detail"].str.extract(r"by ([\d.]+)%").astype(float)[0].idxmax()]
    drift_example = drift.sort_values("Flow_Column").iloc[0]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>bdp-model-gate: synthetic flow-forecast benchmark</title>
<style>
  :root {{
    --ink: #1a1d23; --sub: #5b6270; --line: #e4e7ec; --bg: #fafbfc;
    --card: #ffffff; --block: #b3261e; --block-bg: #fdecea;
    --review: #9a6700; --review-bg: #fff6e0; --ok: #1a7f37; --accent: #2457c5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 48px 24px 72px; background: var(--bg); color: var(--ink);
    font: 16px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  .wrap {{ max-width: 860px; margin: 0 auto; }}
  h1 {{ font-size: 1.9rem; margin: 0 0 4px; letter-spacing: -0.01em; }}
  .kicker {{ color: var(--sub); font-size: 0.95rem; margin-bottom: 28px; }}
  .headline {{
    display: flex; align-items: center; gap: 18px; background: var(--block-bg);
    border: 1px solid #f3c6c2; border-radius: 14px; padding: 22px 26px; margin-bottom: 32px;
  }}
  .headline .big {{ font-size: 2.6rem; font-weight: 700; color: var(--block); line-height: 1; }}
  .headline .label {{ font-size: 1.05rem; color: #7a2a24; }}
  .stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 36px; }}
  .stat {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; }}
  .stat .n {{ font-size: 1.6rem; font-weight: 700; }}
  .stat .l {{ color: var(--sub); font-size: 0.85rem; margin-top: 2px; }}
  h2 {{ font-size: 1.2rem; margin: 40px 0 10px; }}
  p {{ margin: 0 0 14px; }}
  .finding {{
    background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--block);
    border-radius: 8px; padding: 16px 20px; margin-bottom: 16px;
  }}
  .finding.review {{ border-left-color: var(--review); }}
  .finding h3 {{ margin: 0 0 6px; font-size: 1.02rem; }}
  .finding .count {{ color: var(--sub); font-size: 0.88rem; }}
  code.ev {{
    display: block; margin-top: 8px; background: #f3f4f6; border-radius: 6px;
    padding: 9px 12px; font-size: 0.82rem; color: #3a3f4b; white-space: pre-wrap;
  }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; }}
  th {{ color: var(--sub); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }}
  .pill.blocked {{ background: var(--block-bg); color: var(--block); }}
  .so-what {{ background: #eef3ff; border: 1px solid #cbd9f8; border-radius: 10px; padding: 18px 22px; margin: 28px 0; }}
  .so-what h2 {{ margin-top: 0; color: var(--accent); }}
  footer {{ margin-top: 48px; padding-top: 18px; border-top: 1px solid var(--line); color: var(--sub); font-size: 0.82rem; }}
  footer a {{ color: var(--accent); }}
</style>
</head>
<body>
<div class="wrap">

  <div class="kicker">bdp-model-gate v0.7.0 &middot; pre-deployment gate run on 16 synthetic flow-forecast models</div>
  <h1>Every model that looked ready wasn't.</h1>

  <div class="headline">
    <div class="big">{n_blocked}/{n_flows}</div>
    <div class="label">flow-forecast models <strong>BLOCKED</strong> by the gate before deployment &mdash;
      despite every one scoring {pct(r2_min)}&ndash;{pct(r2_max)} R&sup2; on its own benchmark.</div>
  </div>

  <div class="stats">
    <div class="stat"><div class="n">{r2_min:.3f}&ndash;{r2_max:.3f}</div><div class="l">R&sup2; range (all "good")</div></div>
    <div class="stat"><div class="n">{n_leakage_flows}/{n_flows}</div><div class="l">flows: near-term lag drives &ge;94% of the score</div></div>
    <div class="stat"><div class="n">{n_ae_flows}/{n_flows}</div><div class="l">flows: &gt;10% bias in at least one prediction band</div></div>
  </div>

  <p>
    We benchmarked 5 models (Ridge, RandomForest, XGBoost, a voting ensemble, and a
    test-R&sup2;-weighted blend) against 16 synthetic multi-site flow-sensor columns, picked
    the best model per flow, then ran each champion through <code>bdp_model_gate</code>'s
    default structured-regression checks. The benchmark said every one of them was excellent.
    The gate disagreed, on all 16 &mdash; for three specific, explainable reasons.
  </p>

  <h2>Why the gate said no</h2>

  <div class="finding">
    <h3>1. The model is barely more than "last reading in, last reading out"</h3>
    <div class="count">target_leakage &middot; blocking &middot; {n_leakage_flows}/{n_flows} flows</div>
    <p style="margin-top:8px">A single lag or rolling-mean feature, alone, reaches 94&ndash;100% of the
      full model's R&sup2; on every flow. The 5-model horse race was real, but most of what it measured
      was how well each model could copy the most recent reading forward &mdash; not genuine multi-factor
      forecasting skill.</p>
    <code class="ev">{leakage_example.Detail}</code>
  </div>

  <div class="finding">
    <h3>2. Error is hiding inside specific value ranges, not the average</h3>
    <div class="count">actual_vs_expected (AE_BAND_RISK) &middot; blocking &middot; {n_ae_flows}/{n_flows} flows</div>
    <p style="margin-top:8px">Aggregate R&sup2; looks uniform, but split by prediction decile, six flows
      have a band where predicted and actual diverge by well over the 10% tolerance &mdash; in the worst
      case by over 3x. A single top-line metric would never have shown this.</p>
    <code class="ev">{ae_example.Flow_Column}: {ae_example.Detail}</code>
  </div>

  <div class="finding review">
    <h3>3. Six months isn't enough history for a calendar-aware model</h3>
    <div class="count">feature_drift &middot; review (non-blocking) &middot; {n_drift_flows}/{n_flows} flows</div>
    <p style="margin-top:8px">A chronological 80/20 split over just 182 days means training and test sets
      fall in different calendar months almost by construction &mdash; so month/quarter features look
      "drifted" even though nothing is actually wrong. Mechanical, not a model defect, but worth knowing
      before trusting a calendar feature trained on a single season.</p>
    <code class="ev">{drift_example.Flow_Column}: {drift_example.Detail}</code>
  </div>

  <div class="so-what">
    <h2>So what</h2>
    <p style="margin-bottom:0">This is exactly the scenario bdp-model-gate is built for: a benchmark
      full of confident, green numbers, and a gate that asks a sharper question of each one. Nothing
      here means the models are useless &mdash; it means a human should look at near-term-lag reliance,
      the worst-decile bias, and the data-span limitation before any of these ships. None of this used
      real data: everything is a seeded synthetic dataset built to have a plausible shape for testing
      the gate itself.</p>
  </div>

  <h2>All 16 results</h2>
  <table>
    <thead><tr><th>Site</th><th>Flow</th><th>Champion model</th><th>R&sup2;</th><th>Blocking</th><th>Review</th><th>Verdict</th></tr></thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>

  <footer>
    Generated locally from <code>model-gate-contrib-sandbox</code> (synthetic data, seed=42).
    Full per-flow bdp_model_gate reports (with plots) are in <code>results/bdp_gate_reports/</code>;
    the raw check-level data is in <code>results/bdp_gate_all_checks.csv</code>.
    Not a contribution to, and not affiliated with, <code>vanjy-eng/model-gate</code>.
  </footer>

</div>
</body>
</html>
"""

    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
