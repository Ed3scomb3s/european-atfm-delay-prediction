# Agent 05 — Network feature engineering

## TL;DR

Ship three new L3 features — `upstream_spike_p95` (per-airport training-only p95 flag), `upstream_hub_filtered` (upstream exposure restricted to `pagerank>0.02` origins), and `upstream_2hop` (W²-propagated delay from `t-2`). CV MAE deltas vs baseline 302.43 are −0.75, −0.53, −0.44 min. Fold std (~58) dwarfs these, so gains are marginal: stack with other agents’ wins, not standalone victories.

## What I tried

Baseline = current L1+L2+L3 (19+6+6 features). One candidate at a time, 5-fold TimeSeriesSplit on `train.parquet`, LGBM with the exact params/early-stop/categorical handling from `src/train_models.py`, `random_state=42`.

All candidates are L3. `U(t)` ≡ existing `upstream_delay_exposure`, already built from `y[t−1]`.

1. `upstream_decay3` — 0.5·U(t) + 0.3·U(t−1) + 0.2·U(t−2).
2. `upstream_dod_change` — `U(t) − U(t−1)` per airport.
3. `upstream_hub_filtered` — rebuild numerator/denominator using only origins with `pagerank(i, ym) > 0.02`. Pagerank is structural (flight counts), not delay-derived → no leakage.
4. `upstream_2hop` — col-stochastic W̃ (each column / in-flights); W̃² applied to `y[t−2]` (= `delay_lag_2`) → leakage-safe.
5. `upstream_ratio_baseline` — `U(t) / (delay_roll7_mean + 1)`.
6. `pagerank_x_lag1` — `pagerank · delay_lag_1`.
7. `upstream_per_indeg` — `U(t) / (weighted_in_degree + 1)`.
8. `upstream_spike_p95` — `U(t) > q95_per_airport`, where `q95` is fit per fold on the training slice only.

Also the top-2 combo `spike_p95 + hub_filtered`.

## Evidence (5-fold CV MAE, baseline = 302.43 ± 57.83)

| Feature                          | MAE      | Fold std | Δ vs base |
|----------------------------------|----------|----------|-----------|
| baseline L1+L2+L3                | 302.432  | 57.83    |   +0.000  |
| **upstream_spike_p95**           | **301.680** | 59.04 | **−0.751** |
| **upstream_hub_filtered**        | **301.899** | 58.39 | **−0.532** |
| upstream_ratio_baseline          | 301.975  | 58.28    |   −0.456  |
| **upstream_2hop**                | **301.989** | 57.65 | **−0.443** |
| pagerank_x_lag1                  | 302.189  | 58.75    |   −0.243  |
| upstream_per_indeg               | 302.226  | 58.16    |   −0.205  |
| upstream_dod_change              | 302.692  | 58.54    |   +0.261  |
| upstream_decay3                  | 303.178  | 58.14    |   +0.747  |
| combo[spike_p95 + hub_filtered]  | 302.080  | 58.34    |   −0.352  |

Combo underperforms either standalone: the two features rank the same high-exposure hub-days and cannibalise each other. Greedy order says `spike_p95` first.

## Physical intuition for the winners

- **`spike_p95`** fires when incoming delay is unusually large *for this airport’s own history*. Raw U(t) mixes structural background (EHAM always sees ~50 min from the AMS-bound wave) with shock propagation; the indicator strips the background and keeps only the shock. LGBM already splits by airport, but an airport-normalised flag gives a single split point that transfers across the 40 hubs.
- **`hub_filtered`** improves signal-to-noise by dropping the long tail of low-pagerank origins whose per-day delay is stochastic. Hub-to-hub cascades (LFPG→EDDF, EGLL→EHAM) are the mechanism by which network delay propagates *faster than weather*.
- **`2hop`** captures indirect propagation: EDDF today is affected by yesterday’s LEMD delay through an intermediate hub, not just direct origins. The existing upstream is only 1-hop; 2-hop matches the 48h cascade seen in Phase 8 severity-stratified slices.

## Concrete recommendations for the coders

**Layer assignment: all three are L3** (only the L1+L2+L3 model should see them).

Edit `src/build_l3_network.py` inside `compute_exposure` (after computing `upstream`, `downstream` and before building the long DataFrame). The 2-hop uses a column-stochastic upstream operator, which is already implicit in the existing numerator/denominator.

```python
# ---- 5.4a  2-hop upstream exposure ----
# Column-stochastic W: each column normalised by W.sum(axis=0), matching
# the existing upstream aggregation. Then propagate D_shifted2 (y[t-2])
# through W_norm @ W_norm once.
D_shifted2 = np.empty_like(D)
D_shifted2[:2] = 0.0
D_shifted2[2:] = D[:-2]
upstream_2hop = np.zeros((T, N), dtype=np.float64)

# ---- 5.4b  Hub-filtered upstream ----
# Pagerank is structural (flight counts only), no delay leakage. Use the
# per-month pagerank vector already computed in compute_monthly_centrality
# and thread it into compute_exposure via a new `pagerank_by_ym` argument.
HUB_PR_THRESHOLD = 0.02
upstream_hub = np.zeros((T, N), dtype=np.float64)

for ym, sub in od_top.groupby("year_month", sort=True):
    rows = sub["src_idx"].to_numpy()
    cols = sub["dst_idx"].to_numpy()
    data = sub["n_flights"].to_numpy(dtype=np.float64)
    W = coo_matrix((data, (rows, cols)), shape=(N, N)).toarray()
    denom_up = W.sum(axis=0)
    W_norm = np.divide(W, denom_up, out=np.zeros_like(W), where=(denom_up > 0))
    W2 = W_norm @ W_norm

    # Hub filter: zero out rows of origins whose month-ym pagerank <= 0.02
    pr_ym = pagerank_by_ym[ym]              # np.array shape (N,), same airport order
    hub_mask = (pr_ym > HUB_PR_THRESHOLD).astype(np.float64)
    W_hub = W * hub_mask[:, None]
    denom_hub = W_hub.sum(axis=0)

    mask = ym_per_date == ym
    if not mask.any():
        continue
    upstream_2hop[mask] = D_shifted2[mask] @ W2                              # float
    numer_hub = D_shifted[mask] @ W_hub
    upstream_hub[mask] = np.divide(
        numer_hub, denom_hub,
        out=np.zeros_like(numer_hub), where=(denom_hub > 0),
    )
```

Append `upstream_2hop` and `upstream_hub_filtered` to the long output (same pattern as existing up_long / dn_long) and add them to the L3 list in `data/processed/feature_columns.json`.

**`upstream_spike_p95` must be computed in Phase 6 (assembly), not Phase 5.** The p95 is per-airport and **must be fit on `train.parquet` rows only**:

```python
# In build_master.py (or wherever train/test split is finalised):
p95 = (
    train_df.groupby("airport")["upstream_delay_exposure"].quantile(0.95)
)
for df in (train_df, test_df):
    thr = df["airport"].map(p95)
    df["upstream_spike_p95"] = (df["upstream_delay_exposure"] > thr).astype("int8")
# Persist p95 under models/ for Phase 8 test-set inference.
```

Add `upstream_spike_p95` to the L3 feature list.

## Risks / caveats / overfitting concerns

- **Fold std (~58) ≫ deltas (~0.5)**. Individually none clears noise. Direction is consistent across folds for `spike_p95`, `hub_filtered`, `2hop` (per-fold iter counts rise → model uses them longer), but honestly: suggestive, not significant. Bundle with Agents 01/02/03/08 wins.
- **`spike_p95` is the leakiest**: fitting p95 on train+test collapses to a perfect feature. Fold-local fit in CV and train-only fit in production are critical. Agent 10 should double-check.
- **`hub_filtered` is highly collinear** with `pagerank × upstream_delay_exposure`; LGBM handles that but SHAP attribution will split. Cosmetic.
- **`2hop` doubles per-month matmul cost** — trivial at N=40.
- **`decay3` and `dod_change` hurt MAE.** Do not ship. `decay3` effectively duplicates U(t) (0.5 weight on t-0); `dod_change` is pure noise.
- **Combo underperforms standalone**: do not ship `spike_p95 + hub_filtered` together without re-running CV after other agents’ features land.

## Files produced

- `data/tmp/agent_05_candidates.parquet` — (airport, date, 7 candidate columns) for reuse/audit.
- `data/tmp/agent_05_cv_results.csv` — CV MAE, fold std, Δ, per-fold best_iter for all candidates.
- `reports/exploration/agent_05_network_cv.py` — reproducer (5-fold TimeSeriesSplit, matches `src/train_models.py` recipe exactly, `random_state=42`, ES=100).
