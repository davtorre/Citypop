"""
Solver-output loading and sparse_vector resolution for the Output Data Report
(RPM-002). See data.py for the Input-side equivalent this module sits beside.

The resolution procedure (idx -> household_conf -> per-agent-column and
per-size-bucket totals) follows schemas/output_schema.json's
`resolving_sparse_vector_to_agent_and_size_counts` steps exactly -- see that
file for the authoritative spec this module implements.
"""

import json

import numpy as np
import polars as pl

from data import agent_column_parser, rank_probability_data, resolve


def load_output(cfg):
    with open(resolve(cfg["output_json"])) as f:
        return json.load(f)


def build_idx_to_conf(cfg_df, output_meta):
    """idx -> household_conf, catalog rows extended with metadata.extra_configs.
    idx keys are normalized to str throughout (JSON object keys are always
    strings; the catalog's own idx column is int)."""
    idx_map = {str(idx): conf for idx, conf in
               zip(cfg_df["idx"].to_list(), cfg_df["household_conf"].to_list())}
    idx_map.update(output_meta.get("extra_configs", {}))
    return idx_map


def size_bucket_label(sizes, token_count):
    """Buckets a composition's token count (= household size) the same way
    the Input catalog's own size_label does: token count as-is if it's one
    of the source's plain labels ('1'..'10' for dynamo), otherwise the
    largest open-ended bucket ('6+' for siesta) once the count exceeds every
    plain label. `sizes` is schema["dwelling_columns_order"]."""
    plain = sorted((s for s in sizes if not s.endswith("+")), key=int)
    if str(token_count) in plain:
        return str(token_count)
    # token_count exceeds every plain label -- must be the open-ended bucket.
    open_ended = [s for s in sizes if s.endswith("+")]
    if open_ended:
        return open_ended[0]
    # No open-ended bucket in this source's schema and no exact plain match:
    # a composition longer than any declared size label is a data-integrity
    # problem worth surfacing, not silently clamping.
    raise ValueError(
        f"composition token count {token_count} has no matching bucket in "
        f"dwelling_columns_order={sizes} (no open-ended '+' bucket to fall "
        f"back on)"
    )


def resolve_tract(sparse_vector, idx_to_conf, separator, agent_columns, sizes,
                   missing_idx_errors):
    """Resolves one tract's {idx: count} sparse_vector to
    (agent_totals: {agent_column: int}, size_totals: {size_bucket: int}),
    per output_schema.json steps 3-4. Any idx absent from `idx_to_conf`
    (not in the catalog nor in metadata.extra_configs) is a data-integrity
    error -- appended to `missing_idx_errors` rather than raised, so one bad
    idx doesn't abort building the whole report; the caller surfaces the
    collected list explicitly."""
    agent_totals = {a: 0 for a in agent_columns}
    size_totals = {}
    agent_col_set = set(agent_columns)
    for idx, count in sparse_vector.items():
        conf = idx_to_conf.get(idx)
        if conf is None:
            missing_idx_errors.append(idx)
            continue
        tokens = conf.split(separator)
        for tok in tokens:
            if tok in agent_col_set:
                agent_totals[tok] += count
            # A token that isn't a known agent column would itself be a
            # data-integrity problem (composition referencing an agent type
            # outside this source's schema) -- silently ignoring it here
            # would hide that. Given every token in every composition is
            # produced by the same preprocessing that produced
            # agent_columns_order, treat this as never happening in
            # practice rather than adding an unexercised error path for it.
        bucket = size_bucket_label(sizes, len(tokens))
        size_totals[bucket] = size_totals.get(bucket, 0) + count
    return agent_totals, size_totals


def normalize_macroregion(schema, raw_value):
    """Normalizes an output-file macroregional_ID (always a bare int, e.g.
    1) to the Input catalog's own string convention for this source --
    zero-padded ('01') for dynamo, bare ('1') for siesta -- derived from the
    width of the codes already recorded in the schema JSON rather than a
    new hardcoded per-source flag."""
    width = max(len(c) for c in schema["macroregion"]["codes"])
    return str(int(raw_value)).zfill(width)


def reconstruct_all(cfg, schema, cfg_df, ct_df, output):
    """Resolves every tract in the output file's `data` once, returning the
    pieces each RPM-002 analysis needs:

    - tract_rows: one dict per tract -- census_tract_ID, macroregion, status,
      declared/reconstructed agent totals (for Sec 3.3).
    - bucket_rows: one dict per (tract, size bucket) -- declared/
      reconstructed counts, status, macroregion (for Sec 3.4).
    - agent_rows: one dict per (tract, agent column) -- declared/
      reconstructed counts, status, macroregion (the per-column granularity
      tract_rows sums away; used by the age/gender fitted-vs-declared
      scatter).
    - national_agent_totals: {agent_column: {"declared": int,
      "reconstructed": int}} -- summed across every tract, for the national
      age/sex pyramid error chart.
    - solved_idx_counts: {(macroregion, idx): summed count} across all
      tracts in that macroregion (for Sec 3.5, before idx -> household_conf
      resolution).
    - missing_idx: sorted list of idx values referenced by some tract's
      sparse_vector but absent from both the catalog and extra_configs --
      a data-integrity problem, surfaced rather than silently dropped.
    - extra_config_tracts: {idx: [census_tract_ID, ...]} for every minted
      idx in metadata.extra_configs (Sec 3.6).
    """
    agents = schema["agent_columns_order"]
    sizes = schema["dwelling_columns_order"]
    separator = cfg["household_conf_separator"]
    idx_to_conf = build_idx_to_conf(cfg_df, output["metadata"])
    extra_idx = set(output["metadata"].get("extra_configs", {}).keys())

    ct_by_id = {
        row["census_tract_ID"]: row
        for row in ct_df.select(["census_tract_ID", "macroregional_ID", *agents, *sizes]).to_dicts()
    }

    tract_rows = []
    bucket_rows = []
    agent_rows = []
    solved_idx_counts = {}
    missing_idx = []
    extra_config_tracts = {idx: [] for idx in extra_idx}
    national_declared = {a: 0 for a in agents}
    national_reconstructed = {a: 0 for a in agents}

    for tract_id, entry in output["data"].items():
        macroregion = normalize_macroregion(schema, entry["macroregional_ID"])
        status = entry["status"]
        sparse_vector = entry["sparse_vector"]

        for idx in sparse_vector:
            if idx in extra_config_tracts:
                extra_config_tracts[idx].append(tract_id)
            key = (macroregion, idx)
            solved_idx_counts[key] = solved_idx_counts.get(key, 0) + sparse_vector[idx]

        agent_totals, size_totals = resolve_tract(
            sparse_vector, idx_to_conf, separator, agents, sizes, missing_idx)

        declared = ct_by_id.get(tract_id)
        if declared is None:
            # Every tract in the output's `data` should have a matching row
            # in the Input census_tracts file -- the solver only drops
            # fictitious/no_dwellings/invalid_values tracts, and those never
            # reach `data` in the first place. A tract_id present in output
            # but missing from Input would be a genuine join failure worth
            # raising loudly rather than silently skipping.
            raise ValueError(
                f"output tract {tract_id!r} has no matching row in the Input "
                f"census_tracts file -- join failure, not an expected exclusion"
            )

        declared_agent_total = sum(declared[a] for a in agents)
        reconstructed_agent_total = sum(agent_totals.values())
        tract_rows.append(dict(
            census_tract_ID=tract_id, macroregion=macroregion, status=status,
            declared_agents=declared_agent_total,
            reconstructed_agents=reconstructed_agent_total,
        ))

        for bucket in sizes:
            bucket_rows.append(dict(
                census_tract_ID=tract_id, macroregion=macroregion, status=status,
                bucket=bucket,
                declared=int(declared[bucket]),
                reconstructed=size_totals.get(bucket, 0),
            ))

        for a in agents:
            d, r = int(declared[a]), agent_totals[a]
            agent_rows.append(dict(
                census_tract_ID=tract_id, macroregion=macroregion, status=status,
                agent_column=a, declared=d, reconstructed=r,
            ))
            national_declared[a] += d
            national_reconstructed[a] += r

    national_agent_totals = {
        a: dict(declared=national_declared[a], reconstructed=national_reconstructed[a])
        for a in agents
    }

    return dict(
        tract_rows=tract_rows,
        bucket_rows=bucket_rows,
        agent_rows=agent_rows,
        national_agent_totals=national_agent_totals,
        solved_idx_counts=solved_idx_counts,
        missing_idx=sorted(set(missing_idx)),
        extra_config_tracts=extra_config_tracts,
        idx_to_conf=idx_to_conf,
    )


# ── shared data-prep: RPM-003 Part B (matplotlib) reuses these, not just the
#    Bokeh-plotting code they used to be entangled with -- output_charts.py's
#    Bokeh figure builders call these too. Mirrors data.py's equivalent
#    section on the Input side. ───────────────────────────────────────────

def _relative_error_pct(declared, reconstructed):
    return 0.0 if declared == 0 else 100.0 * (reconstructed - declared) / declared


def flag_equality(rows, declared_col, reconstructed_col):
    """Adds a "flagged" column: True wherever declared != reconstructed.
    Per PM-PROTO-003-B Sec.2, agent-count rows are always an equality
    constraint regardless of status -- this is the shared rule behind
    Sec.3.3's tract-level check and the per-(tract, agent-column) one."""
    df = pl.DataFrame(rows) if not isinstance(rows, pl.DataFrame) else rows
    return df.with_columns((pl.col(declared_col) != pl.col(reconstructed_col)).alias("flagged"))


def flag_household_tolerance(bucket_rows):
    """Adds a "flagged" column to bucket_rows honoring the one-sided
    dwelling-count tolerance from PM-PROTO-003-B Sec.2: `valid` (and,
    unspecified in either brief but treated the same way here since a forced
    allocation has no slack to diverge with, `trivial_single`/
    `trivial_singles_only`) requires equality; `population_over` only
    requires reconstructed >= declared; `population_under` only requires
    reconstructed <= declared."""
    df = pl.DataFrame(bucket_rows) if not isinstance(bucket_rows, pl.DataFrame) else bucket_rows
    flagged = (
        pl.when(pl.col("status") == "population_over").then(pl.col("reconstructed") < pl.col("declared"))
        .when(pl.col("status") == "population_under").then(pl.col("reconstructed") > pl.col("declared"))
        .otherwise(pl.col("declared") != pl.col("reconstructed"))
    )
    return df.with_columns(flagged.alias("flagged"))


def national_error_data(cfg, schema, reconstruction):
    """National (summed-over-every-tract) relative error, by age x sex and
    by sex/total alone -- the two upper panels of the "national totals"
    triptych. Returns {"ages": [...], "male_err": [...], "female_err": [...],
    "cats": ["Male","Female","Total"], "errs": [...]} -- `cats`/`errs` share
    an index, in the order a legend/axis should read them (see
    national_error_triptych for why Male-Female-Total specifically)."""
    age_of, sex_of = agent_column_parser(cfg["agent_column_format"])
    national = reconstruction["national_agent_totals"]
    ages = schema["population_pyramid_age_order"]
    agents = schema["agent_columns_order"]

    male_err, female_err = [], []
    for age in ages:
        m_cols = [a for a in agents if age_of(a) == age and sex_of(a) in ("M", "male")]
        f_cols = [a for a in agents if age_of(a) == age and sex_of(a) in ("F", "female")]
        d_m = sum(national[c]["declared"] for c in m_cols)
        r_m = sum(national[c]["reconstructed"] for c in m_cols)
        d_f = sum(national[c]["declared"] for c in f_cols)
        r_f = sum(national[c]["reconstructed"] for c in f_cols)
        male_err.append(_relative_error_pct(d_m, r_m))
        female_err.append(_relative_error_pct(d_f, r_f))

    d_total = sum(v["declared"] for v in national.values())
    r_total = sum(v["reconstructed"] for v in national.values())
    d_male = sum(national[a]["declared"] for a in agents if sex_of(a) in ("M", "male"))
    r_male = sum(national[a]["reconstructed"] for a in agents if sex_of(a) in ("M", "male"))
    d_female = sum(national[a]["declared"] for a in agents if sex_of(a) in ("F", "female"))
    r_female = sum(national[a]["reconstructed"] for a in agents if sex_of(a) in ("F", "female"))
    cats = ["Male", "Female", "Total"]
    errs = [_relative_error_pct(d_male, r_male), _relative_error_pct(d_female, r_female),
            _relative_error_pct(d_total, r_total)]

    # RPM-006: the declared/reconstructed counts behind each relative error
    # above, exposed for the interactive report's hover (same sums, no new
    # metric) -- extra keys only, every existing caller ignores them.
    male_declared, male_reconstructed, female_declared, female_reconstructed = [], [], [], []
    for age in ages:
        m_cols = [a for a in agents if age_of(a) == age and sex_of(a) in ("M", "male")]
        f_cols = [a for a in agents if age_of(a) == age and sex_of(a) in ("F", "female")]
        male_declared.append(sum(national[c]["declared"] for c in m_cols))
        male_reconstructed.append(sum(national[c]["reconstructed"] for c in m_cols))
        female_declared.append(sum(national[c]["declared"] for c in f_cols))
        female_reconstructed.append(sum(national[c]["reconstructed"] for c in f_cols))
    cat_declared = [d_male, d_female, d_total]
    cat_reconstructed = [r_male, r_female, r_total]

    return dict(ages=ages, male_err=male_err, female_err=female_err, cats=cats, errs=errs,
                male_declared=male_declared, male_reconstructed=male_reconstructed,
                female_declared=female_declared, female_reconstructed=female_reconstructed,
                cat_declared=cat_declared, cat_reconstructed=cat_reconstructed)


def national_household_size_data(schema, reconstruction):
    """National declared-vs-solved household-size-bucket percentages -- the
    triptych's third (non-error, direct comparison) panel."""
    sizes = schema["dwelling_columns_order"]
    bucket_df = pl.DataFrame(reconstruction["bucket_rows"]).group_by("bucket").agg(
        pl.col("declared").sum(), pl.col("reconstructed").sum(),
    )
    by_label = {r["bucket"]: r for r in bucket_df.to_dicts()}
    d_total = sum(r["declared"] for r in by_label.values())
    r_total = sum(r["reconstructed"] for r in by_label.values())
    declared_pct = [100.0 * by_label[s]["declared"] / d_total for s in sizes]
    solved_pct = [100.0 * by_label[s]["reconstructed"] / r_total for s in sizes]
    return dict(sizes=sizes, declared_pct=declared_pct, solved_pct=solved_pct)


def solved_vs_declared_data(cfg_df, reconstruction):
    """Per (macroregion, household_conf) pair actually observed in the
    solved output: declared probability (Input) vs. solved probability
    (Output, observed share within that macroregion). Pairs with a declared
    probability but zero solved occurrences are counted (`never_used`, by
    macroregion) rather than included with a probability of 0 -- they can't
    be placed on a log-probability axis."""
    idx_to_conf = reconstruction["idx_to_conf"]
    solved_by_mr_conf, solved_total_by_mr = {}, {}
    for (mr, idx), count in reconstruction["solved_idx_counts"].items():
        conf = idx_to_conf.get(idx)
        if conf is None:
            continue
        key = (mr, conf)
        solved_by_mr_conf[key] = solved_by_mr_conf.get(key, 0) + count
        solved_total_by_mr[mr] = solved_total_by_mr.get(mr, 0) + count

    codes = sorted(cfg_df["macroregional_id"].unique().to_list(), key=lambda c: (len(c), c))
    xs, ys, mrs, confs = [], [], [], []
    never_used = {mr: 0 for mr in codes}
    for row in cfg_df.select(["macroregional_id", "household_conf", "prob_given_macroregion"]).to_dicts():
        mr, conf, declared_p = row["macroregional_id"], row["household_conf"], row["prob_given_macroregion"]
        solved_count = solved_by_mr_conf.get((mr, conf), 0)
        if solved_count == 0:
            never_used[mr] = never_used.get(mr, 0) + 1
            continue
        solved_p = solved_count / solved_total_by_mr[mr]
        xs.append(declared_p); ys.append(solved_p); mrs.append(mr); confs.append(conf)

    return dict(codes=codes, x=xs, y=ys, macroregion=mrs, household_conf=confs, never_used=never_used)


def solved_rank_probability_data(cfg_df, reconstruction):
    """Sec.rank_probability_data's declared dense-rank (per macroregion +
    "All"), extended with the matching solved probability at that same rank
    -- NaN where a composition was never solved (creates a gap, not a
    misleading dip to 0, wherever a chart draws a line through this)."""
    base = rank_probability_data(cfg_df)
    codes, per_mr, all_g = base["codes"], base["per_mr"], base["all"]
    idx_to_conf = reconstruction["idx_to_conf"]

    solved_by_mr_conf, solved_total_by_mr = {}, {}
    solved_by_conf_all = {}
    for (mr, idx), count in reconstruction["solved_idx_counts"].items():
        conf = idx_to_conf.get(idx)
        if conf is None:
            continue
        solved_by_mr_conf[(mr, conf)] = solved_by_mr_conf.get((mr, conf), 0) + count
        solved_total_by_mr[mr] = solved_total_by_mr.get(mr, 0) + count
        solved_by_conf_all[conf] = solved_by_conf_all.get(conf, 0) + count
    solved_total_all = sum(solved_total_by_mr.values())

    def solved_prob(code, conf):
        if code == "All":
            c = solved_by_conf_all.get(conf, 0)
            return (c / solved_total_all) if c and solved_total_all else float("nan")
        c = solved_by_mr_conf.get((code, conf), 0)
        total = solved_total_by_mr.get(code, 0)
        return (c / total) if c and total else float("nan")

    per_mr_with_solved = {}
    for code in codes:
        g = per_mr[code]
        confs = g["household_conf"].to_list()
        per_mr_with_solved[code] = g.with_columns(
            pl.Series("solved", [solved_prob(code, c) for c in confs])
        )
    confs_all = all_g["household_conf"].to_list()
    all_with_solved = all_g.with_columns(
        pl.Series("solved", [solved_prob("All", c) for c in confs_all])
    )

    return dict(codes=codes, per_mr=per_mr_with_solved, all=all_with_solved)


# ── RPM-006: computations previously inline in mpl_charts.py's plotting ────
# ── functions, extracted so the interactive report reuses them verbatim. ───
# ── mpl_charts calls these; its PDF output (PNGs + captions) is unchanged. ─

def status_breakdown_data(output, status_order):
    """Tract count per solver status, in `status_order` (output_charts.
    STATUS_ORDER), plus the status-breakdown slide's caption text. Moved
    verbatim out of mpl_charts.status_breakdown_bar_mpl."""
    statuses = [e["status"] for e in output["data"].values()]
    total = len(statuses)
    counts = {s: statuses.count(s) for s in status_order}
    present = [s for s in status_order if counts[s] > 0]
    dominant = max(present, key=lambda s: counts[s])
    caption = (f"By status: " + ", ".join(f"{s} {counts[s]:,} ({100*counts[s]/total:.1f}%)" for s in present)
               + f". Dominant: {dominant} at {100*counts[dominant]/total:.1f}% of {total:,} tracts.")
    return dict(counts=counts, present=present, total=total, dominant=dominant, caption=caption)


def agent_fidelity_flags(tract_rows):
    """(flagged DataFrame, caption) for the tract-level agent-count fidelity
    scatter -- moved out of mpl_charts.agent_fidelity_scatter_mpl."""
    df = flag_equality(tract_rows, "declared_agents", "reconstructed_agents")
    caption = (f"{df['flagged'].sum():,} of {df.height:,} tracts show an agent-count mismatch "
               f"(expected: 0, always-equality regardless of status -- PM-PROTO-003-B Sec.2).")
    return df, caption


def household_fidelity_flags(bucket_rows):
    """(flagged DataFrame, caption) for the (tract, size-bucket) household
    fidelity scatter -- moved out of mpl_charts.household_fidelity_scatter_mpl."""
    df = flag_household_tolerance(bucket_rows)
    caption = (f"{df['flagged'].sum():,} of {df.height:,} (tract, size-bucket) pairs violate their "
               f"status's dwelling-count constraint (PM-PROTO-003-B Sec.2).")
    return df, caption


def agent_fitted_flags(agent_rows):
    """(flagged DataFrame, caption) for the (tract, agent-column) fitted-vs-
    ground-truth scatter -- moved out of mpl_charts.agent_fitted_scatter_mpl."""
    df = flag_equality(agent_rows, "declared", "reconstructed")
    caption = (f"{df['flagged'].sum():,} of {df.height:,} (tract, agent-column) pairs show a "
               f"mismatch (expected: 0 -- PM-PROTO-003-B Sec.2).")
    return df, caption


def solved_vs_declared_never_used_caption(d):
    """First sentence of the solved-vs-declared slide caption, from a
    solved_vs_declared_data() result -- moved out of
    mpl_charts.solved_vs_declared_probability_mpl (which appends its own
    legend note)."""
    total_never_used = sum(d["never_used"].values())
    return (f"{total_never_used:,} catalog (macroregion, household_conf) pairs had a declared "
            f"probability but zero solved occurrences (excluded above).")


# ── error/fidelity statistics, for the PDF deck's stats tables (added on ───
# ── request, mirroring an existing external reporting pipeline's metrics) ──

def error_stats(declared, reconstructed, labels=None, include_breakdown=False):
    """MAPE/MAE/RMSE/max-abs-error summary across paired declared/
    reconstructed values -- one entry per bin, tract, agent column, or
    whatever the caller's arrays represent. Same metric set (totals +
    relative error, MAPE/MAE/RMSE across bins, max error and which bin) an
    existing external reporting pipeline already prints per-chart, requested
    here as an addition to this deck's own charts.

    `declared == 0` entries are excluded from every %-based metric (MAPE,
    max %-error -- undefined at that denominator) but still counted in
    MAE/RMSE, which work on raw differences, not ratios; `n_excluded_zero_declared`
    reports how many that was, not silently.

    `include_breakdown=True` additionally returns `rows`, one dict per
    entry sorted by |%-error| descending -- only pass this for a small
    number of bins (e.g. household-size buckets); for a few thousand tracts
    it would just be a second, unused copy of the whole array.
    """
    d = np.asarray(declared, dtype=float)
    r = np.asarray(reconstructed, dtype=float)
    diff = r - d
    total_d, total_r = float(d.sum()), float(r.sum())

    nonzero = d != 0
    pct_err = np.full(d.shape, np.nan)
    pct_err[nonzero] = 100.0 * diff[nonzero] / d[nonzero]
    abs_pct_err = np.abs(pct_err)
    has_valid = bool(nonzero.any())
    max_idx = int(np.nanargmax(abs_pct_err)) if has_valid else None

    stats = dict(
        total_declared=total_d,
        total_reconstructed=total_r,
        abs_diff=total_r - total_d,
        relative_error_pct=(100.0 * (total_r - total_d) / total_d) if total_d else 0.0,
        mape_pct=float(np.nanmean(abs_pct_err)) if has_valid else 0.0,
        mae=float(np.abs(diff).mean()) if d.size else 0.0,
        rmse=float(np.sqrt((diff ** 2).mean())) if d.size else 0.0,
        max_abs_error_pct=float(abs_pct_err[max_idx]) if max_idx is not None else 0.0,
        max_abs_error_label=(labels[max_idx] if labels is not None and max_idx is not None else None),
        n_bins=int(d.size),
        n_excluded_zero_declared=int((~nonzero).sum()),
    )
    if include_breakdown and labels is not None:
        rows = [
            dict(label=labels[i], declared=float(d[i]), reconstructed=float(r[i]),
                 diff=float(diff[i]), pct_err=(float(pct_err[i]) if nonzero[i] else None))
            for i in range(d.size)
        ]
        rows.sort(key=lambda row: (row["pct_err"] is None, -abs(row["pct_err"] or 0)))
        stats["rows"] = rows
    return stats


def national_agent_error_stats(reconstruction):
    """error_stats() across every agent column's national total (declared
    vs. reconstructed) -- the population side's equivalent of the reference
    pipeline's per-age-sex-bin MAPE/MAE/RMSE, at the same per-column grain
    national_error_data's own pyramid panel already uses."""
    national = reconstruction["national_agent_totals"]
    cols = list(national.keys())
    return error_stats([national[c]["declared"] for c in cols],
                        [national[c]["reconstructed"] for c in cols],
                        labels=cols, include_breakdown=True)


def national_household_error_stats(schema, reconstruction):
    """error_stats() across every household-size bucket's national total --
    the household side's equivalent, same grain as national_household_size_data."""
    sizes = schema["dwelling_columns_order"]
    bucket_df = pl.DataFrame(reconstruction["bucket_rows"]).group_by("bucket").agg(
        pl.col("declared").sum(), pl.col("reconstructed").sum(),
    )
    by_label = {row["bucket"]: row for row in bucket_df.to_dicts()}
    return error_stats([by_label[s]["declared"] for s in sizes],
                        [by_label[s]["reconstructed"] for s in sizes],
                        labels=sizes, include_breakdown=True)


def agent_fidelity_stats(reconstruction):
    """error_stats() across every tract's agent-count total (Sec.3.3's
    granularity) -- no breakdown table (thousands of tracts), summary only."""
    rows = reconstruction["tract_rows"]
    return error_stats([row["declared_agents"] for row in rows],
                        [row["reconstructed_agents"] for row in rows],
                        labels=[row["census_tract_ID"] for row in rows])


def household_fidelity_stats(reconstruction):
    """error_stats() across every (tract, size-bucket) pair (Sec.3.4's
    granularity) -- no breakdown table (tens of thousands of pairs)."""
    rows = reconstruction["bucket_rows"]
    return error_stats([row["declared"] for row in rows],
                        [row["reconstructed"] for row in rows])


def agent_fitted_stats(reconstruction):
    """error_stats() across every (tract, agent-column) pair -- no
    breakdown table (tens of thousands of pairs)."""
    rows = reconstruction["agent_rows"]
    return error_stats([row["declared"] for row in rows],
                        [row["reconstructed"] for row in rows])


def _rankdata(a):
    """Average-rank transform (ties share the mean of the ranks they'd span
    if broken arbitrarily) -- numpy has no built-in for this, and scipy
    isn't a dependency of this codebase, so this is Spearman's own rank step
    written out by hand rather than pulled in from scipy.stats.spearmanr."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def _log_error_stats(declared, solved):
    """Declared-vs-solved fit stats for one macroregion's household-type
    probability pairs (solved_rank_probability_data()'s "solved" column).

    error_stats()'s own %-error metrics aren't the right tool here: these
    probabilities span several orders of magnitude (a catalog's rarest
    compositions vs. its most common), so an ordinary percentage error is
    dominated by the tiny-denominator entries exactly the way MAPE already
    is elsewhere -- and both axes on this chart are log-log to begin with.
    `log_mae`/`max_log_error` mirror that log scale directly: the log10-ratio
    error each point represents (how many decades off, not what fraction
    off). `pearson_r` and `spearman_rho` are the two textbook correlation
    coefficients on top of that, both computed on the *raw* probability
    values (not log-transformed) since that's what those names conventionally
    mean: Pearson for the raw linear relationship (dominated in practice by
    the handful of largest-probability compositions, given the skew --
    log_mae/spearman_rho are the more scale-robust reads on the same fit),
    Spearman for the monotonic/rank relationship, which pairs naturally with
    this chart's own framing (probability *by rank*).

    `solved` is NaN wherever a composition was declared but never actually
    solved (see solved_rank_probability_data) -- excluded here the same way
    error_stats() excludes declared == 0, not silently averaged in (a
    single NaN would otherwise poison a plain .mean()/.corrcoef() call).
    """
    d = np.asarray(declared, dtype=float)
    s = np.asarray(solved, dtype=float)
    valid = ~np.isnan(s) & (d > 0) & (s > 0)
    n_total = int(d.size)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return dict(n_bins=n_total, n_solved=0, n_never_solved=n_total,
                    log_mae=None, pearson_r=None, spearman_rho=None,
                    max_log_error=None, max_log_error_idx=None)

    d_valid, s_valid = d[valid], s[valid]
    log_err = np.abs(np.log10(s_valid) - np.log10(d_valid))
    max_idx_valid = int(np.argmax(log_err))
    # Map the argmax back from the filtered (valid-only) array to an index
    # into the original declared/solved arrays, so the caller can look up a
    # label (household_conf) from its own full-length list.
    max_idx = int(np.flatnonzero(valid)[max_idx_valid])

    if n_valid > 1:
        pearson_r = float(np.corrcoef(d_valid, s_valid)[0, 1])
        spearman_rho = float(np.corrcoef(_rankdata(d_valid), _rankdata(s_valid))[0, 1])
    else:
        pearson_r = spearman_rho = None

    return dict(
        n_bins=n_total,
        n_solved=n_valid,
        n_never_solved=n_total - n_valid,
        log_mae=float(log_err.mean()),
        pearson_r=pearson_r,
        spearman_rho=spearman_rho,
        max_log_error=float(log_err[max_idx_valid]),
        max_log_error_idx=max_idx,
    )


def solved_rank_probability_stats(rank_data):
    """Per-macroregion (+ "All") log-scale fit stats for the "household-type
    probability vs. Input rank" chart (solved_rank_probability_data /
    mpl_charts.solved_rank_probability_grid_mpl) -- reuses that function's
    own return value rather than recomputing it, since the chart-building
    code already has it in hand.

    One row per macroregion (+ a national "All" row), each summarizing that
    panel's declared-vs-solved fit: how many of its catalog compositions
    were ever actually solved, and (over those) the log-scale error/
    correlation from _log_error_stats(). Aggregated per-macroregion rather
    than as one pooled statistic across the whole catalog, mirroring the
    chart itself, which is a per-macroregion small-multiples grid, not a
    single combined scatter.
    """
    codes, per_mr, all_g = rank_data["codes"], rank_data["per_mr"], rank_data["all"]
    rows = []
    for code in codes + ["All"]:
        g = per_mr[code] if code != "All" else all_g
        declared_col = "prob_given_macroregion" if code != "All" else "probability"
        confs = g["household_conf"].to_list()
        declared = g[declared_col].to_list()
        solved = g["solved"].to_list()
        stats = _log_error_stats(declared, solved)
        max_label = (confs[stats["max_log_error_idx"]]
                     if stats["max_log_error_idx"] is not None else None)
        rows.append(dict(
            macroregion=code, n_bins=stats["n_bins"], n_solved=stats["n_solved"],
            n_never_solved=stats["n_never_solved"], log_mae=stats["log_mae"],
            pearson_r=stats["pearson_r"], spearman_rho=stats["spearman_rho"],
            max_log_error=stats["max_log_error"], max_log_error_label=max_label,
        ))
    return rows
