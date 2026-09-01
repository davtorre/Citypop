/* prototype_dynamo.c — DYNAMO/SCB-scale (8 agents x 12 dwelling sizes) schema,
 * status classification, forced solutions, tier/sweep solve, Siesta-shaped
 * JSON output.
 *
 * PMD-010 (2026-08-13): DYNAMO v0.1.1 supersedes v0.1.0 as the input release.
 * family_size now genuinely ranges 1..12, not 1..10 (verified directly
 * against the live Parquet: every one of 15,309 lan-level rows has
 * token-count == family_size exactly, 0 mismatches) -- N_DWELLINGS bumped
 * 10 -> 12 accordingly, dwell_names/DWELL_SIZE_MIN/DWELL_SIZE_MAX extended,
 * everything else referenced the constant symbolically already (confirmed
 * by grep) so needed no further change. Pure dimension bump, no logic
 * change -- see those arrays' own comment for the full story.
 *
 * post-PMD-004 fix-up (user-requested, 2026-08-10): `--progress` progress
 * bars, ported from prototype_siesta.c (SknBarSet/sbars_*), same two-phase
 * shape -- one bar during the classification/forced-solve pass, two bars
 * (ladder areas + macroregions) during Phase 1/Phase 2. Originally left out
 * of PMD-004 as a deliberate scope cut (see that brief's own file-header
 * note, now superseded); added back once the user asked for it explicitly
 * rather than assumed. Also folded in during this same pass: two real data-
 * loading bugs surfaced running against PMD-000's full real output (neither
 * caught by PMD-003/PMD-004's fixture-only hand-trace) -- weighted_count and
 * prob_given_size_given_macroregion both needed a lenient double reader
 * (see df_get_double_lenient's own comment for the full story: an all-
 * integer column and a column contaminated by scientific notation, two
 * different failure modes of the same underlying df_get_double/DF_INT/
 * DF_STRING trap df_get_string_lenient already existed to dodge on the
 * string side).
 *
 * PMD-003: N_AGENTS=8/N_DWELLINGS=10 schema (agent_names/dwell_names/
 * SIZE_MIN/SIZE_MAX), the census-tract status classifier (classify_tract,
 * a direct structural port of prototype_siesta.c's own, itself ported from
 * collect_census_data.py::_assign_status), the two trivial forced solves
 * (solve_trivial_single/solve_trivial_singles_only), and the extra-config
 * registry (ExtraEntry/get_or_create_conf_pos/finalize_motifs), sequenced so
 * the final motifs[] allocation happens only after the forced pass has
 * determined its size -- CLAUDE.md's load-time-only dynamic-memory policy,
 * same discipline as prototype_siesta.c.
 *
 * PMD-004: layers the three-tier solve ladder (build_candidate_subset/
 * build_all_candidates/solve_subset_residual/solve_area_residual),
 * phase1/phase2, checkpoint save (dump_checkpoint), and a JSON writer
 * (write_json_output) on top of PMD-003's schema/forced-pass -- direct ports
 * of prototype_siesta.c's own, generalized to N_AGENTS=8/N_DWELLINGS=10, per
 * that brief's explicit "no new mechanism beyond that port" scope. §6's
 * status-conditioned one-sided dwelling bounds (documented, not implemented,
 * as of PMD-003) are wired up here as actual HiGHS row bounds in
 * solve_subset_residual. Deliberately NOT ported (PMD-004 Non-goals):
 * `family_type` anywhere (catalog, solve, or output -- deferred to a future,
 * separate script working off this file's finished output), and
 * checkpoint *resume* (load_checkpoint) -- PMD-004's own function list names
 * dump_checkpoint only, not load_checkpoint, so --resume-from does not exist
 * here even though dump/--checkpoint-out does.
 *
 * Forked from prototype_siesta.c per PMD-001's resolved decision 1
 * (fork, not extend) -- prototype_siesta.c itself is untouched by this
 * brief. Deliberate departures from prototype_siesta.c, each noted at its
 * point of use:
 *   - household_conf tokens are '|'-joined (CODEBOOK.md), not ','-joined --
 *     canonicalize_conf/count_tokens/parse_agents all split on '|' instead.
 *   - Agent tokens are variable-length strings ("adult_F".."youth_M"), not
 *     ISTAT's fixed 3-character "M01".."F16" codes -- agent_token_index does
 *     a plain 8-way strcmp scan instead of a numeric decode, cheap at this
 *     scale (N_AGENTS=8 vs. 32).
 *   - Every dwelling bucket is single-width, SIZE_MIN[s]==SIZE_MAX[s]==s+1
 *     for s in 0..11 (PMD-003 Context item 2, extended 0..9 -> 0..11 by
 *     PMD-010) -- unlike ISTAT's open-ended "6+" bucket, there is no top
 *     bucket requiring special-case handling in finalize_motifs' extra
 *     size_index derivation (see that function) or in parse_size_label
 *     (plain "1".."12" integers, no "6+" string to special-case). Same
 *     absence of an open-ended bucket also means
 *     build_candidate_subset's population_over carve-out (see its own
 *     comment) is the only status-conditioned filtering rule needed here --
 *     nothing else about dwelling buckets is size-ambiguous the way ISTAT's
 *     "6+" was.
 *   - census_tract_ID (DeSO codes, e.g. "0114A0010") is read with a plain
 *     df_get_string, not prototype_siesta.c's read_raw_string_column/
 *     df_get_string_lenient raw-byte fallback -- see load_tracts' own
 *     comment for why that ISTAT-only workaround doesn't apply here.
 *   - No checkpoint *resume* (load_checkpoint/--resume-from) -- see PMD-004
 *     note above.
 *   - No `family_type` anywhere -- PMD-004 Non-goals, superseding PMD-001
 *     §4.4's original "hard constraint" answer.
 *
 * Execution note (both PMD-003 and PMD-004): build-verified and hand-traced
 * against this file's own fixture (prototypes/data,
 * household_config_dynamo_fixture.csv and census_tracts_dynamo_fixture.csv),
 * not run -- the user runs prototype_dynamo themselves.
 */
#define SKN_CSV_IMPLEMENTATION
#define SKN_LOG_IMPLEMENTATION
#define SKN_DF_IMPLEMENTATION
#define SKN_BAR_IMPLEMENTATION
#include "../deps/ursula/df/skn_df.h"
#include "interfaces/highs_c_api.h"
#include "skn_bar.h"
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- PMD-003 §1: dimension constants ---- */
#define MAX_ID        64    /* census_tract_ID buffer -- DeSO codes are 9
                                chars (e.g. "0114A0010"), 64 is generous */
#define MAX_CONF    2048    /* canonicalized household_conf buffer */
#define MAX_TOKENS   512    /* canonicalize_conf's token-count ceiling */
#define N_AGENTS       8    /* {child,youth,adult,senior} x {F,M} */
#define N_DWELLINGS   12    /* family sizes 1..12, single-width buckets --
                                PMD-010: DYNAMO v0.1.1 extends family_size
                                from 1..10 to 1..12, see comment below */
#define N_HARD_ROWS (N_AGENTS + N_DWELLINGS)

/* Plain lexicographic order of the token string itself -- confirmed against
 * the live catalog (PMD-000's output) that this is already household_conf's
 * own sort order, so unlike ISTAT's M/F-then-number split there is only one
 * ordering to keep straight here (PMD-003 §1). */
static const char *agent_names[N_AGENTS] = {
    "adult_F", "adult_M", "child_F", "child_M",
    "senior_F", "senior_M", "youth_F", "youth_M",
};

static const char *dwell_names[N_DWELLINGS] = {
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"
};

/* Every bucket single-width (PMD-003 Context item 2) -- there is no
 * open-ended top bucket here at all, unlike ISTAT's "6+" (capped at 8).
 * PMD-003's original comment flagged this exact scenario as a live
 * possibility ("if a future re-verification of live data ever turns up a
 * family_size outside 1..10 ... this table would need revisiting") -- it
 * has now happened: DYNAMO v0.1.1 (PMD-010) confirmed family_size genuinely
 * ranges 1..12, verified directly against the live Parquet (every one of
 * 15,309 lan-level rows has token-count == family_size exactly, 0
 * mismatches, so 12 is a real structural max, not a suppressed tail). Table
 * extended accordingly; still every bucket single-width, same shape
 * decision as before, just two more of them. */
static const int DWELL_SIZE_MIN[N_DWELLINGS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
static const int DWELL_SIZE_MAX[N_DWELLINGS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

/* Fixture defaults (PMD-003 §2) -- this brief's own verification target.
 * --config-path/--census-path override them, e.g. to point at PMD-000's
 * real output (prototypes/data/household_config_dynamo_real.csv /
 * census_tracts_dynamo_real.csv) once PMD-004 lands the actual solve --
 * the loader itself is already schema-compatible with that real data today
 * (PMD-003 §2). */
#define HH_CONFIG_PATH "prototypes/data/household_config_dynamo_fixture.csv"
#define CENSUS_PATH    "prototypes/data/census_tracts_dynamo_fixture.csv"

/* ---- PMD-003 §3: status classification ----
 * Direct structural port of prototype_siesta.c's classify_tract -- same
 * eight statuses, same priority order (first matching condition wins),
 * generalized to N_AGENTS=8/N_DWELLINGS=12. */
typedef enum {
    STATUS_FICTITIOUS = 0,
    STATUS_NO_DWELLINGS,
    STATUS_INVALID_VALUES,
    STATUS_POPULATION_OVER,
    STATUS_POPULATION_UNDER,
    STATUS_TRIVIAL_SINGLE,
    STATUS_TRIVIAL_SINGLES_ONLY,
    STATUS_VALID
} TractStatus;

static const char *status_names[] = {
    "fictitious", "no_dwellings", "invalid_values", "population_over",
    "population_under", "trivial_single", "trivial_singles_only", "valid"
};

/* fictitious/no_dwellings/invalid_values are excluded from everything
 * downstream -- never a forced solve, never a candidate, never written to
 * output (PMD-003 §3, same rule as prototype_siesta.c). */
static int status_excluded(TractStatus s)
{
    return s == STATUS_FICTITIOUS || s == STATUS_NO_DWELLINGS || s == STATUS_INVALID_VALUES;
}
/* trivial_single/trivial_singles_only are fully solved by the forced pass
 * (PMD-003 §4) and must never enter a future candidate/solve ladder. */
static int status_trivial(TractStatus s)
{
    return s == STATUS_TRIVIAL_SINGLE || s == STATUS_TRIVIAL_SINGLES_ONLY;
}
/* valid/population_over/population_under -- PMD-004's MCMC_STATUSES
 * equivalent, the only statuses that reach area_candidates/phase1/phase2. */
static int status_ladder(TractStatus s)
{
    return s == STATUS_VALID || s == STATUS_POPULATION_OVER || s == STATUS_POPULATION_UNDER;
}

/* ---- census tracts (raw, load-time-allocated, size n_areas) ---- */
typedef struct {
    char tract_id[MAX_ID];
    int  macroregional_id;
    int  agents[N_AGENTS];
    int  dwellings[N_DWELLINGS];
} CensusTract;

static CensusTract *tracts = NULL;
static int          n_areas = 0;
static int         *tract_status = NULL; /* TractStatus values, size n_areas (§3) */

/* ---- household-configuration catalog (raw, pre-motifs[], size n_catalog) ----
 * Parsed straight off household_config_dynamo_*.csv, household_conf already
 * canonicalized (§2) -- this is what get_or_create_conf_pos and
 * finalize_motifs read from; never touched again after finalize_motifs runs. */
typedef struct {
    int    idx;
    int    macroregional_id;
    char   conf[MAX_CONF];
    int    size_index;
    int    n_tokens;
    double weighted_count;
    double prob;
    int    agents[N_AGENTS];
} CatalogRow;

static CatalogRow *catalog = NULL;
static int         n_catalog = 0;
static int         catalog_max_idx = 0;

/* ---- PMD-003 §5: extra-config registry ----
 * Bounded by n_areas (at most one net-new composition per trivial_single
 * tract -- trivial_singles_only tracts are expected to always hit an
 * existing catalog single-agent row in practice, same assumption
 * prototype_siesta.c makes; this brief's own fixture is built so that's true
 * here too). Purely a pre-pass scratch structure: read by
 * get_or_create_conf_pos while catalog[]/tracts[] are the only things that
 * exist yet, folded into motifs[] by finalize_motifs, then freed. */
typedef struct {
    int  idx;
    char conf[MAX_CONF];
} ExtraEntry;

static ExtraEntry *extras     = NULL;
static int         n_extras   = 0;
static int         extras_cap = 0; /* == n_areas */

/* ---- motif catalogue (final, load-time-allocated once n_extras is known) ----
 * PMD-003 §5: catalog rows occupy positions [0, n_catalog) in exactly
 * catalog[]'s load order, extras occupy [n_catalog, n_motifs) in exactly
 * extras[]'s mint order -- get_or_create_conf_pos relies on this to hand out
 * final array positions during the forced pass, before motifs[] itself
 * exists (see that function's own comment). */
typedef struct {
    int    idx;                 /* the real catalog/extra idx -- the ONLY
                                    thing a future output writer would emit
                                    as a sparse_vector key; never the array
                                    position this struct lives at. */
    int    macroregional_id;    /* -1 for extras -- see is_extra below */
    char   household_conf[MAX_CONF];
    int    size_index;
    int    n_tokens;
    double weighted_count;
    double prob;
    int    agents[N_AGENTS];
    int    is_extra;            /* PMD-003 §5 -- minted by the trivial pass.
                                    Never a candidate once PMD-004's domain
                                    builders exist -- same exclusion rule as
                                    prototype_siesta.c's is_extra motifs. */
} Motif;

static Motif *motifs   = NULL;
static int    n_motifs = 0;

/* ---- sparse per-area allocation storage (unchanged shape from
 * prototype_siesta.c -- household_type_indices holds motif ARRAY POSITIONS,
 * for trivial-forced areas here; a future PMD-004 ladder solve reuses the
 * same struct for its own areas). ---- */
typedef struct {
    int32_t  size;
    int32_t  capacity;
    int32_t *household_type_indices;
    int32_t *household_type_count;
} AreaSparse;

static AreaSparse *area_sparse   = NULL; /* size n_areas */
static int         *area_feasible = NULL; /* size n_areas -- 1 once solved
                                              (forced pass for trivial tracts,
                                              phase1/phase2 for ladder tracts) */

/* ---- load-time scratch, sized to n_motifs once known (no allocation inside
 * solve_subset_residual/solve_area_residual/phase1/phase2 -- CLAUDE.md's
 * dynamic-memory policy, same discipline as prototype_siesta.c) ---- */
static int    *x_result_buf      = NULL;
static int    *filter_idx_buf    = NULL;
static int    *sample_idx_buf    = NULL;
static double *sample_weight_buf = NULL;
static int    *domain_sample_buf = NULL;

static double *h_track = NULL; /* size n_motifs -- weighted_count read
                                   directly off the catalog (PMD-004 §1) */
static double *p_track = NULL; /* size n_motifs */

/* per-area signed violation (allocated - target) on each of the N_HARD_ROWS
 * hard rows -- ladder tracts only, all-zero (calloc) for trivial tracts,
 * which never touch this. Needed for Phase 2's Metropolis objective; NOT
 * surfaced in the JSON output (same as prototype_siesta.c). */
static double *area_violation = NULL; /* size n_areas*N_HARD_ROWS */
static int    *perm_buf       = NULL; /* size n_ladder_areas, Fisher-Yates scratch */

/* ---- macroregion grouping (PMD-004 §2 -- ports build_macro_groups
 * unchanged, macroregional_ID already derived upstream by PMD-000) ---- */
typedef struct { int id; } MacroGroup;

static MacroGroup *macro_groups   = NULL; /* size n_motifs upper bound */
static int          n_macro_groups = 0;
static int         *total_per_region = NULL; /* size n_macro_groups */
static int         *done_per_region  = NULL; /* size n_macro_groups, reset per pass */

static SknBarSet *pbar = NULL;

/* Debugging probe (ported from prototype_siesta.c, same rationale: a
 * feasibility-first, "make sure the run finishes" pair of knobs worth having
 * from day one rather than rediscovering the same HiGHS-hangs-occasionally
 * issue against this schema too). 0.0 disables the time limit, matching
 * HiGHS's own "no time limit" default. */
static double g_highs_time_limit = 0.0;

/* mip_rel_gap: same 1% default prototype_siesta.c settled on (HiGHS's own
 * 1e-4 default proved too tight in practice there) -- ported unchanged
 * rather than re-derived, since nothing about this schema's scale changes
 * the reasoning (see prototype_siesta.c's own comment for the full case). */
static double g_mip_rel_gap = 0.01;

/* --timeout-to-elastic: same escalation policy as prototype_siesta.c --
 * a non-elastic (Tier 1/2) solve that times out with NO feasible solution
 * jumps straight to Tier 3/elastic instead of halting the run. */
static int g_timeout_to_elastic = 0;

/* ---- PMD-004 §1: candidate domains, ladder-only ----
 * area_candidates is sized n_areas but only ever populated for entries with
 * status_ladder(tract_status[t]) true -- trivial/excluded tracts' slots stay
 * {0,NULL}, and are never read (ladder_areas[] is the only thing that ever
 * indexes into it). */
typedef struct {
    int32_t  size;
    int32_t *indices;
} AreaCandidates;

static AreaCandidates *area_candidates  = NULL; /* size n_areas */
static AreaCandidates *macro_candidates = NULL; /* size n_macro_groups */

static int *ladder_areas   = NULL; /* size n_areas upper bound -- tract indices
                                       with status_ladder true */
static int  n_ladder_areas = 0;

/* ---- residual-objective HiGHS scratch (2*n_motifs columns: x_c integer +
 * t_c continuous per candidate, plus 2*N_HARD_ROWS always-present slack
 * columns; N_HARD_ROWS + 2*n_motifs rows) -- same shape as
 * prototype_siesta.c's ResidualScratch. ---- */
typedef struct {
    double *col_cost;
    double *col_lower;
    double *col_upper;
    int    *integrality;
    double *row_lower;
    double *row_upper;
    int    *a_row;
    int    *a_col;
    double *a_val;
    int    *a_start;
    int    *col_count;
    int    *fill_pos;
    int    *a_index;
    double *a_value;
    double *col_value;
} ResidualScratch;

static ResidualScratch res_scratch;

/* ==================================================================== */
/* ---- helpers: tokens, canonicalization, agent parsing ---- */

static int cmp_token(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* Number of '|'-separated tokens in a household_conf string (CODEBOOK.md:
 * household_conf is a '|'-joined sorted list -- not prototype_siesta.c's
 * ','-joined convention). */
static int count_tokens(const char *conf)
{
    int n = 0;
    const char *p = conf;
    while (*p) {
        while (*p == '|') p++;
        if (!*p) break;
        n++;
        while (*p && *p != '|') p++;
    }
    return n;
}

/* PMD-003 §2 (via CODEBOOK.md): canonicalizes a '|'-joined household
 * composition string by parsing it into tokens and re-sorting them
 * lexicographically -- matching Python's sorted(). Applied uniformly to
 * catalog rows (load_catalog) AND forced-solve-generated composition
 * strings (solve_trivial_single) via this single shared function, so
 * composition equality reduces to a plain string compare everywhere
 * downstream (get_or_create_conf_pos's catalog/extras lookup in particular)
 * -- same discipline as prototype_siesta.c, '|' instead of ','. */
static void canonicalize_conf(const char *raw, char *out, size_t outsz)
{
    char buf[MAX_CONF];
    strncpy(buf, raw, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    static char *toks[MAX_TOKENS];
    int n = 0;
    char *p = buf;
    while (*p) {
        while (*p == '|') p++;
        if (!*p) break;
        if (n >= MAX_TOKENS) {
            fprintf(stderr, "FATAL: canonicalize_conf: too many tokens in '%s' (max %d)\n",
                    raw, MAX_TOKENS);
            exit(1);
        }
        toks[n++] = p;
        while (*p && *p != '|') p++;
        if (*p) *p++ = '\0';
    }

    qsort(toks, (size_t)n, sizeof(char *), cmp_token);

    out[0] = '\0';
    size_t used = 0;
    for (int i = 0; i < n; i++) {
        size_t len = strlen(toks[i]);
        size_t sep = (i > 0) ? 1 : 0;
        if (used + len + sep + 1 > outsz) {
            fprintf(stderr, "FATAL: canonicalize_conf: output buffer too small for '%s'\n", raw);
            exit(1);
        }
        if (i > 0) out[used++] = '|';
        memcpy(out + used, toks[i], len);
        used += len;
        out[used] = '\0';
    }
}

/* Maps "adult_F".."youth_M" to 0..7 (agent_names' own order). A plain 8-way
 * strcmp scan -- unlike ISTAT's numeric-decode agent_token_index, there's no
 * cheaper structural shortcut available for variable-length string tokens,
 * and 8 comparisons is nothing at this scale. Returns -1 for an unrecognized
 * token (never expected against real/fixture data, but parse_agents treats
 * -1 as "skip" rather than trusting an unvalidated index). */
static int agent_token_index(const char *tok)
{
    for (int a = 0; a < N_AGENTS; a++)
        if (strcmp(tok, agent_names[a]) == 0) return a;
    return -1;
}

/* Parses a (canonicalized or raw -- token order doesn't matter for counting)
 * '|'-joined composition string into per-agent-type counts. */
static void parse_agents(const char *conf, int agents[N_AGENTS])
{
    for (int a = 0; a < N_AGENTS; a++) agents[a] = 0;
    const char *p = conf;
    while (*p) {
        while (*p == '|') p++;
        if (!*p) break;
        char tok[16]; /* longest token is "senior_F"/"senior_M", 8 chars */
        int  ti = 0;
        while (*p && *p != '|' && ti < 15) tok[ti++] = *p++;
        tok[ti] = '\0';
        int idx = agent_token_index(tok);
        if (idx >= 0) agents[idx]++;
        while (*p && *p != '|') p++;
    }
}

/* size_label is a plain integer string "1".."12" here -- no "6+" bucket to
 * special-case (PMD-003 Context item 2). Returns the 0-based dwelling index
 * (size 1 -> 0, ..., size 12 -> 11), or -1 for anything outside that range. */
static int parse_size_label(const char *label)
{
    size_t len = strlen(label);
    if (len == 0 || len > 2) return -1;
    for (size_t i = 0; i < len; i++)
        if (!isdigit((unsigned char)label[i])) return -1;
    int v = atoi(label);
    if (v < 1 || v > N_DWELLINGS) return -1;
    return v - 1;
}

/* PMD-003 §3: "888888\d$" or "999999\d$", anchored at the end of the
 * string -- same ISTAT ID convention prototype_siesta.c checks, ported here
 * for structural parity per the brief's own instruction. Re-verified this
 * session against every one of PMD-000's 6,107 real DeSO codes: every DeSO
 * ID is exactly 9 characters with its one letter always at index 4 (e.g.
 * "0114A0010") -- since that letter always falls inside the trailing 7
 * characters this pattern inspects, no real DYNAMO tract ID can ever match
 * it by construction. The check stays anyway (costs nothing, keeps this
 * file structurally parallel to prototype_siesta.c, and a future data
 * revision could in principle change the ID format) but it is confirmed
 * dead code against the current DYNAMO release, not a live gate -- unlike
 * ISTAT, where this pattern is a real, meaningful exclusion. */
static int is_fictitious_id(const char *id)
{
    size_t len = strlen(id);
    if (len < 7) return 0;
    const char *tail = id + len - 7;
    int all8 = 1, all9 = 1;
    for (int i = 0; i < 6; i++) {
        if (tail[i] != '8') all8 = 0;
        if (tail[i] != '9') all9 = 0;
    }
    if (!all8 && !all9) return 0;
    return isdigit((unsigned char)tail[6]) ? 1 : 0;
}

/* ==================================================================== */
/* ---- PMD-003 §3: status classification, exact priority order ---- */
static TractStatus classify_tract(int t)
{
    const CensusTract *ct = &tracts[t];

    if (is_fictitious_id(ct->tract_id)) return STATUS_FICTITIOUS;

    int total_households = 0;
    for (int s = 0; s < N_DWELLINGS; s++) total_households += ct->dwellings[s];
    if (total_households == 0) return STATUS_NO_DWELLINGS;

    for (int a = 0; a < N_AGENTS; a++) if (ct->agents[a] < 0) return STATUS_INVALID_VALUES;
    for (int s = 0; s < N_DWELLINGS; s++) if (ct->dwellings[s] < 0) return STATUS_INVALID_VALUES;

    int total_agents = 0;
    for (int a = 0; a < N_AGENTS; a++) total_agents += ct->agents[a];
    int min_pop = 0, max_pop = 0;
    for (int s = 0; s < N_DWELLINGS; s++) {
        min_pop += DWELL_SIZE_MIN[s] * ct->dwellings[s];
        max_pop += DWELL_SIZE_MAX[s] * ct->dwellings[s];
    }
    if (total_agents > max_pop) return STATUS_POPULATION_OVER;
    if (total_agents < min_pop) return STATUS_POPULATION_UNDER;

    if (total_households == 1) return STATUS_TRIVIAL_SINGLE;

    int singles_only = ct->dwellings[0] > 0;
    for (int s = 1; s < N_DWELLINGS && singles_only; s++)
        if (ct->dwellings[s] != 0) singles_only = 0;
    if (singles_only) return STATUS_TRIVIAL_SINGLES_ONLY;

    return STATUS_VALID;
}

/* ==================================================================== */
/* ---- PMD-003 §6: status-conditioned dwelling bounds (documentation only --
 * mechanics, not implementation; HiGHS row construction is PMD-004's job) ----
 *
 * Same one-sided rule as prototype_siesta.c's solve_subset_residual (its own
 * PM-PROTO-003-A §6), generalized to these 12 dwelling rows (10 as of
 * PMD-003/PMD-004, bumped to 12 by PMD-010 -- see N_DWELLINGS' own comment).
 * For a hard row
 * r >= N_AGENTS (i.e. a dwelling-size row s = r - N_AGENTS), the LP's slack
 * pair around that row's equality target D_s is NOT symmetric once the
 * tract's status is population_over or population_under:
 *
 *   status == population_over:  row r's excess side is free (unbounded) --
 *     the allocation is only required to reach D_s from below,
 *     C_D[s] . c >= D_s (floor only, no ceiling). This is what makes the
 *     status meaningful in the first place: total_agents already exceeds
 *     max_pop for this tract's declared dwellings, so demanding an exact
 *     dwelling-count match on top of that would make the LP infeasible by
 *     construction.
 *   status == population_under: row r's shortfall side is free (unbounded)
 *     instead -- C_D[s] . c <= D_s (ceiling only, no floor), the mirror
 *     case: total_agents already falls short of min_pop, so an exact match
 *     would again be infeasible by construction.
 *   status == valid (or any agent row, regardless of status): both sides
 *     stay pinned -- exact equality unless a future Tier 3/elastic fallback
 *     relaxes it (PMD-004's concern, not this brief's).
 *
 * Hand-verified against this brief's own fixture (prototypes/data/
 * census_tracts_dynamo_fixture.csv): FX0000005A (population_over) has
 * total_agents=5 against a single size-1 dwelling bucket (D_1=2, so
 * max_pop=2) -- under this rule its dwelling row's floor requirement is
 * "at least 2 size-1 households", never "exactly 2", which is what a future
 * HiGHS solve needs to stay feasible for it. FX0000006A (population_under)
 * has total_agents=3 against a single size-10 dwelling bucket (D_10=1, so
 * min_pop=10) -- its dwelling row's ceiling requirement is "at most 1
 * size-10 household", never "exactly 1", for the same reason. Neither tract
 * is solved by this file (PMD-003 has no HiGHS/LP machinery at all) -- this
 * is a hand-trace of the rule's arithmetic against those two tracts' raw
 * numbers, not a claim that either has actually been allocated.
 */

/* ==================================================================== */
/* ---- loading ---- */

static int df_col_index(const DataFrame *df, const char *name)
{
    for (int i = 0; i < df->col_count; i++)
        if (strcmp(df->names[i], name) == 0) return i;
    return -1;
}

/* Reads column `name` into out_buf as strings, regardless of whether
 * skn_csv's type inference classified it as DF_STRING or DF_INT.
 *
 * skn_csv infers a column's type from its cell contents (a column becomes
 * DF_STRING only once some cell isn't a bare number), and skn_df.h's public
 * df_load never exposes a schema-override entry point -- it always calls
 * the type-inferring csv_load. That's fine for columns that are
 * semantically numbers, but size_label here is a label that merely LOOKS
 * numeric (every value "1".."12" is all-digit, so skn_csv will infer
 * DF_INT for it, same failure mode prototype_siesta.c hit on ISTAT's
 * size_label when its fixture had no "6+" row) and df_get_string hard-exits
 * the moment inference guesses DF_INT for it. Fixed at the loader: read
 * whichever type inference actually produced and format back to the same
 * digit string either way. Safe here (unlike census_tract_ID, see
 * load_tracts) because size_label's values are always tiny (1..12, nowhere
 * near 32-bit int overflow). */
static void df_get_string_lenient(const DataFrame *df, const char *name,
                                  char out_buf[][MAX_ID], int row_count)
{
    int idx = df_col_index(df, name);
    if (idx < 0) {
        fprintf(stderr, "FATAL: column '%s' not found\n", name);
        exit(1);
    }
    if (df->types[idx] == DF_STRING) {
        for (int r = 0; r < row_count; r++) {
            strncpy(out_buf[r], df->data[idx].s[r], MAX_ID - 1);
            out_buf[r][MAX_ID - 1] = '\0';
        }
    } else if (df->types[idx] == DF_INT) {
        for (int r = 0; r < row_count; r++)
            snprintf(out_buf[r], MAX_ID, "%d", df->data[idx].i[r]);
    } else {
        fprintf(stderr, "FATAL: column '%s' has an unexpected type for a lenient string read\n", name);
        exit(1);
    }
}

/* Reads column `name` into out_buf as doubles, regardless of whether
 * skn_csv's type inference classified it as DF_DOUBLE, DF_INT, or (see
 * below) DF_STRING.
 *
 * Two distinct bugs found running against PMD-000's real output, neither
 * caught by this brief's fixture-only hand-trace (both explained below):
 *
 * (1) DF_INT case -- unlike ISTAT's household_config_siesta_real.csv
 *     (weighted_count always fractional, e.g. "1147.001..."), DYNAMO's
 *     weighted_count is `count` carried through unchanged (PMD-000 §2) -- a
 *     raw integer, always written without a decimal point (verified against
 *     all 6,451 real rows: zero contain '.'). skn_csv's inference therefore
 *     always classifies this column DF_INT, and a plain df_get_double
 *     hard-exits the moment that happens -- the exact DF_INT-vs-DF_STRING
 *     trap df_get_string_lenient already exists to dodge for size_label,
 *     just on the double side.
 *
 * (2) DF_STRING case -- skn_csv's csv__infer_cell has no notion of
 *     scientific notation: it accepts `digits[.digits]` and nothing past
 *     that, so a cell like "6.494959754725279e-05" (pandas' own
 *     to_csv formatting for a very small float) fails inference and the
 *     cell -- and therefore its WHOLE column, since one non-numeric cell
 *     demotes the entire column to DF_STRING -- comes back as plain text.
 *     Confirmed against the real prob_given_size_given_macroregion column:
 *     47 of 6,451 rows use scientific notation (rare/small motifs), enough
 *     to flip the whole column to DF_STRING even though every other cell
 *     looks like an ordinary float. Handled here with strtod(), which DOES
 *     understand exponents.
 *
 * Both bugs share the same root cause: this file's fixture
 * (household_config_dynamo_fixture.csv) has neither problem (small,
 * hand-picked values, no scientific notation) and the fixture hand-trace
 * never executes load_catalog itself -- only the classification/forced-
 * solve arithmetic downstream of it -- so it couldn't have caught either. */
static void df_get_double_lenient(const DataFrame *df, const char *name,
                                  double *out_buf, int row_count)
{
    int idx = df_col_index(df, name);
    if (idx < 0) {
        fprintf(stderr, "FATAL: column '%s' not found\n", name);
        exit(1);
    }
    if (df->types[idx] == DF_DOUBLE) {
        for (int r = 0; r < row_count; r++) out_buf[r] = df->data[idx].d[r];
    } else if (df->types[idx] == DF_INT) {
        for (int r = 0; r < row_count; r++) out_buf[r] = (double)df->data[idx].i[r];
    } else if (df->types[idx] == DF_STRING) {
        for (int r = 0; r < row_count; r++) {
            const char *s = df->data[idx].s[r];
            char *endptr = NULL;
            out_buf[r] = strtod(s, &endptr);
            if (endptr == s || *endptr != '\0') {
                fprintf(stderr, "FATAL: column '%s' row %d value '%s' is not parseable as a double\n",
                        name, r, s);
                exit(1);
            }
        }
    } else {
        fprintf(stderr, "FATAL: column '%s' has an unexpected type for a lenient double read\n", name);
        exit(1);
    }
}

static int load_catalog(const char *path)
{
    DataFrame *df = df_load(path);
    if (!df) { fprintf(stderr, "Failed to load %s\n", path); return 1; }

    DfIntCol idx_col   = df_get_int(df, "idx");
    DfIntCol macro_col = df_get_int(df, "macroregional_id");
    DfStrCol conf_col  = df_get_string(df, "household_conf");

    n_catalog = idx_col.count;
    char (*label_buf)[MAX_ID] = malloc((size_t)(n_catalog > 0 ? n_catalog : 1) * sizeof(*label_buf));
    double *wcnt_buf = malloc((size_t)(n_catalog > 0 ? n_catalog : 1) * sizeof(double));
    double *prob_buf = malloc((size_t)(n_catalog > 0 ? n_catalog : 1) * sizeof(double));
    catalog = (CatalogRow *)calloc((size_t)n_catalog, sizeof(CatalogRow));
    if (!catalog || !label_buf || !wcnt_buf || !prob_buf) {
        fprintf(stderr, "Out of memory allocating %d catalog rows\n", n_catalog);
        free(label_buf);
        free(wcnt_buf);
        free(prob_buf);
        df_free(df);
        return 1;
    }
    df_get_string_lenient(df, "size_label", label_buf, n_catalog);
    df_get_double_lenient(df, "weighted_count", wcnt_buf, n_catalog);
    df_get_double_lenient(df, "prob_given_size_given_macroregion", prob_buf, n_catalog);

    catalog_max_idx = 0;
    for (int i = 0; i < n_catalog; i++) {
        catalog[i].idx             = idx_col.data[i];
        catalog[i].macroregional_id = macro_col.data[i];
        canonicalize_conf(conf_col.data[i], catalog[i].conf, sizeof(catalog[i].conf));
        catalog[i].size_index  = parse_size_label(label_buf[i]);
        if (catalog[i].size_index < 0) {
            fprintf(stderr, "FATAL: catalog row %d (idx=%d) has an out-of-range size_label '%s'\n",
                    i, catalog[i].idx, label_buf[i]);
            exit(1);
        }
        catalog[i].n_tokens    = count_tokens(catalog[i].conf);
        catalog[i].weighted_count = wcnt_buf[i];
        catalog[i].prob        = prob_buf[i];
        parse_agents(catalog[i].conf, catalog[i].agents);
        if (catalog[i].idx > catalog_max_idx) catalog_max_idx = catalog[i].idx;
    }
    free(label_buf);
    free(wcnt_buf);
    free(prob_buf);
    df_free(df);
    return 0;
}

/* census_tract_ID (DeSO codes, e.g. "0114A0010") always contains exactly one
 * letter (verified this session against PMD-000's full real output, see
 * is_fictitious_id's comment), so skn_csv's type inference always classifies
 * this column DF_STRING -- unlike ISTAT's all-digit census_tract_ID, which
 * needed prototype_siesta.c's read_raw_string_column raw-byte fallback both
 * to dodge the DF_INT-inference trap AND because ISTAT's IDs (~10^11-10^12)
 * overflow the DF_INT column's underlying `int` storage. Neither problem
 * applies here: a plain df_get_string is correct, and if a future data
 * revision ever did produce a pure-digit DeSO code, df_get_string's own
 * "column is not string type" hard-exit would fail loudly rather than
 * silently truncating -- exactly the fail-loud behavior wanted, with no
 * extra machinery needed to get it. */
static int load_tracts(const char *path)
{
    DataFrame *df = df_load(path);
    if (!df) { fprintf(stderr, "Failed to load %s\n", path); return 1; }

    n_areas = df->row_count;
    tracts = (CensusTract *)calloc((size_t)n_areas, sizeof(CensusTract));
    if (!tracts) {
        fprintf(stderr, "Out of memory allocating %d census tracts\n", n_areas);
        df_free(df);
        return 1;
    }

    DfStrCol id_col    = df_get_string(df, "census_tract_ID");
    DfIntCol macro_col = df_get_int(df, "macroregional_ID");
    DfIntCol agent_cols[N_AGENTS];
    for (int a = 0; a < N_AGENTS; a++) agent_cols[a] = df_get_int(df, agent_names[a]);
    DfIntCol dwell_cols[N_DWELLINGS];
    for (int s = 0; s < N_DWELLINGS; s++) dwell_cols[s] = df_get_int(df, dwell_names[s]);

    for (int r = 0; r < n_areas; r++) {
        strncpy(tracts[r].tract_id, id_col.data[r], MAX_ID - 1);
        tracts[r].tract_id[MAX_ID - 1] = '\0';
        tracts[r].macroregional_id = macro_col.data[r];
        for (int a = 0; a < N_AGENTS; a++) tracts[r].agents[a] = agent_cols[a].data[r];
        for (int s = 0; s < N_DWELLINGS; s++) tracts[r].dwellings[s] = dwell_cols[s].data[r];
    }
    df_free(df);
    return 0;
}

/* PMD-003 §5: looks up a canonicalized composition string against
 * catalog[] first, then already-minted extras[] (dedup, so two tracts with
 * the identical forced composition get the same idx), minting a new one if
 * neither has it -- direct structural port of prototype_siesta.c's
 * get_or_create_conf_pos, same array-position-before-motifs[]-exists trick
 * (see that function's own comment for the full mechanism, unchanged here). */
static int get_or_create_conf_pos(const char *canon_conf)
{
    for (int i = 0; i < n_catalog; i++)
        if (strcmp(catalog[i].conf, canon_conf) == 0) return i;
    for (int e = 0; e < n_extras; e++)
        if (strcmp(extras[e].conf, canon_conf) == 0) return n_catalog + e;

    if (n_extras >= extras_cap) {
        fprintf(stderr,
                "FATAL: extra-config registry exhausted (%d slots, bounded by n_areas per "
                "PMD-003 §5) -- more distinct trivial_single/trivial_singles_only "
                "compositions were minted than expected\n", extras_cap);
        exit(1);
    }
    strncpy(extras[n_extras].conf, canon_conf, MAX_CONF - 1);
    extras[n_extras].conf[MAX_CONF - 1] = '\0';
    extras[n_extras].idx = catalog_max_idx + 1 + n_extras;
    int pos = n_catalog + n_extras;
    n_extras++;
    return pos;
}

/* Allocates household_type_indices/_count at exactly size n (capacity==size
 * -- a trivial tract's forced allocation never changes again after this one
 * write). */
static void area_sparse_alloc_exact(AreaSparse *as, int32_t n)
{
    as->size = as->capacity = n;
    as->household_type_indices = (int32_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    as->household_type_count   = (int32_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    if (!as->household_type_indices || !as->household_type_count) {
        fprintf(stderr, "Out of memory allocating forced-solve AreaSparse (n=%d)\n", n);
        exit(1);
    }
}

/* PMD-003 §4: direct structural port of solve_trivial_single -- the sorted,
 * '|'-joined multiset of every agent in the tract (all 8 columns, expanded)
 * becomes one composition, looked up (or minted) and assigned count 1.
 * Forced regardless of whether the composition matches any nominal size
 * expectation -- that's the whole point of this status (the "monastery"
 * case: this brief's own fixture has one such tract, FX0000003M, whose
 * 5-senior_M composition is not in the fixture catalog and gets minted). */
static void solve_trivial_single(int t)
{
    char raw[MAX_CONF];
    raw[0] = '\0';
    size_t used = 0;
    int    any  = 0;
    for (int a = 0; a < N_AGENTS; a++) {
        for (int c = 0; c < tracts[t].agents[a]; c++) {
            size_t len = strlen(agent_names[a]);
            size_t sep = any ? 1 : 0;
            if (used + len + sep + 1 > sizeof(raw)) {
                fprintf(stderr, "FATAL: trivial_single composition too long for tract '%s'\n",
                        tracts[t].tract_id);
                exit(1);
            }
            if (any) raw[used++] = '|';
            memcpy(raw + used, agent_names[a], len);
            used += len;
            raw[used] = '\0';
            any = 1;
        }
    }
    if (!any) { area_sparse_alloc_exact(&area_sparse[t], 0); return; } /* no agents at all */

    char canon[MAX_CONF];
    canonicalize_conf(raw, canon, sizeof(canon));
    int pos = get_or_create_conf_pos(canon);

    area_sparse_alloc_exact(&area_sparse[t], 1);
    area_sparse[t].household_type_indices[0] = pos;
    area_sparse[t].household_type_count[0]   = 1;
}

/* PMD-003 §4: direct structural port of solve_trivial_singles_only -- every
 * dwelling is size 1, so every agent gets their own single-agent household. */
static void solve_trivial_singles_only(int t)
{
    int32_t pos_buf[N_AGENTS];
    int32_t cnt_buf[N_AGENTS];
    int     n = 0;
    for (int a = 0; a < N_AGENTS; a++) {
        int count = tracts[t].agents[a];
        if (count <= 0) continue;
        /* A single agent_names[a] token is trivially already canonical. */
        int pos = get_or_create_conf_pos(agent_names[a]);
        pos_buf[n] = pos;
        cnt_buf[n] = count;
        n++;
    }
    area_sparse_alloc_exact(&area_sparse[t], n);
    for (int i = 0; i < n; i++) {
        area_sparse[t].household_type_indices[i] = pos_buf[i];
        area_sparse[t].household_type_count[i]   = cnt_buf[i];
    }
}

/* PMD-003 §5: allocates the final motifs[] (sized catalog_row_count +
 * n_extra_minted, now fully known) and copies catalog rows then extras in,
 * in that order -- the exact ordering get_or_create_conf_pos's returned
 * positions already assume. Nothing sized off n_motifs is allocated before
 * this returns (a future PMD-004 h_track/p_track/candidate-domain pass
 * would be next). */
static void finalize_motifs(void)
{
    n_motifs = n_catalog + n_extras;
    motifs = (Motif *)calloc((size_t)n_motifs, sizeof(Motif));
    if (!motifs) {
        fprintf(stderr, "Out of memory allocating %d motifs\n", n_motifs);
        exit(1);
    }

    for (int i = 0; i < n_catalog; i++) {
        motifs[i].idx              = catalog[i].idx;
        motifs[i].macroregional_id = catalog[i].macroregional_id;
        strncpy(motifs[i].household_conf, catalog[i].conf, MAX_CONF - 1);
        motifs[i].household_conf[MAX_CONF - 1] = '\0';
        motifs[i].size_index     = catalog[i].size_index;
        motifs[i].n_tokens       = catalog[i].n_tokens;
        motifs[i].weighted_count = catalog[i].weighted_count;
        motifs[i].prob           = catalog[i].prob;
        memcpy(motifs[i].agents, catalog[i].agents, sizeof(motifs[i].agents));
        motifs[i].is_extra = 0;
    }
    for (int e = 0; e < n_extras; e++) {
        int i = n_catalog + e;
        motifs[i].idx              = extras[e].idx;
        motifs[i].macroregional_id = -1; /* extras are never a candidate */
        strncpy(motifs[i].household_conf, extras[e].conf, MAX_CONF - 1);
        motifs[i].household_conf[MAX_CONF - 1] = '\0';
        parse_agents(extras[e].conf, motifs[i].agents);
        motifs[i].n_tokens = count_tokens(extras[e].conf);
        /* No open-ended top bucket here (unlike ISTAT's "6+" clamp in
         * prototype_siesta.c's own finalize_motifs) -- size_index is just
         * n_tokens-1 directly. Safe because trivial_single's own status
         * check (classify_tract, PMD-003 §3) already guarantees
         * total_households==1 for any tract that reaches solve_trivial_single,
         * which forces n_tokens (== that tract's total_agents) to equal
         * exactly its one dwelling's single-width bucket size, always in
         * 1..N_DWELLINGS -- never derived independently here, so a defensive FATAL
         * check catches a violation of that invariant rather than silently
         * indexing motifs[i].size_index out of [0, N_DWELLINGS). */
        if (motifs[i].n_tokens < 1 || motifs[i].n_tokens > N_DWELLINGS) {
            fprintf(stderr,
                    "FATAL: extra composition '%s' (idx=%d) has %d tokens, outside 1..%d -- "
                    "trivial_single's single-dwelling invariant is violated\n",
                    extras[e].conf, motifs[i].idx, motifs[i].n_tokens, N_DWELLINGS);
            exit(1);
        }
        motifs[i].size_index = motifs[i].n_tokens - 1;
        motifs[i].weighted_count = 0.0;
        motifs[i].prob           = 0.0;
        motifs[i].is_extra = 1;
    }
}

/* h_track read directly from the catalog's weighted_count (PMD-004 §1 --
 * PMD-000's preprocessing populates it directly, no derivation needed, same
 * deliberate departure from solver.c that prototype_siesta.c already made).
 * Extras get 0, harmless since they never appear in any candidate domain. */
static void compute_h_track(void)
{
    for (int f = 0; f < n_motifs; f++)
        h_track[f] = motifs[f].is_extra ? 0.0 : motifs[f].weighted_count;
}

/* Seeds p_track with every trivial tract's already-forced allocation
 * (catalog motifs only -- an extra-composition entry never touches
 * p_track/h_track). Must happen before Phase 1 -- trivial tracts draw from
 * the same national household-type pool the ladder tracts compete over, so
 * leaving p_track at zero for them would let the ladder double-book
 * capacity trivial tracts already consumed (same reasoning as
 * prototype_siesta.c's own seed_p_track_from_trivial). */
static void seed_p_track_from_trivial(void)
{
    for (int t = 0; t < n_areas; t++) {
        if (!status_trivial((TractStatus)tract_status[t])) continue;
        for (int i = 0; i < area_sparse[t].size; i++) {
            int f = area_sparse[t].household_type_indices[i];
            if (motifs[f].is_extra) continue;
            p_track[f] += area_sparse[t].household_type_count[i];
        }
    }
}

static int find_macro_group(int macro_id)
{
    for (int g = 0; g < n_macro_groups; g++)
        if (macro_groups[g].id == macro_id) return g;
    return -1;
}

/* PMD-004 §2: ports build_macro_groups unchanged -- macroregional_ID is
 * already a plain int derived upstream by PMD-000 from the deso/kommun geo_id
 * prefix, no new geography logic belongs here. */
static int build_macro_groups(void)
{
    macro_groups = (MacroGroup *)calloc((size_t)n_motifs, sizeof(MacroGroup));
    if (!macro_groups) { fprintf(stderr, "Out of memory allocating macro groups\n"); return 1; }
    n_macro_groups = 0;
    for (int f = 0; f < n_motifs; f++) {
        if (motifs[f].is_extra) continue;
        if (find_macro_group(motifs[f].macroregional_id) < 0)
            macro_groups[n_macro_groups++].id = motifs[f].macroregional_id;
    }
    return 0;
}

/* ==================================================================== */
/* ---- log_stderr / progress bars (ported unchanged from prototype_siesta.c,
 * added back to this file post-PMD-004 -- see file header). ---- */

static void log_stderr(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (pbar) {
        char buf[1024];
        vsnprintf(buf, sizeof(buf), fmt, ap);
        sbars_log(pbar, SKN_LOG_INFO, "%s", buf);
    } else {
        vfprintf(stderr, fmt, ap);
    }
    va_end(ap);
}

static void progress_pass_reset(void)
{
    if (!pbar) return;
    for (int g = 0; g < n_macro_groups; g++) done_per_region[g] = 0;
    sbars_update(pbar, 0, 0);
    sbars_update(pbar, 1, 0);
}

static void progress_area_done(int macro_id)
{
    if (!pbar) return;
    sbars_step(pbar, 0, 1);
    int g = find_macro_group(macro_id);
    if (g < 0) return;
    done_per_region[g]++;
    if (done_per_region[g] == total_per_region[g]) sbars_step(pbar, 1, 1);
}

/* ==================================================================== */
/* ---- PMD-004 §1: candidate domains ----
 * Direct port of prototype_siesta.c's build_candidate_subset: the
 * population_over carve-out (its dwelling rows have no upper bound, §6) is
 * skipped for that status specifically, so a zero declared count in one size
 * bucket does not forbid the LP from using that bucket -- without this the
 * ladder's Tier 1/2 domain would be needlessly hopeless for over-population
 * tracts and every one would fall straight to Tier 3, defeating §6's whole
 * point (same reasoning as prototype_siesta.c's own comment). */
static int build_candidate_subset(int macro_id, TractStatus status,
                                  const int agent_targets[N_AGENTS],
                                  const int dwellings[N_DWELLINGS],
                                  int *filter_idx)
{
    int n_filtered = 0;
    for (int f = 0; f < n_motifs; f++) {
        if (motifs[f].is_extra) continue;
        if (motifs[f].macroregional_id != macro_id) continue;
        int ok = 1;
        for (int a = 0; a < N_AGENTS && ok; a++)
            if (motifs[f].agents[a] > agent_targets[a]) ok = 0;
        if (ok && status != STATUS_POPULATION_OVER) {
            if (dwellings[motifs[f].size_index] == 0) ok = 0;
        }
        if (ok) filter_idx[n_filtered++] = f;
    }
    return n_filtered;
}

/* Tier 2/3's unrestricted domain -- macroregion match only, extras excluded,
 * no target-based filtering. */
static int build_macro_only_candidates(int macro_id, int *out_idx)
{
    int n = 0;
    for (int f = 0; f < n_motifs; f++)
        if (!motifs[f].is_extra && motifs[f].macroregional_id == macro_id)
            out_idx[n++] = f;
    return n;
}

/* Ported unchanged: draws up to sample_cap distinct motif indices from
 * source_indices, weighted by max(h[i]-p[i], 0), falling back to uniform
 * weighting the moment weighted selection would stall. */
static int sample_by_exp(int *domain_out, const int32_t *source_indices, int source_size,
                         const double *h, const double *p, int sample_cap)
{
    for (int i = 0; i < source_size; i++) {
        int idx = (int)source_indices[i];
        sample_idx_buf[i] = idx;
        double w = h[idx] - p[idx];
        sample_weight_buf[i] = (w > 0.0) ? w : 0.0;
    }

    int remaining = source_size;
    double total_weight = 0.0;
    for (int i = 0; i < remaining; i++) total_weight += sample_weight_buf[i];
    if (total_weight <= 0.0 && remaining > 0) {
        for (int i = 0; i < remaining; i++) sample_weight_buf[i] = 1.0;
        total_weight = (double)remaining;
    }

    int want = (sample_cap < source_size) ? sample_cap : source_size;
    int n_drawn = 0;
    while (n_drawn < want && remaining > 0) {
        double r = ((double)rand() / ((double)RAND_MAX + 1.0)) * total_weight;
        double cum = 0.0;
        int j = remaining - 1;
        for (int i = 0; i < remaining; i++) {
            cum += sample_weight_buf[i];
            if (r < cum) { j = i; break; }
        }
        domain_out[n_drawn++] = sample_idx_buf[j];
        total_weight -= sample_weight_buf[j];
        sample_idx_buf[j]    = sample_idx_buf[remaining - 1];
        sample_weight_buf[j] = sample_weight_buf[remaining - 1];
        remaining--;
        if (total_weight <= 0.0 && remaining > 0) {
            total_weight = 0.0;
            for (int i = 0; i < remaining; i++) { sample_weight_buf[i] = 1.0; total_weight += 1.0; }
        }
    }
    return n_drawn;
}

/* Computed once, before Phase 1 -- ladder tracts only. Uses filter_idx_buf
 * as scratch (safe: runs once, sequentially, before solving begins). */
static int build_all_candidates(void)
{
    macro_candidates = (AreaCandidates *)calloc((size_t)n_macro_groups, sizeof(AreaCandidates));
    area_candidates  = (AreaCandidates *)calloc((size_t)n_areas, sizeof(AreaCandidates));
    if (!macro_candidates || !area_candidates) {
        fprintf(stderr, "Out of memory allocating candidate domains\n");
        return 1;
    }

    for (int g = 0; g < n_macro_groups; g++) {
        int n = build_macro_only_candidates(macro_groups[g].id, filter_idx_buf);
        macro_candidates[g].size = n;
        macro_candidates[g].indices = (int32_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
        if (!macro_candidates[g].indices) {
            fprintf(stderr, "Out of memory allocating macro_candidates[%d]\n", g);
            return 1;
        }
        for (int i = 0; i < n; i++) macro_candidates[g].indices[i] = (int32_t)filter_idx_buf[i];
    }

    for (int k = 0; k < n_ladder_areas; k++) {
        int r = ladder_areas[k];
        int n = build_candidate_subset(tracts[r].macroregional_id, (TractStatus)tract_status[r],
                                       tracts[r].agents, tracts[r].dwellings, filter_idx_buf);
        area_candidates[r].size = n;
        if (n > 0) {
            area_candidates[r].indices = (int32_t *)malloc((size_t)n * sizeof(int32_t));
            if (!area_candidates[r].indices) {
                fprintf(stderr, "Out of memory allocating area_candidates[%d]\n", r);
                return 1;
            }
            for (int i = 0; i < n; i++) area_candidates[r].indices[i] = (int32_t)filter_idx_buf[i];
        } else {
            area_candidates[r].indices = NULL; /* Tier 1/2 both hopeless, see solve_area_residual */
        }
    }
    return 0;
}

/* ==================================================================== */
/* ---- AreaSparse read/write (ported unchanged from prototype_siesta.c) ---- */

static int32_t area_sparse_lookup(const AreaSparse *as, int32_t motif_pos)
{
    for (int32_t i = 0; i < as->size; i++)
        if (as->household_type_indices[i] == motif_pos) return as->household_type_count[i];
    return 0;
}

static void area_sparse_store(AreaSparse *as, const char *area_id,
                              const int *filter_idx, int n_filtered, const int *x_result)
{
    int32_t needed = 0;
    for (int i = 0; i < n_filtered; i++)
        if (x_result[filter_idx[i]] != 0) needed++;

    if (needed > as->capacity) {
        int32_t was_populated = (as->capacity > 0);
        int32_t new_cap = needed + 8;
        int32_t *new_idx = (int32_t *)realloc(as->household_type_indices, (size_t)new_cap * sizeof(int32_t));
        int32_t *new_cnt = (int32_t *)realloc(as->household_type_count, (size_t)new_cap * sizeof(int32_t));
        if (!new_idx || !new_cnt) {
            fprintf(stderr, "Out of memory growing AreaSparse for area '%s' (capacity %d -> %d)\n",
                   area_id, as->capacity, new_cap);
            exit(1);
        }
        as->household_type_indices = new_idx;
        as->household_type_count   = new_cnt;
        if (was_populated)
            log_stderr("AreaSparse regrown for area '%s': capacity %d -> %d\n", area_id, as->capacity, new_cap);
        as->capacity = new_cap;
    }

    as->size = 0;
    for (int i = 0; i < n_filtered; i++) {
        int f = filter_idx[i];
        int cnt = x_result[f];
        if (cnt == 0) continue;
        as->household_type_indices[as->size] = f;
        as->household_type_count[as->size]   = cnt;
        as->size++;
    }
}

/* ==================================================================== */
/* ---- debugging probe: HiGHS time-limit trip (ported from
 * prototype_siesta.c, same rationale -- see that file's own comment). ---- */

static const char *model_status_name(HighsInt s)
{
    static const char *names[] = {
        "Notset", "LoadError", "ModelError", "PresolveError", "SolveError",
        "PostsolveError", "ModelEmpty", "Optimal", "Infeasible",
        "UnboundedOrInfeasible", "Unbounded", "ObjectiveBound", "ObjectiveTarget",
        "TimeLimit", "IterationLimit", "Unknown", "SolutionLimit", "Interrupt",
    };
    if (s >= 0 && (size_t)s < sizeof(names) / sizeof(names[0])) return names[s];
    return "???";
}

static const char *solution_status_name(HighsInt s)
{
    if (s == kHighsSolutionStatusNone)       return "None";
    if (s == kHighsSolutionStatusInfeasible) return "Infeasible";
    if (s == kHighsSolutionStatusFeasible)   return "Feasible";
    return "???";
}

/* Never returns -- prints everything needed to reproduce and inspect this
 * exact solve outside the program, then exits(2). */
static void probe_dump_and_exit(void *highs, const ResidualScratch *rc,
                                const int *motif_indices, int n_subset,
                                int area_idx, int tier, int elastic,
                                int dummy_objective,
                                TractStatus status,
                                const int agent_targets[N_AGENTS],
                                const int dwellings[N_DWELLINGS])
{
    HighsInt model_status = Highs_getModelStatus(highs);
    HighsInt sol_status = kHighsSolutionStatusNone;
    Highs_getIntInfoValue(highs, "primal_solution_status", &sol_status);
    double obj = 0.0, mip_gap = 0.0, mip_dual_bound = 0.0;
    int64_t mip_node_count = 0;
    Highs_getDoubleInfoValue(highs, "objective_function_value", &obj);
    Highs_getDoubleInfoValue(highs, "mip_gap", &mip_gap);
    Highs_getDoubleInfoValue(highs, "mip_dual_bound", &mip_dual_bound);
    Highs_getInt64InfoValue(highs, "mip_node_count", &mip_node_count);

    fprintf(stdout, "\n=== HiGHS TIME LIMIT PROBE ===\n");
    fprintf(stdout, "Tract ID:          %s\n", tracts[area_idx].tract_id);
    fprintf(stdout, "Macroregional ID:  %d\n", tracts[area_idx].macroregional_id);
    fprintf(stdout, "Tract status:      %s\n", status_names[status]);
    fprintf(stdout, "Ladder position:   area_idx=%d\n", area_idx);
    fprintf(stdout, "Tier:              %d   elastic=%d   dummy_objective=%d\n", tier, elastic, dummy_objective);
    fprintf(stdout, "n_subset (candidate columns): %d\n", n_subset);
    fprintf(stdout, "HiGHS time_limit:  %.3fs\n", g_highs_time_limit);

    fprintf(stdout, "\n--- Agent targets (nonzero) ---\n");
    for (int a = 0; a < N_AGENTS; a++)
        if (agent_targets[a]) fprintf(stdout, "  %s = %d\n", agent_names[a], agent_targets[a]);
    fprintf(stdout, "--- Dwelling targets ---\n");
    for (int s = 0; s < N_DWELLINGS; s++)
        fprintf(stdout, "  %s = %d\n", dwell_names[s], dwellings[s]);

    fprintf(stdout, "\n--- HiGHS result ---\n");
    fprintf(stdout, "model_status:            %s (%lld)\n", model_status_name(model_status), (long long)model_status);
    fprintf(stdout, "primal_solution_status:  %s\n", solution_status_name(sol_status));
    fprintf(stdout, "objective_function_value: %.6g\n", obj);
    fprintf(stdout, "mip_gap (%%):             %.6g\n", mip_gap);
    fprintf(stdout, "mip_dual_bound:          %.6g\n", mip_dual_bound);
    fprintf(stdout, "mip_node_count:          %lld\n", (long long)mip_node_count);
    fprintf(stdout, "num_col=%d num_row=%d nnz=%d\n",
           Highs_getNumCol(highs), Highs_getNumRow(highs), Highs_getNumNz(highs));

    fprintf(stdout, "\n--- Candidate domain (%d motifs offered to this solve) ---\n", n_subset);
    for (int c = 0; c < n_subset; c++) {
        int f = motif_indices[c];
        fprintf(stdout, "  [%d] pos=%d idx=%d size=%s conf=\"%s\"\n",
               c, f, motifs[f].idx, dwell_names[motifs[f].size_index], motifs[f].household_conf);
    }

    if (sol_status == kHighsSolutionStatusFeasible) {
        double *col_value = (double *)calloc((size_t)Highs_getNumCol(highs), sizeof(double));
        if (col_value) {
            Highs_getSolution(highs, col_value, NULL, NULL, NULL);
            fprintf(stdout, "\n--- Incumbent (feasible, gap=%.4g%% -- may not be proven optimal) ---\n", mip_gap);
            for (int c = 0; c < n_subset; c++) {
                int cnt = (int)(col_value[c] + 0.5);
                if (cnt == 0) continue;
                int f = motif_indices[c];
                fprintf(stdout, "  idx=%d conf=\"%s\" count=%d\n", motifs[f].idx, motifs[f].household_conf, cnt);
            }
            int slack_minus_base = 2 * n_subset;
            int slack_plus_base  = slack_minus_base + N_HARD_ROWS;
            fprintf(stdout, "--- Incumbent's per-row slack (shortfall/excess) ---\n");
            for (int r = 0; r < N_HARD_ROWS; r++) {
                double sm = col_value[slack_minus_base + r];
                double sp = col_value[slack_plus_base + r];
                if (sm != 0.0 || sp != 0.0)
                    fprintf(stdout, "  row %d (%s): shortfall=%.4g excess=%.4g\n",
                           r, (r < N_AGENTS) ? agent_names[r] : dwell_names[r - N_AGENTS], sm, sp);
            }
            free(col_value);
        }
    } else {
        fprintf(stdout, "\n--- No feasible incumbent found before the time limit ---\n");
    }

    (void)rc;
    fprintf(stdout, "\n=== exiting for investigation (exit code 2) ===\n");
    fflush(stdout);
    exit(2);
}

/* ---- PMD-004 §1: residual-distance objective, status-conditioned
 * dwelling-row bounds (§6, now actually wired up), optionally elastic ----
 * Direct port of prototype_siesta.c's solve_subset_residual -- same
 * abs-value-linearization + always-present-slack-pair machinery, generalized
 * to N_AGENTS=8/N_DWELLINGS=12. Each hard row r's slack pair is either
 * "always free" (population_over's excess side, population_under's
 * shortfall side -- PMD-003 §6) or "pinned to 0 unless elastic" (every other
 * case) -- see PMD-003 §6's documentation comment for the full rule and its
 * hand-trace against this file's fixture. dummy_objective (Phase 1's
 * feasibility-only mode) skips the whole t_c/abs-value apparatus when
 * n_t==0, same as prototype_siesta.c. */
static int solve_subset_residual(ResidualScratch *rc, int *x_result,
                                 const int *motif_indices, int n_subset,
                                 TractStatus status,
                                 const int agent_targets[N_AGENTS],
                                 const int dwellings[N_DWELLINGS],
                                 const double *h, const double *p,
                                 int elastic, double elastic_penalty,
                                 int dummy_objective,
                                 double violation_out[N_HARD_ROWS],
                                 double *obj_out,
                                 int area_idx, int tier,
                                 int *out_timeout_no_solution)
{
    int n_t = dummy_objective ? 0 : n_subset;
    int slack_minus_base = n_subset + n_t;
    int slack_plus_base  = slack_minus_base + N_HARD_ROWS;
    int num_col = slack_plus_base + N_HARD_ROWS;
    int num_row = N_HARD_ROWS + 2 * n_t;

    for (int c = 0; c < n_subset; c++) {
        rc->col_lower[c] = 0.0;
        rc->col_upper[c] = 1e30;
        rc->integrality[c] = (int)kHighsVarTypeInteger;
        rc->col_cost[c] = 0.0;
    }
    for (int c = 0; c < n_t; c++) {
        int tc = n_subset + c;
        rc->col_lower[tc] = 0.0;
        rc->col_upper[tc] = 1e30;
        rc->integrality[tc] = (int)kHighsVarTypeContinuous;
        rc->col_cost[tc] = 1.0;
    }

    for (int r = 0; r < N_HARD_ROWS; r++) {
        int sm = slack_minus_base + r;
        int sp = slack_plus_base + r;
        rc->integrality[sm] = (int)kHighsVarTypeContinuous;
        rc->integrality[sp] = (int)kHighsVarTypeContinuous;
        rc->col_lower[sm] = 0.0;
        rc->col_lower[sp] = 0.0;

        /* Agent rows (r < N_AGENTS): never free. Dwelling rows (r >=
         * N_AGENTS): status-conditioned, PMD-003 §6. */
        int free_minus = 0, free_plus = 0;
        if (r >= N_AGENTS) {
            if (status == STATUS_POPULATION_OVER)  free_plus  = 1; /* no upper bound: excess is free */
            if (status == STATUS_POPULATION_UNDER) free_minus = 1; /* no lower bound: shortfall is free */
        }

        rc->col_upper[sm] = (free_minus || elastic) ? 1e30 : 0.0;
        rc->col_cost[sm]  = free_minus ? 0.0 : (elastic ? elastic_penalty : 0.0);
        rc->col_upper[sp] = (free_plus || elastic) ? 1e30 : 0.0;
        rc->col_cost[sp]  = free_plus ? 0.0 : (elastic ? elastic_penalty : 0.0);
    }

    int nnz = 0;

    for (int a = 0; a < N_AGENTS; a++) {
        rc->row_lower[a] = rc->row_upper[a] = (double)agent_targets[a];
        for (int c = 0; c < n_subset; c++) {
            int f = motif_indices[c];
            if (motifs[f].agents[a]) {
                rc->a_row[nnz] = a;
                rc->a_col[nnz] = c;
                rc->a_val[nnz] = (double)motifs[f].agents[a];
                nnz++;
            }
        }
    }
    for (int s = 0; s < N_DWELLINGS; s++) {
        int r = N_AGENTS + s;
        rc->row_lower[r] = rc->row_upper[r] = (double)dwellings[s];
        for (int c = 0; c < n_subset; c++) {
            int f = motif_indices[c];
            if (motifs[f].size_index == s) {
                rc->a_row[nnz] = r;
                rc->a_col[nnz] = c;
                rc->a_val[nnz] = 1.0;
                nnz++;
            }
        }
    }

    for (int r = 0; r < N_HARD_ROWS; r++) {
        int sm = slack_minus_base + r;
        int sp = slack_plus_base + r;
        rc->a_row[nnz] = r; rc->a_col[nnz] = sm; rc->a_val[nnz] =  1.0; nnz++;
        rc->a_row[nnz] = r; rc->a_col[nnz] = sp; rc->a_val[nnz] = -1.0; nnz++;
    }

    /* abs-value linearization of t_c >= |x_c + p_i - h_i| -- skipped
     * entirely when n_t==0 (dummy_objective). */
    for (int c = 0; c < n_t; c++) {
        int f  = motif_indices[c];
        int tc = n_subset + c;
        double p_i = p[f];
        double h_i = h[f];

        int r1 = N_HARD_ROWS + 2 * c;
        rc->row_lower[r1] = p_i - h_i;
        rc->row_upper[r1] = 1e30;
        rc->a_row[nnz] = r1; rc->a_col[nnz] = c;  rc->a_val[nnz] = -1.0; nnz++;
        rc->a_row[nnz] = r1; rc->a_col[nnz] = tc; rc->a_val[nnz] =  1.0; nnz++;

        int r2 = r1 + 1;
        rc->row_lower[r2] = h_i - p_i;
        rc->row_upper[r2] = 1e30;
        rc->a_row[nnz] = r2; rc->a_col[nnz] = c;  rc->a_val[nnz] =  1.0; nnz++;
        rc->a_row[nnz] = r2; rc->a_col[nnz] = tc; rc->a_val[nnz] =  1.0; nnz++;
    }

    for (int c = 0; c < num_col; c++) rc->col_count[c] = 0;
    for (int k = 0; k < nnz; k++) rc->col_count[rc->a_col[k]]++;
    rc->a_start[0] = 0;
    for (int c = 0; c < num_col; c++)
        rc->a_start[c + 1] = rc->a_start[c] + rc->col_count[c];
    for (int c = 0; c < num_col; c++) rc->fill_pos[c] = rc->a_start[c];
    for (int k = 0; k < nnz; k++) {
        int col = rc->a_col[k];
        int pos = rc->fill_pos[col]++;
        rc->a_index[pos] = rc->a_row[k];
        rc->a_value[pos] = rc->a_val[k];
    }

    void *highs = Highs_create();
    Highs_setBoolOptionValue(highs, "output_flag", 0);
    if (g_highs_time_limit > 0.0)
        Highs_setDoubleOptionValue(highs, "time_limit", g_highs_time_limit);
    Highs_setDoubleOptionValue(highs, "mip_rel_gap", g_mip_rel_gap);
    Highs_passMip(highs, num_col, num_row, nnz,
                 kHighsMatrixFormatColwise, kHighsObjSenseMinimize, 0.0,
                 rc->col_cost, rc->col_lower, rc->col_upper,
                 rc->row_lower, rc->row_upper,
                 rc->a_start, rc->a_index, rc->a_value,
                 rc->integrality);
    Highs_run(highs);

    HighsInt model_status = Highs_getModelStatus(highs);
    int feasible = 0;
    int timed_out_but_feasible = 0;
    if (model_status == kHighsModelStatusOptimal) {
        feasible = 1;
    } else if (model_status == kHighsModelStatusTimeLimit) {
        HighsInt sol_status = kHighsSolutionStatusNone;
        Highs_getIntInfoValue(highs, "primal_solution_status", &sol_status);
        if (sol_status == kHighsSolutionStatusFeasible) {
            feasible = 1;
            timed_out_but_feasible = 1;
        } else if (!elastic && g_timeout_to_elastic) {
            if (out_timeout_no_solution) *out_timeout_no_solution = 1;
            log_stderr("Warning: area_idx=%d tier=%d hit HiGHS time_limit (%.3gs) with NO feasible "
                      "solution -- --timeout-to-elastic active, escalating straight to Tier 3\n",
                      area_idx, tier, g_highs_time_limit);
        } else {
            probe_dump_and_exit(highs, rc, motif_indices, n_subset, area_idx, tier, elastic,
                               dummy_objective, status, agent_targets, dwellings); /* never returns */
        }
    } else {
        feasible = 0;
    }

    if (feasible) {
        Highs_getSolution(highs, rc->col_value, NULL, NULL, NULL);
        for (int c = 0; c < n_subset; c++)
            x_result[motif_indices[c]] = (int)(rc->col_value[c] + 0.5);
        if (obj_out) *obj_out = Highs_getObjectiveValue(highs);

        double local_violation[N_HARD_ROWS];
        for (int r = 0; r < N_HARD_ROWS; r++) {
            double sm = rc->col_value[slack_minus_base + r];
            double sp = rc->col_value[slack_plus_base + r];
            local_violation[r] = sp - sm;
        }
        if (violation_out) memcpy(violation_out, local_violation, sizeof(local_violation));

        if (timed_out_but_feasible) {
            char buf[2048];
            size_t used = 0;
            buf[0] = '\0';
            int any = 0;
            for (int r = 0; r < N_HARD_ROWS; r++) {
                long vi = (long)(local_violation[r] >= 0.0 ? local_violation[r] + 0.5
                                                            : local_violation[r] - 0.5);
                if (vi == 0) continue;
                char name[16];
                if (r < N_AGENTS) snprintf(name, sizeof(name), "%s", agent_names[r]);
                else               snprintf(name, sizeof(name), "size_%s", dwell_names[r - N_AGENTS]);
                int n = snprintf(buf + used, sizeof(buf) - used, "%s%s: %+ld",
                                 any ? ", " : "", name, vi);
                if (n > 0) used += (size_t)n;
                any = 1;
            }
            log_stderr("Warning: area_idx=%d tier=%d hit HiGHS time_limit (%.3gs) with a feasible "
                      "(not proven optimal) incumbent -- accepting and continuing. Violations: %s\n",
                      area_idx, tier, g_highs_time_limit, any ? buf : "(none)");
        }
    }

    Highs_destroy(highs);
    return feasible;
}

/* ---- three-tier solve ladder, ported unchanged in structure/semantics from
 * prototype_siesta.c (Tier 2 needs no retry, Tier 3's domain is the
 * unrestricted macroregion-only set, reaching Tier 3 and still failing is a
 * bug signal). status is threaded through to solve_subset_residual for §6's
 * row-bound conditioning. */
static int solve_area_residual(int area_idx, int macro_id, TractStatus status,
                               const AreaCandidates *ac, const AreaCandidates *vc,
                               const int agent_targets[N_AGENTS],
                               const int dwellings[N_DWELLINGS],
                               double elastic_penalty, int sample_cap, int max_patience,
                               int dummy_objective,
                               double violation_out[N_HARD_ROWS],
                               double *obj_out)
{
    memset(x_result_buf, 0, (size_t)n_motifs * sizeof(int));

    int tier = (ac->size == 0) ? 3 : 1;
    int elastic = (tier == 3) ? 1 : 0;
    int patience = 0;
    int n_domain = 0;

    if (tier == 3)
        n_domain = sample_by_exp(domain_sample_buf, vc->indices, vc->size, h_track, p_track, sample_cap);
    else
        n_domain = sample_by_exp(domain_sample_buf, ac->indices, ac->size, h_track, p_track, sample_cap);

    for (;;) {
        const int *domain;
        int n;
        if (tier == 2) {
            domain = (const int *)vc->indices;
            n = vc->size;
        } else {
            domain = domain_sample_buf;
            n = n_domain;
        }

        int timeout_no_solution = 0;
        int feasible = solve_subset_residual(&res_scratch, x_result_buf, domain, n, status,
                                             agent_targets, dwellings, h_track, p_track,
                                             elastic, elastic_penalty, dummy_objective,
                                             violation_out, obj_out, area_idx, tier,
                                             &timeout_no_solution);
        if (feasible || elastic) {
            if (!feasible)
                log_stderr("BUG: area infeasible even at Tier 3/elastic (macroregional_id=%d) "
                           "-- elastic rows should make this unreachable\n", macro_id);
            return feasible;
        }

        if (timeout_no_solution) {
            n_domain = sample_by_exp(domain_sample_buf, vc->indices, vc->size, h_track, p_track, sample_cap);
            tier = 3;
            elastic = 1;
            continue;
        }

        if (tier == 1) {
            patience++;
            if (patience < max_patience) {
                n_domain = sample_by_exp(domain_sample_buf, ac->indices, ac->size, h_track, p_track, sample_cap);
                continue;
            }
            tier = 2;
            continue;
        }
        n_domain = sample_by_exp(domain_sample_buf, vc->indices, vc->size, h_track, p_track, sample_cap);
        tier = 3;
        elastic = 1;
    }
}

static double residual_l1(void)
{
    double s = 0.0;
    for (int f = 0; f < n_motifs; f++) if (!motifs[f].is_extra) s += fabs(h_track[f] - p_track[f]);
    return s;
}

static void shuffle_perm(void)
{
    for (int i = 0; i < n_ladder_areas; i++) perm_buf[i] = i;
    for (int i = n_ladder_areas - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = perm_buf[i]; perm_buf[i] = perm_buf[j]; perm_buf[j] = tmp;
    }
}

static int dump_checkpoint(const char *path);

/* ---- PMD-004 §1: Phase 1 -- randomized-order first pass over ladder_areas
 * only, updating p_track as it goes. Ported from prototype_siesta.c,
 * including its progress-bar calls (see file header). ---- */
static void phase1(double elastic_penalty, int sample_cap, int max_patience,
                   int dummy_objective,
                   const char *checkpoint_out_path, int checkpoint_every_areas)
{
    shuffle_perm();
    progress_pass_reset();

    for (int k = 0; k < n_ladder_areas; k++) {
        int a = ladder_areas[perm_buf[k]];

        if (area_feasible[a]) { progress_area_done(tracts[a].macroregional_id); continue; }

        int macro_id = tracts[a].macroregional_id;
        int vidx = find_macro_group(macro_id);
        if (vidx < 0) {
            fprintf(stderr, "FATAL: tract '%s' macroregional_id=%d has no catalog motifs "
                            "(referential integrity)\n", tracts[a].tract_id, macro_id);
            exit(1);
        }
        const AreaCandidates *vc = &macro_candidates[vidx];

        double violation[N_HARD_ROWS];
        int feasible = solve_area_residual(a, macro_id, (TractStatus)tract_status[a],
                                           &area_candidates[a], vc,
                                           tracts[a].agents, tracts[a].dwellings,
                                           elastic_penalty, sample_cap, max_patience,
                                           dummy_objective,
                                           violation, NULL);
        area_feasible[a] = feasible;
        if (feasible) {
            area_sparse_store(&area_sparse[a], tracts[a].tract_id,
                              (const int *)vc->indices, vc->size, x_result_buf);
            for (int i = 0; i < area_sparse[a].size; i++)
                p_track[area_sparse[a].household_type_indices[i]] += area_sparse[a].household_type_count[i];
            for (int r = 0; r < N_HARD_ROWS; r++)
                area_violation[a * N_HARD_ROWS + r] = violation[r];
        } else {
            log_stderr("Warning: tract '%s' (macroregional_id=%d) infeasible in Phase 1\n",
                      tracts[a].tract_id, macro_id);
        }
        progress_area_done(macro_id);

        if (checkpoint_out_path && checkpoint_every_areas > 0 &&
            (k + 1) % checkpoint_every_areas == 0) {
            if (dump_checkpoint(checkpoint_out_path) == 0)
                log_stderr("[checkpoint] dumped after %d/%d Phase 1 areas -> '%s'\n",
                          k + 1, n_ladder_areas, checkpoint_out_path);
        }
    }

    if (checkpoint_out_path) {
        if (dump_checkpoint(checkpoint_out_path) == 0)
            log_stderr("[checkpoint] dumped at end of Phase 1 -> '%s'\n", checkpoint_out_path);
    }
}

/* ---- PMD-004 §1: Phase 2 -- MCMC/simulated-annealing refinement sweep over
 * ladder_areas only. Ported from prototype_siesta.c, including its
 * progress-bar calls. ---- */
static void phase2(double T0, double alpha, double epsilon, int max_sweeps, int verbose,
                   double elastic_penalty, int sample_cap, int max_patience,
                   const char *checkpoint_out_path, int *out_n_sweeps)
{
    double T = T0;
    int sweeps_run = 0;

    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        shuffle_perm();
        progress_pass_reset();
        int improved_any = 0;

        for (int k = 0; k < n_ladder_areas; k++) {
            int a = ladder_areas[perm_buf[k]];
            int macro_id = tracts[a].macroregional_id;
            if (!area_feasible[a]) { progress_area_done(macro_id); continue; }

            int vidx = find_macro_group(macro_id);
            const AreaCandidates *vc = &macro_candidates[vidx];

            for (int i = 0; i < area_sparse[a].size; i++) {
                int f = area_sparse[a].household_type_indices[i];
                p_track[f] -= area_sparse[a].household_type_count[i];
            }

            double obj_old = 0.0;
            for (int i = 0; i < vc->size; i++) {
                int f = (int)vc->indices[i];
                obj_old += fabs((double)area_sparse_lookup(&area_sparse[a], f) + p_track[f] - h_track[f]);
            }
            for (int r = 0; r < N_HARD_ROWS; r++)
                obj_old += elastic_penalty * fabs(area_violation[a * N_HARD_ROWS + r]);

            double violation[N_HARD_ROWS];
            /* dummy_objective hardcoded 0 here, always -- Phase 2's
             * Metropolis accept/reject step needs HiGHS's own choice biased
             * toward low-residual candidates, not an arbitrary feasible
             * re-shuffle (see solve_subset_residual's own comment). */
            int feasible = solve_area_residual(a, macro_id, (TractStatus)tract_status[a],
                                               &area_candidates[a], vc,
                                               tracts[a].agents, tracts[a].dwellings,
                                               elastic_penalty, sample_cap, max_patience,
                                               0,
                                               violation, NULL);

            if (!feasible) {
                for (int i = 0; i < area_sparse[a].size; i++) {
                    int f = area_sparse[a].household_type_indices[i];
                    p_track[f] += area_sparse[a].household_type_count[i];
                }
                progress_area_done(macro_id);
                continue;
            }

            double obj_new = 0.0;
            for (int i = 0; i < vc->size; i++) {
                int f = (int)vc->indices[i];
                obj_new += fabs((double)x_result_buf[f] + p_track[f] - h_track[f]);
            }
            for (int r = 0; r < N_HARD_ROWS; r++)
                obj_new += elastic_penalty * fabs(violation[r]);

            double delta = obj_new - obj_old;
            int accept;
            if (delta < -1e-6) {
                accept = 1;
            } else {
                double u = (double)rand() / ((double)RAND_MAX + 1.0);
                accept = (u < exp(-delta / T));
            }

            if (accept) {
                area_sparse_store(&area_sparse[a], tracts[a].tract_id,
                                  (const int *)vc->indices, vc->size, x_result_buf);
                for (int i = 0; i < area_sparse[a].size; i++)
                    p_track[area_sparse[a].household_type_indices[i]] += area_sparse[a].household_type_count[i];
                for (int r = 0; r < N_HARD_ROWS; r++)
                    area_violation[a * N_HARD_ROWS + r] = violation[r];
                if (delta < -1e-6) improved_any = 1;
            } else {
                for (int i = 0; i < area_sparse[a].size; i++) {
                    int f = area_sparse[a].household_type_indices[i];
                    p_track[f] += area_sparse[a].household_type_count[i];
                }
            }
            progress_area_done(macro_id);
        }

        sweeps_run = sweep + 1;
        T *= alpha;
        if (T < 1e-6) T = 1e-6;

        double r_l1 = residual_l1();
        if (verbose)
            log_stderr("[MCMC] sweep %d  T=%.6g  ||r||_1=%.6g\n", sweep, T, r_l1);

        if (checkpoint_out_path) {
            if (dump_checkpoint(checkpoint_out_path) == 0)
                log_stderr("[checkpoint] dumped after sweep %d -> '%s'\n", sweep, checkpoint_out_path);
        }

        if (r_l1 < epsilon) {
            if (verbose) log_stderr("[MCMC] stopping: ||r||_1 < epsilon\n");
            break;
        }
        if (!improved_any) {
            if (verbose) log_stderr("[MCMC] stopping: no improving moves this sweep\n");
            break;
        }
        if (sweep + 1 >= max_sweeps) {
            if (verbose) log_stderr("[MCMC] stopping: max_sweeps reached\n");
            break;
        }
    }

    if (out_n_sweeps) *out_n_sweeps = sweeps_run;
}

/* ---- checkpoint save (dump only -- no load/resume, see file header) ----
 * Covers ladder_areas ONLY, same as prototype_siesta.c's dump_checkpoint:
 * trivial_single/trivial_singles_only tracts and the extra-config registry
 * never need persisting (the forced pass is a pure, deterministic function
 * of the input CSVs, no rand() calls anywhere in it). File format -- one
 * line per ladder area, in ladder_areas[] order:
 *   <tract_id> <feasible:0|1> <n_pairs> <motif_array_pos_1> <count_1> ...
 * Atomic write (tmp file + rename) so a crash mid-dump can never leave a
 * half-written file mistaken for a valid checkpoint. */
static int dump_checkpoint(const char *path)
{
    char tmp_path[600];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    FILE *f = fopen(tmp_path, "w");
    if (!f) {
        fprintf(stderr, "Failed to open checkpoint tmp path '%s' for writing\n", tmp_path);
        return 1;
    }
    for (int k = 0; k < n_ladder_areas; k++) {
        int a = ladder_areas[k];
        int feasible = area_feasible[a];
        int n_pairs  = feasible ? area_sparse[a].size : 0;
        fprintf(f, "%s %d %d", tracts[a].tract_id, feasible, n_pairs);
        for (int i = 0; i < n_pairs; i++)
            fprintf(f, " %d %d", area_sparse[a].household_type_indices[i],
                   area_sparse[a].household_type_count[i]);
        fprintf(f, "\n");
    }
    if (fclose(f) != 0) {
        fprintf(stderr, "Failed to finish writing checkpoint tmp path '%s'\n", tmp_path);
        return 1;
    }
    if (rename(tmp_path, path) != 0) {
        fprintf(stderr, "Failed to rename checkpoint '%s' -> '%s'\n", tmp_path, path);
        return 1;
    }
    return 0;
}

/* ==================================================================== */
/* ---- PMD-004 §3: JSON output, matching checkpoint.json's shape exactly --
 * no family_type field anywhere (Non-goals). ---- */

static void json_write_string(FILE *out, const char *s)
{
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"':  fputs("\\\"", out); break;
            case '\\': fputs("\\\\", out); break;
            case '\n': fputs("\\n",  out); break;
            case '\t': fputs("\\t",  out); break;
            default:
                if (*p < 0x20) fprintf(out, "\\u%04x", *p);
                else fputc(*p, out);
        }
    }
    fputc('"', out);
}

static void json_now_iso8601(char *buf, size_t bufsz)
{
    time_t now = time(NULL);
    struct tm *t = gmtime(&now);
    strftime(buf, bufsz, "%Y-%m-%dT%H:%M:%SZ", t);
}

/* Metadata keys are exactly path_to_household_configuration/
 * path_to_census_tract_data/n_iterations_completed/created_at/extra_configs
 * -- no agent_types/objective_mode/seed. Per-tract keys are exactly
 * macroregional_ID/status/sparse_vector -- no household_validity_id, no
 * violation, no family_type. sparse_vector keys are motifs[f].idx
 * (catalog/extra idx), never the array position f itself. Tracts with an
 * excluded status never appear in "data" at all. Same shape as
 * prototype_siesta.c's write_json_output, unchanged. */
static void write_json_output(FILE *out, int n_iterations_completed,
                              const char *config_path, const char *census_path)
{
    char now[32];
    json_now_iso8601(now, sizeof(now));

    fprintf(out, "{\n  \"metadata\": {\n    \"path_to_household_configuration\": ");
    json_write_string(out, config_path);
    fprintf(out, ",\n    \"path_to_census_tract_data\": ");
    json_write_string(out, census_path);
    fprintf(out, ",\n    \"n_iterations_completed\": %d", n_iterations_completed);
    fprintf(out, ",\n    \"created_at\": ");
    json_write_string(out, now);
    fprintf(out, ",\n    \"extra_configs\": {");
    int first_extra = 1;
    for (int f = 0; f < n_motifs; f++) {
        if (!motifs[f].is_extra) continue;
        char idxbuf[16];
        snprintf(idxbuf, sizeof(idxbuf), "%d", motifs[f].idx);
        fprintf(out, first_extra ? "\n      " : ",\n      ");
        json_write_string(out, idxbuf);
        fprintf(out, ": ");
        json_write_string(out, motifs[f].household_conf);
        first_extra = 0;
    }
    fprintf(out, first_extra ? "}\n" : "\n    }\n");
    fprintf(out, "  },\n  \"data\": {\n");

    int n_included = 0;
    for (int r = 0; r < n_areas; r++)
        if (!status_excluded((TractStatus)tract_status[r])) n_included++;

    int printed = 0;
    for (int r = 0; r < n_areas; r++) {
        TractStatus st = (TractStatus)tract_status[r];
        if (status_excluded(st)) continue;

        fprintf(out, "    ");
        json_write_string(out, tracts[r].tract_id);
        fprintf(out, ": {\n      \"macroregional_ID\": %d", tracts[r].macroregional_id);
        fprintf(out, ",\n      \"status\": ");
        json_write_string(out, status_names[st]);
        fprintf(out, ",\n      \"sparse_vector\": {");

        int first = 1;
        for (int i = 0; i < area_sparse[r].size; i++) {
            int f   = area_sparse[r].household_type_indices[i];
            int cnt = area_sparse[r].household_type_count[i];
            char idxbuf[16];
            snprintf(idxbuf, sizeof(idxbuf), "%d", motifs[f].idx);
            fprintf(out, first ? "\n        " : ",\n        ");
            json_write_string(out, idxbuf);
            fprintf(out, ": %d", cnt);
            first = 0;
        }
        fprintf(out, first ? "}\n" : "\n      }\n");

        printed++;
        fprintf(out, "    }%s\n", (printed == n_included) ? "" : ",");
    }

    fprintf(out, "  }\n}\n");
}

/* ==================================================================== */
/* ---- output: plain per-tract summary ----
 * Always printed to stdout, unchanged since PMD-003: prints per-tract status
 * and its motif allocation, whether that allocation came from PMD-003's
 * forced pass (trivial_single/trivial_singles_only) or PMD-004's Phase 1/
 * Phase 2 ladder solve (valid/population_over/population_under) -- both
 * write into the same area_sparse[]/motifs[] currency, so this function
 * needed no changes at all when PMD-004 landed. A ladder area that ended up
 * infeasible (logged as a warning by phase1/phase2) still prints its status
 * with zero motif pairs, same as an unsolved area would. */
static void print_summary(FILE *out)
{
    for (int r = 0; r < n_areas; r++) {
        TractStatus st = (TractStatus)tract_status[r];
        if (status_excluded(st)) {
            fprintf(out, "%s excluded(%s)\n", tracts[r].tract_id, status_names[st]);
            continue;
        }
        fprintf(out, "%s %s", tracts[r].tract_id, status_names[st]);
        for (int i = 0; i < area_sparse[r].size; i++) {
            int f = area_sparse[r].household_type_indices[i];
            fprintf(out, " %d:%d", motifs[f].idx, area_sparse[r].household_type_count[i]);
        }
        fprintf(out, "\n");
    }
}

/* ==================================================================== */

static void free_all(void)
{
    free(tracts);
    free(tract_status);
    free(motifs);

    free(x_result_buf);
    free(filter_idx_buf);
    free(sample_idx_buf);
    free(sample_weight_buf);
    free(domain_sample_buf);

    free(h_track);
    free(p_track);

    if (area_sparse) {
        for (int a = 0; a < n_areas; a++) {
            free(area_sparse[a].household_type_indices);
            free(area_sparse[a].household_type_count);
        }
    }
    free(area_sparse);
    free(area_feasible);
    free(area_violation);
    free(perm_buf);

    if (area_candidates) {
        for (int a = 0; a < n_areas; a++) free(area_candidates[a].indices);
    }
    free(area_candidates);
    if (macro_candidates) {
        for (int g = 0; g < n_macro_groups; g++) free(macro_candidates[g].indices);
    }
    free(macro_candidates);
    free(macro_groups);
    free(total_per_region);
    free(done_per_region);
    free(ladder_areas);

    free(res_scratch.col_cost);
    free(res_scratch.col_lower);
    free(res_scratch.col_upper);
    free(res_scratch.integrality);
    free(res_scratch.row_lower);
    free(res_scratch.row_upper);
    free(res_scratch.a_row);
    free(res_scratch.a_col);
    free(res_scratch.a_val);
    free(res_scratch.a_start);
    free(res_scratch.col_count);
    free(res_scratch.fill_pos);
    free(res_scratch.a_index);
    free(res_scratch.a_value);
    free(res_scratch.col_value);
}

/* ---- main ----
 * PMD-003's load/classify/forced-solve pass, followed by PMD-004's solve
 * ladder (Phase 1/Phase 2) and JSON output. No --progress/--resume-from
 * (see file header for why). */
int main(int argc, char **argv)
{
    unsigned seed = (unsigned)time(NULL);
    double T0 = 10.0;
    double alpha = 0.9;
    double epsilon = 0.5;
    int    max_sweeps = 50;
    int    verbose = 0;
    int    progress = 0;
    const char *json_out_path = NULL;
    double elastic_penalty = 1e4;
    int    sample_cap = 2 * N_HARD_ROWS;
    int    max_patience = 5;
    const char *config_path = HH_CONFIG_PATH;
    const char *census_path = CENSUS_PATH;
    const char *checkpoint_out_path  = NULL;
    int         checkpoint_every_areas = 20000;
    int         phase1_dummy_objective = 0;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "--verbose")  == 0) verbose  = 1;
        else if (strcmp(argv[i], "--progress") == 0) progress = 1;
        else if (strcmp(argv[i], "--seed")            == 0 && i + 1 < argc) seed            = (unsigned)atoi(argv[++i]);
        else if (strcmp(argv[i], "--t0")              == 0 && i + 1 < argc) T0              = atof(argv[++i]);
        else if (strcmp(argv[i], "--alpha")           == 0 && i + 1 < argc) alpha           = atof(argv[++i]);
        else if (strcmp(argv[i], "--epsilon")         == 0 && i + 1 < argc) epsilon         = atof(argv[++i]);
        else if (strcmp(argv[i], "--max-sweeps")      == 0 && i + 1 < argc) max_sweeps      = atoi(argv[++i]);
        else if (strcmp(argv[i], "--json-out")        == 0 && i + 1 < argc) json_out_path   = argv[++i];
        else if (strcmp(argv[i], "--sample-cap")      == 0 && i + 1 < argc) sample_cap      = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-patience")    == 0 && i + 1 < argc) max_patience    = atoi(argv[++i]);
        else if (strcmp(argv[i], "--elastic-penalty") == 0 && i + 1 < argc) elastic_penalty = atof(argv[++i]);
        else if (strcmp(argv[i], "--config-path")     == 0 && i + 1 < argc) config_path     = argv[++i];
        else if (strcmp(argv[i], "--census-path")     == 0 && i + 1 < argc) census_path     = argv[++i];
        else if (strcmp(argv[i], "--checkpoint-out")  == 0 && i + 1 < argc) checkpoint_out_path    = argv[++i];
        else if (strcmp(argv[i], "--checkpoint-every") == 0 && i + 1 < argc) checkpoint_every_areas = atoi(argv[++i]);
        else if (strcmp(argv[i], "--highs-time-limit") == 0 && i + 1 < argc) g_highs_time_limit     = atof(argv[++i]);
        else if (strcmp(argv[i], "--phase1-dummy-objective") == 0) phase1_dummy_objective = 1;
        else if (strcmp(argv[i], "--mip-rel-gap")       == 0 && i + 1 < argc) g_mip_rel_gap   = atof(argv[++i]);
        else if (strcmp(argv[i], "--timeout-to-elastic") == 0) g_timeout_to_elastic = 1;
        else {
            fprintf(stderr,
                   "Unknown or malformed argument: %s\n"
                   "Usage: %s [--verbose] [--progress] [--seed N] [--t0 N] [--alpha N] "
                   "[--epsilon N] [--max-sweeps N] [--json-out PATH] [--elastic-penalty N] "
                   "[--sample-cap N] [--max-patience N] [--config-path PATH] [--census-path PATH] "
                   "[--checkpoint-out PATH] [--checkpoint-every N] [--highs-time-limit SECONDS] "
                   "[--phase1-dummy-objective] [--mip-rel-gap N] [--timeout-to-elastic]\n",
                   argv[i], argv[0]);
            return 1;
        }
    }

    fprintf(stderr, "Loading household config catalog from '%s'...\n", config_path);
    if (load_catalog(config_path) != 0) return 1;
    fprintf(stderr, "  -> %d catalog rows\n", n_catalog);

    fprintf(stderr, "Loading census tracts from '%s'...\n", census_path);
    if (load_tracts(census_path) != 0) { free(catalog); return 1; }
    fprintf(stderr, "  -> %d census tracts\n", n_areas);

    /* PMD-003 §5: forced pass, before anything sized off n_motifs is
     * allocated (see get_or_create_conf_pos's own comment). */
    tract_status  = (int *)calloc((size_t)n_areas, sizeof(int));
    area_sparse   = (AreaSparse *)calloc((size_t)n_areas, sizeof(AreaSparse));
    area_feasible = (int *)calloc((size_t)n_areas, sizeof(int));
    extras_cap = n_areas;
    extras = (ExtraEntry *)calloc((size_t)(extras_cap > 0 ? extras_cap : 1), sizeof(ExtraEntry));
    if (!tract_status || !area_sparse || !area_feasible || !extras) {
        fprintf(stderr, "Out of memory allocating per-tract state\n");
        return 1;
    }

    if (progress) {
        pbar = sbars_init(1, stderr);
        sbars_config(pbar, 0, n_areas, 40);
        fprintf(stderr, "Progress: bar 0 = tract classification / forced-solve pass\n");
        sbars_start(pbar);
    }

    int status_tally[8] = {0};
    for (int t = 0; t < n_areas; t++) {
        TractStatus st = classify_tract(t);
        tract_status[t] = (int)st;
        status_tally[st]++;
        if (status_excluded(st)) {
            fprintf(stderr, "Tract '%s' excluded: %s\n", tracts[t].tract_id, status_names[st]);
        } else if (status_trivial(st)) {
            if (st == STATUS_TRIVIAL_SINGLE) solve_trivial_single(t);
            else                             solve_trivial_singles_only(t);
            area_feasible[t] = 1;
        }
        /* valid/population_over/population_under: left for phase1/phase2. */
        if (pbar) sbars_step(pbar, 0, 1);
    }

    if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }

    fprintf(stderr, "Status tally:");
    for (int s = 0; s < 8; s++)
        if (status_tally[s]) fprintf(stderr, " %s=%d", status_names[s], status_tally[s]);
    fprintf(stderr, "\n");

    finalize_motifs();
    free(catalog); catalog = NULL;
    free(extras);  extras  = NULL;
    fprintf(stderr, "  -> %d motifs (%d catalog + %d extra)\n", n_motifs, n_catalog, n_extras);

    /* PMD-004 §1: h_track/p_track, macro groups, ladder areas, scratch
     * buffers -- all load-time-only, per CLAUDE.md's dynamic-memory policy. */
    h_track = (double *)calloc((size_t)n_motifs, sizeof(double));
    p_track = (double *)calloc((size_t)n_motifs, sizeof(double));
    if (!h_track || !p_track) { fprintf(stderr, "Out of memory allocating h_track/p_track\n"); free_all(); return 1; }
    compute_h_track();
    seed_p_track_from_trivial();

    if (build_macro_groups() != 0) { free_all(); return 1; }
    total_per_region = (int *)calloc((size_t)n_macro_groups, sizeof(int));
    done_per_region  = (int *)calloc((size_t)n_macro_groups, sizeof(int));

    ladder_areas = (int *)calloc((size_t)(n_areas > 0 ? n_areas : 1), sizeof(int));
    n_ladder_areas = 0;
    for (int t = 0; t < n_areas; t++)
        if (status_ladder((TractStatus)tract_status[t])) ladder_areas[n_ladder_areas++] = t;
    for (int k = 0; k < n_ladder_areas; k++) {
        int g = find_macro_group(tracts[ladder_areas[k]].macroregional_id);
        if (g >= 0) total_per_region[g]++;
    }

    x_result_buf      = (int *)calloc((size_t)n_motifs, sizeof(int));
    filter_idx_buf     = (int *)calloc((size_t)n_motifs, sizeof(int));
    sample_idx_buf     = (int *)calloc((size_t)n_motifs, sizeof(int));
    sample_weight_buf  = (double *)calloc((size_t)n_motifs, sizeof(double));
    domain_sample_buf  = (int *)calloc((size_t)n_motifs, sizeof(int));
    area_violation      = (double *)calloc((size_t)n_areas * (size_t)N_HARD_ROWS, sizeof(double));
    perm_buf            = (int *)calloc((size_t)(n_ladder_areas > 0 ? n_ladder_areas : 1), sizeof(int));

    if (!x_result_buf || !filter_idx_buf || !sample_idx_buf || !sample_weight_buf ||
        !domain_sample_buf || !area_violation || !perm_buf) {
        fprintf(stderr, "Out of memory allocating ladder scratch buffers\n");
        free_all();
        return 1;
    }

    if (build_all_candidates() != 0) { free_all(); return 1; }

    size_t res_ncol    = 2 * (size_t)n_motifs + 2 * (size_t)N_HARD_ROWS;
    size_t res_nrow    = (size_t)N_HARD_ROWS + 2 * (size_t)n_motifs;
    size_t res_nnz_cap = (size_t)n_motifs * (size_t)(N_HARD_ROWS + 4) + 2 * (size_t)N_HARD_ROWS;

    res_scratch.col_cost    = (double *)calloc(res_ncol, sizeof(double));
    res_scratch.col_lower   = (double *)calloc(res_ncol, sizeof(double));
    res_scratch.col_upper   = (double *)calloc(res_ncol, sizeof(double));
    res_scratch.integrality = (int *)calloc(res_ncol, sizeof(int));
    res_scratch.row_lower   = (double *)calloc(res_nrow, sizeof(double));
    res_scratch.row_upper   = (double *)calloc(res_nrow, sizeof(double));
    res_scratch.a_row       = (int *)calloc(res_nnz_cap, sizeof(int));
    res_scratch.a_col       = (int *)calloc(res_nnz_cap, sizeof(int));
    res_scratch.a_val       = (double *)calloc(res_nnz_cap, sizeof(double));
    res_scratch.a_start     = (int *)calloc(res_ncol + 1, sizeof(int));
    res_scratch.col_count   = (int *)calloc(res_ncol, sizeof(int));
    res_scratch.fill_pos    = (int *)calloc(res_ncol, sizeof(int));
    res_scratch.a_index     = (int *)calloc(res_nnz_cap, sizeof(int));
    res_scratch.a_value     = (double *)calloc(res_nnz_cap, sizeof(double));
    res_scratch.col_value   = (double *)calloc(res_ncol, sizeof(double));

    if (!res_scratch.col_cost || !res_scratch.col_lower || !res_scratch.col_upper ||
        !res_scratch.integrality || !res_scratch.row_lower || !res_scratch.row_upper ||
        !res_scratch.a_row || !res_scratch.a_col || !res_scratch.a_val ||
        !res_scratch.a_start || !res_scratch.col_count || !res_scratch.fill_pos ||
        !res_scratch.a_index || !res_scratch.a_value || !res_scratch.col_value) {
        fprintf(stderr, "Out of memory allocating HiGHS scratch buffers\n");
        free_all();
        return 1;
    }

    if (verbose)
        log_stderr("[MCMC] seed=%u T0=%.4g alpha=%.4g epsilon=%.4g max_sweeps=%d "
                  "elastic_penalty=%.4g sample_cap=%d max_patience=%d n_areas=%d n_ladder_areas=%d "
                  "n_motifs=%d n_extras=%d phase1_dummy_objective=%d highs_time_limit=%.4g "
                  "mip_rel_gap=%.4g timeout_to_elastic=%d\n",
                  seed, T0, alpha, epsilon, max_sweeps, elastic_penalty, sample_cap, max_patience,
                  n_areas, n_ladder_areas, n_motifs, n_motifs - n_catalog,
                  phase1_dummy_objective, g_highs_time_limit, g_mip_rel_gap, g_timeout_to_elastic);

    srand(seed);

    if (progress) {
        pbar = sbars_init(2, stderr);
        sbars_config(pbar, 0, n_ladder_areas, 40);
        sbars_config(pbar, 1, n_macro_groups, 40);
        fprintf(stderr, "Progress: bar 0 = ladder areas, bar 1 = macroregions\n");
        sbars_start(pbar);
    }

    phase1(elastic_penalty, sample_cap, max_patience, phase1_dummy_objective,
          checkpoint_out_path, checkpoint_every_areas);
    if (verbose) log_stderr("[MCMC] after Phase 1: ||r||_1=%.6g\n", residual_l1());

    int sweeps_run = 0;
    phase2(T0, alpha, epsilon, max_sweeps, verbose, elastic_penalty, sample_cap, max_patience,
          checkpoint_out_path, &sweeps_run);

    if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }

    print_summary(stdout);

    if (json_out_path) {
        FILE *jf = fopen(json_out_path, "w");
        if (!jf) {
            fprintf(stderr, "Failed to open --json-out path '%s'\n", json_out_path);
        } else {
            write_json_output(jf, sweeps_run, config_path, census_path);
            fclose(jf);
        }
    }

    free_all();
    return 0;
}
