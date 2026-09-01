/* prototype_siesta.c — Siesta-scale (32 agents x 6 dwelling sizes) schema,
 * status classification, forced solutions, tier/sweep solve, Siesta-shaped
 * JSON output.
 *
 * PM-PROTO-003-A: N_AGENTS=32/N_DWELLINGS=6 schema (agent_names/dwell_names/
 * SIZE_MIN/SIZE_MAX), the census-tract status classifier (_assign_status,
 * collect_census_data.py), the two trivial forced solves
 * (solve_trivial_single_household/solve_trivial_all_size1,
 * generate_households_lp_mcmc.py), and the extra-config registry
 * (ExtraConfigRegistry) sequenced so the final motifs[] allocation happens
 * only after the forced pass has determined its size.
 *
 * PM-PROTO-003-B: the three-tier solve ladder + phase1/phase2, ported from
 * solver.c (PM-PROTO-002-J) and generalized to this schema; status-
 * conditioned one-sided dwelling-row bounds for population_over/
 * population_under (_solve_lp_attempt); a JSON writer matching
 * checkpoint.json's shape exactly (metadata/data keys, idx-keyed
 * sparse_vector, no invented status/violation vocabulary).
 *
 * Deliberate departures from solver.c, each noted at its point of use:
 *   - h_track is read directly from the catalog's weighted_count column
 *     (household_config_siesta.csv actually carries H per motif, unlike
 *     marginals.csv, which only had `prob` and forced solver.c to derive
 *     H_v from spatial_data's dwelling sums) -- no compute_h_track dance.
 *   - p_track is seeded, before Phase 1 ever runs, with every trivial
 *     tract's already-forced allocation (against catalog motifs only --
 *     extras never touch h_track/p_track). Trivial tracts draw from the
 *     same national household-type pool the ladder tracts compete over, so
 *     leaving p_track at zero for them would let the ladder double-book
 *     capacity trivial tracts already consumed.
 *   - Extra-config motifs (the "monastery" case) are flagged is_extra and
 *     excluded from every candidate-domain builder -- the real
 *     ExtraConfigRegistry is a side table, never merged into macro_data/
 *     hh_df, so an extra must never be selectable by the LP for some
 *     unrelated tract just because its agent composition happens to fit.
 *   - build_candidate_subset's "target-is-zero excludes the motif" dwelling
 *     check is skipped for population_over specifically: its dwelling rows
 *     have no upper bound (PM-PROTO-003-A §6), so a zero declared count in
 *     one size bucket does not forbid the LP from using that bucket --
 *     unlike population_under (still a real ceiling of zero) or valid
 *     (equality). Without this the ladder's Tier 1/2 domain would be
 *     needlessly hopeless for over-population tracts and every one would
 *     fall straight to Tier 3, silently defeating §6's whole point.
 *   - --legacy, --checkpoint-out/--resume-from have no analogue here (out
 *     of scope per PM-PROTO-003-B §4 for checkpointing; --legacy's plain
 *     -log(prob) objective was never asked for by either brief). A TODO
 *     marks where checkpoint save/resume would go.
 *
 * Execution note (both briefs): build-verified and hand-traced against the
 * PM-PROTO-003-A fixtures, not run -- the user runs prototype_siesta
 * themselves, with --verbose/--progress, to check performance.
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

/* ---- PM-PROTO-003-A §1: dimension constants ---- */
#define MAX_ID        64    /* census_tract_ID buffer */
#define MAX_CONF    2048    /* canonicalized household_conf buffer */
#define MAX_TOKENS   512    /* canonicalize_conf's token-count ceiling */
#define N_AGENTS      32    /* 16 five-year ISTAT age classes x {M, F} */
#define N_DWELLINGS    6    /* household sizes: 1, 2, 3, 4, 5, 6+ */
#define N_HARD_ROWS (N_AGENTS + N_DWELLINGS)

static const char *agent_names[N_AGENTS] = {
    /* M01..M16 -- istat_age_class_integer_ranges (settings.py): 1=0-4 .. 16=75+ */
    "M01" /* 0-4   */, "M02" /* 5-9   */, "M03" /* 10-14 */, "M04" /* 15-19 */,
    "M05" /* 20-24 */, "M06" /* 25-29 */, "M07" /* 30-34 */, "M08" /* 35-39 */,
    "M09" /* 40-44 */, "M10" /* 45-49 */, "M11" /* 50-54 */, "M12" /* 55-59 */,
    "M13" /* 60-64 */, "M14" /* 65-69 */, "M15" /* 70-74 */, "M16" /* 75+   */,
    /* F01..F16 -- same age ranges, female */
    "F01" /* 0-4   */, "F02" /* 5-9   */, "F03" /* 10-14 */, "F04" /* 15-19 */,
    "F05" /* 20-24 */, "F06" /* 25-29 */, "F07" /* 30-34 */, "F08" /* 35-39 */,
    "F09" /* 40-44 */, "F10" /* 45-49 */, "F11" /* 50-54 */, "F12" /* 55-59 */,
    "F13" /* 60-64 */, "F14" /* 65-69 */, "F15" /* 70-74 */, "F16" /* 75+   */,
};

static const char *dwell_names[N_DWELLINGS] = {"1", "2", "3", "4", "5", "6+"};

/* standard_size_label_to_ranges (settings.py) -- note the "6+" bucket is
 * capped at 8, not unbounded, which is exactly what makes population_over/
 * population_under well-defined (PM-PROTO-003-A §1/§3). */
static const int DWELL_SIZE_MIN[N_DWELLINGS] = {1, 2, 3, 4, 5, 6};
static const int DWELL_SIZE_MAX[N_DWELLINGS] = {1, 2, 3, 4, 5, 8}; /* named to avoid
    colliding with <stdint.h>'s SIZE_MAX macro */

#define HH_CONFIG_PATH "prototypes/data/household_config_siesta.csv"
#define CENSUS_PATH    "prototypes/data/census_tracts_siesta.csv"

/* ---- PM-PROTO-003-A §3: status classification ----
 * Priority order below is load-bearing -- collect_census_data.py::_assign_status
 * transcribed exactly, first matching condition wins. */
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
 * output (PM-PROTO-003-A §3). */
static int status_excluded(TractStatus s)
{
    return s == STATUS_FICTITIOUS || s == STATUS_NO_DWELLINGS || s == STATUS_INVALID_VALUES;
}
/* trivial_single/trivial_singles_only are fully solved by the forced pass
 * (PM-PROTO-003-A §4) and must never enter the ladder (PM-PROTO-003-B §1). */
static int status_trivial(TractStatus s)
{
    return s == STATUS_TRIVIAL_SINGLE || s == STATUS_TRIVIAL_SINGLES_ONLY;
}
/* valid/population_over/population_under -- PM-PROTO-003-B's MCMC_STATUSES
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
 * Parsed straight off household_config_siesta.csv, household_conf already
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

/* ---- PM-PROTO-003-A §5: extra-config registry ----
 * Bounded by n_areas (at most one net-new composition per trivial_single
 * tract -- trivial_singles_only is expected, per the brief, to always hit
 * an existing catalog single-agent row in practice; the fixture is built so
 * that's true here too). Purely a pre-pass scratch structure: read by
 * get_or_create_conf_pos while catalog[]/tracts[] are the only things that
 * exist yet, folded into motifs[] by finalize_motifs, then freed -- nothing
 * downstream of finalize_motifs reads extras[] again (the JSON writer's
 * extra_configs section reads motifs[].is_extra instead, see §3). */
typedef struct {
    int  idx;
    char conf[MAX_CONF];
} ExtraEntry;

static ExtraEntry *extras     = NULL;
static int         n_extras   = 0;
static int         extras_cap = 0; /* == n_areas */

/* ---- motif catalogue (final, load-time-allocated once n_extras is known) ----
 * PM-PROTO-003-A §5: catalog rows occupy positions [0, n_catalog) in exactly
 * catalog[]'s load order, extras occupy [n_catalog, n_motifs) in exactly
 * extras[]'s mint order -- get_or_create_conf_pos relies on this to hand out
 * final array positions during the forced pass, before motifs[] itself
 * exists (see that function's own comment). */
typedef struct {
    int    idx;                 /* the real catalog/extra idx -- the ONLY thing
                                    the JSON writer ever emits as a sparse_vector
                                    key (PM-PROTO-003-B §3); never the array
                                    position this struct lives at. */
    int    macroregional_id;    /* -1 for extras -- see is_extra below */
    char   household_conf[MAX_CONF];
    int    size_index;
    int    n_tokens;
    double weighted_count;      /* h_track's raw ingredient -- see file header */
    double prob;                /* carried through, unused by the residual
                                    ladder (same as solver.c's --legacy-only prob) */
    int    agents[N_AGENTS];
    int    is_extra;            /* PM-PROTO-003-A §5 -- minted by the trivial
                                    pass. Never a candidate: build_candidate_subset/
                                    build_macro_only_candidates both skip is_extra
                                    motifs outright (see file header). */
} Motif;

static Motif *motifs   = NULL;
static int    n_motifs = 0;

/* ---- load-time scratch, sized to n_motifs once known (no allocation inside
 * solve_subset_residual/solve_area_residual/phase1/phase2 -- CLAUDE.md's
 * dynamic-memory policy) ---- */
static int    *x_result_buf     = NULL;
static int    *filter_idx_buf   = NULL;
static int    *sample_idx_buf   = NULL;
static double *sample_weight_buf = NULL;
static int    *domain_sample_buf = NULL;

static double *h_track = NULL; /* size n_motifs -- see file header */
static double *p_track = NULL; /* size n_motifs */

/* ---- sparse per-area allocation storage (PM-PROTO-002-G's design, carried
 * over unchanged) -- household_type_indices holds motif ARRAY POSITIONS,
 * exactly like solver.c, for BOTH trivial-forced and ladder-solved areas.
 * This is deliberate: it's what keeps p_track/h_track bookkeeping (indexed
 * by array position) identical for every area regardless of how it was
 * solved, and what lets get_or_create_conf_pos hand out positions before
 * motifs[] exists (see that function). idx translation for output happens
 * exactly once, at print time (motifs[f].idx), never anywhere else. */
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
/* per-area signed violation (allocated - target) on each of the N_HARD_ROWS
 * hard rows -- ladder tracts only, all-zero (calloc) for trivial tracts,
 * which never touch this. Needed for Phase 2's Metropolis objective; NOT
 * surfaced in the JSON output (PM-PROTO-003-B §3 drops solver.c's invented
 * "violation"/"elastic" vocabulary entirely). */
static double *area_violation = NULL; /* size n_areas*N_HARD_ROWS */
static int    *perm_buf       = NULL; /* size n_ladder_areas, Fisher-Yates scratch */

/* ---- macroregion grouping (this schema's analogue of solver.c's
 * household_validity_id dedup -- an int key here, not a string) ---- */
typedef struct { int id; } MacroGroup;

static MacroGroup *macro_groups   = NULL; /* size n_motifs upper bound */
static int          n_macro_groups = 0;
static int         *total_per_region = NULL; /* size n_macro_groups */
static int         *done_per_region  = NULL; /* size n_macro_groups, reset per pass */

static SknBarSet *pbar = NULL;

/* Debugging probe (user-requested investigation of HiGHS occasionally
 * hanging on the full-Italy run): 0.0 disables it, matching HiGHS's own
 * "no time limit" default -- set once from --highs-time-limit in main(),
 * read by every solve_subset_residual call. A run-wide knob like this is
 * the one case in this file where a global beats threading a parameter
 * through phase1/phase2/solve_area_residual/solve_subset_residual just to
 * carry a debug toggle -- same precedent as pbar above. */
static double g_highs_time_limit = 0.0;

/* mip_rel_gap: HiGHS's own default (1e-4 = 0.01%) proved too tight in
 * practice -- probed real solves that were already at 0.14%-0.23% gap
 * (still tighter than what most callers would ever notice) kept grinding
 * toward proof rather than accepting a solution that's already excellent.
 * Applied unconditionally, both phases, all tiers: Phase 2's Metropolis
 * accept/reject step is computed externally from h_track/p_track, not
 * from HiGHS's own proof of optimality, so it was never relying on a tight
 * gap either -- 0.01 (1%) is comfortably looser than the near-converged
 * cases we saw stall, while nowhere near loose enough to accept a
 * genuinely-hard instance's early, far-from-optimal incumbent (one probed
 * case was still at 38.87% after ~5000 B&B nodes; 1% wouldn't touch that,
 * the time-limit-with-feasible-incumbent policy below is what handles it). */
static double g_mip_rel_gap = 0.01;

/* --presolve-off (user-requested, prototype_siesta_v2's spike found presolve
 * -- not simplex reoptimization or B&B search -- dominates per-solve wall-
 * clock at this scale: on a 20-tract sample, disabling it cut total time
 * ~4x with mip_node_count staying <=1 throughout, meaning presolve's own
 * cost (bound-propagation/probing, re-run from scratch on every single
 * Highs_run call) rather than solving itself is where the time goes. Off by
 * default -- this only changes behavior when explicitly requested, exactly
 * like every other tuning flag in this file. */
static int g_presolve_off = 0;

/* --timeout-to-elastic (user-requested, temporary "make sure the run
 * finishes" measure): when a NON-elastic solve (Tier 1 or 2) times out with
 * NO feasible solution at all -- the one case that still halts the whole
 * run via probe_dump_and_exit -- skip the normal patience/tier-escalation
 * path and jump this area straight to Tier 3/elastic instead, which always
 * succeeds. Applied uniformly to both Phase 1 and Phase 2 (both go through
 * solve_area_residual/solve_subset_residual), not just Phase 1, since
 * leaving Phase 2 on the old halt-on-timeout behavior would defeat the
 * stated goal of the run actually reaching the end. Does NOT change
 * anything about a timeout that's already at Tier 3 (elastic) -- if even
 * the elastic fallback times out with nothing, that's still the genuinely
 * alarming case and still halts. */
static int g_timeout_to_elastic = 0;

/* ---- PM-PROTO-003-B §1: candidate domains, ladder-only ----
 * area_candidates is sized n_areas but only ever populated for entries
 * with status_ladder(tract_status[t]) true -- trivial/excluded tracts'
 * slots stay {0,NULL}, and are never read (ladder_areas[] is the only
 * thing that ever indexes into it). */
typedef struct {
    int32_t  size;
    int32_t *indices;
} AreaCandidates;

static AreaCandidates *area_candidates  = NULL; /* size n_areas */
static AreaCandidates *macro_candidates = NULL; /* size n_macro_groups */

static int *ladder_areas   = NULL; /* size n_areas upper bound -- tract indices
                                       with status_ladder true */
static int  n_ladder_areas = 0;

/* ---- PM-PROTO-002-C-equivalent residual-objective HiGHS scratch (2*n_motifs
 * columns: x_c integer + t_c continuous per candidate, plus 2*N_HARD_ROWS
 * always-present slack columns; N_HARD_ROWS + 2*n_motifs rows) ---- */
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

/* Number of comma-separated tokens in a household_conf string (same
 * derivation used throughout citypop for size_label). */
static int count_tokens(const char *conf)
{
    int n = 0;
    const char *p = conf;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        n++;
        while (*p && *p != ',') p++;
    }
    return n;
}

/* PM-PROTO-003-A §2: canonicalizes a comma-joined household composition
 * string by parsing it into tokens and re-sorting them lexicographically --
 * matching Python's sorted(agents) ('F' < 'M' in ASCII, so this always sorts
 * all-female-then-male, ascending within each). Applied uniformly to
 * catalog rows (load_catalog) AND forced-solve-generated composition
 * strings (solve_trivial_single) via this single shared function, so
 * composition equality reduces to a plain string compare everywhere
 * downstream (get_or_create_conf_pos's catalog/extras lookup in particular)
 * -- exactly what the brief asks for. */
static void canonicalize_conf(const char *raw, char *out, size_t outsz)
{
    char buf[MAX_CONF];
    strncpy(buf, raw, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    static char *toks[MAX_TOKENS];
    int n = 0;
    char *p = buf;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        if (n >= MAX_TOKENS) {
            fprintf(stderr, "FATAL: canonicalize_conf: too many tokens in '%s' (max %d)\n",
                    raw, MAX_TOKENS);
            exit(1);
        }
        toks[n++] = p;
        while (*p && *p != ',' && *p != ' ') p++;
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
        if (i > 0) out[used++] = ',';
        memcpy(out + used, toks[i], len);
        used += len;
        out[used] = '\0';
    }
}

/* Maps "M01".."M16","F01".."F16" to 0..31 (agent_names' own order). */
static int agent_token_index(const char *tok)
{
    if ((tok[0] != 'M' && tok[0] != 'F') ||
        !isdigit((unsigned char)tok[1]) || !isdigit((unsigned char)tok[2]))
        return -1;
    int num = (tok[1] - '0') * 10 + (tok[2] - '0');
    if (num < 1 || num > 16) return -1;
    return (tok[0] == 'F' ? 16 : 0) + (num - 1);
}

/* Parses a (canonicalized or raw -- token order doesn't matter for counting)
 * comma-joined composition string into per-agent-type counts. */
static void parse_agents(const char *conf, int agents[N_AGENTS])
{
    for (int a = 0; a < N_AGENTS; a++) agents[a] = 0;
    const char *p = conf;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char tok[8];
        int  ti = 0;
        while (*p && *p != ',' && ti < 7) tok[ti++] = *p++;
        tok[ti] = '\0';
        int idx = agent_token_index(tok);
        if (idx >= 0) agents[idx]++;
        while (*p && *p != ',') p++;
    }
}

static int parse_size_label(const char *label)
{
    if (strcmp(label, "6+") == 0) return 5;
    if (strlen(label) == 1 && label[0] >= '1' && label[0] <= '5') return label[0] - '1';
    return -1;
}

/* PM-PROTO-003-A §3: "888888\d$" or "999999\d$", anchored at the end of the
 * string -- six 8s (or six 9s) followed by exactly one more digit. Checking
 * only the trailing 7 characters correctly implements the $-anchor: any
 * earlier occurrence of the pattern wouldn't reach the end of the string,
 * so it wouldn't match the anchored regex either. */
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
/* ---- PM-PROTO-003-A §3: status classification, exact priority order ---- */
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
 * skn_csv infers a column's type from its cell contents ("most general
 * type found" -- a column becomes DF_STRING only once some cell isn't a
 * bare number), and skn_df.h's public df_load never exposes the
 * schema-override entry point skn_csv.h itself has (csv_load_schema) --
 * it always calls the type-inferring csv_load. That's fine for columns
 * that are semantically numbers, but census_tract_ID and size_label are
 * identifiers/labels that merely LOOK numeric (all-digit tract IDs; a
 * size_label subset that happens never to include "6+"), and df_get_string
 * hard-exits ("column '%s' is not string type") the moment inference
 * guesses DF_INT for one of them -- discovered by actually running the
 * tool against household_config_siesta.csv, whose size_label column has
 * no "6+" row. Fixed at the loader, not by padding the fixture with a
 * decoy "6+" row: real ISTAT census_tract_ID values are pure digits too,
 * so the same inference-guesses-INT failure mode would recur with real
 * data regardless of what this fixture contains. */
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
        /* Bare-digit column whose values genuinely fit an int (e.g.
         * size_label, when a subset never happens to include "6+") --
         * format back to the same digit string skn_csv parsed it from.
         * NOT safe for a column whose values can exceed 32-bit int range
         * (real ISTAT census_tract_ID, ~10^11-10^12) or that can have
         * leading zeros -- df_get_int's underlying storage is `int`, with
         * no overflow check on the way in, so a too-large value already
         * silently became wrong (and unpredictably so -- e.g. wrapped
         * negative) by the time it reaches this function; a leading zero
         * is lost the same way regardless of magnitude. read_raw_string_
         * column below (bypassing skn_df/skn_csv's typed pipeline
         * entirely) is the correct reader for a column like that --
         * census_tract_ID uses it, not this function. */
        for (int r = 0; r < row_count; r++)
            snprintf(out_buf[r], MAX_ID, "%d", df->data[idx].i[r]);
    } else {
        fprintf(stderr, "FATAL: column '%s' has an unexpected type for a lenient string read\n", name);
        exit(1);
    }
}

/* Advances p past one CSV field (comma-separated, optional RFC4180-style
 * double-quoting with "" for an escaped quote), copies it unquoted/
 * unescaped into out (size outsz), and returns a pointer to the start of
 * the next field. Used only by read_raw_string_column below -- not a
 * general CSV parser, just enough to correctly skip past whatever's in the
 * columns before the one that function actually wants. */
static char *csv_next_field(char *p, char *out, size_t outsz)
{
    size_t used = 0;
    if (*p == '"') {
        p++;
        while (*p) {
            if (*p == '"') {
                if (*(p + 1) == '"') { if (used + 1 < outsz) out[used++] = '"'; p += 2; continue; }
                p++;
                break;
            }
            if (used + 1 < outsz) out[used++] = *p;
            p++;
        }
        if (*p == ',') p++;
    } else {
        while (*p && *p != ',' && *p != '\n' && *p != '\r') {
            if (used + 1 < outsz) out[used++] = *p;
            p++;
        }
        if (*p == ',') p++;
    }
    out[used] = '\0';
    return p;
}

/* Reads column `name`'s cells as raw CSV text, bypassing skn_df/skn_csv's
 * typed pipeline entirely -- df_get_string_lenient's DF_INT fallback
 * (see its own comment) round-trips fine for small values (size_label) but
 * silently WRAPS, rather than loudly failing, for anything past 32-bit int
 * range: skinny-csv correctly infers "all-digit column" -> CSV_INT, but its
 * CSV_INT storage is `int` and its int conversion has no overflow check --
 * exactly what happens to real ISTAT census_tract_ID values (~10^11-10^12).
 * Since skn_df's public API has no schema override to force this column to
 * CSV_STRING instead (same gap noted in df_get_string_lenient) and no
 * wider int column type exists at all, the only way to get the untouched
 * original digit string is to re-read the file's raw bytes for this one
 * column ourselves. Re-opens `path` (already validated to parse via
 * df_load by the caller) and re-derives expected_rows independently, so a
 * row-count mismatch between this pass and df_load's is caught rather than
 * silently trusted. */
static void read_raw_string_column(const char *path, const char *col_name,
                                   char out_buf[][MAX_ID], int expected_rows)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "FATAL: cannot reopen '%s' for raw column read\n", path);
        exit(1);
    }

    char line[65536];
    if (!fgets(line, sizeof(line), f)) {
        fprintf(stderr, "FATAL: '%s' is empty\n", path);
        fclose(f);
        exit(1);
    }

    int  col_pos = -1, n = 0;
    char field[MAX_ID];
    char *p = line;
    while (*p && *p != '\n' && *p != '\r') {
        p = csv_next_field(p, field, sizeof(field));
        if (strcmp(field, col_name) == 0) col_pos = n;
        n++;
    }
    if (col_pos < 0) {
        fprintf(stderr, "FATAL: column '%s' not found in '%s' header\n", col_name, path);
        fclose(f);
        exit(1);
    }

    int row = 0;
    while (row < expected_rows && fgets(line, sizeof(line), f)) {
        char *q = line;
        int   c = 0, found = 0;
        while (*q && *q != '\n' && *q != '\r') {
            char cell[MAX_ID];
            q = csv_next_field(q, cell, sizeof(cell));
            if (c == col_pos) {
                strncpy(out_buf[row], cell, MAX_ID - 1);
                out_buf[row][MAX_ID - 1] = '\0';
                found = 1;
                break;
            }
            c++;
        }
        if (!found) {
            fprintf(stderr, "FATAL: row %d of '%s' has no column %d ('%s')\n",
                    row + 2, path, col_pos, col_name);
            fclose(f);
            exit(1);
        }
        row++;
    }
    if (row != expected_rows) {
        fprintf(stderr,
               "FATAL: '%s' raw column read got %d data rows, expected %d "
               "(row-count mismatch against df_load's own parse)\n",
               path, row, expected_rows);
        fclose(f);
        exit(1);
    }
    fclose(f);
}

static int load_catalog(const char *path)
{
    DataFrame *df = df_load(path);
    if (!df) { fprintf(stderr, "Failed to load %s\n", path); return 1; }

    DfIntCol    idx_col   = df_get_int(df, "idx");
    DfIntCol    macro_col = df_get_int(df, "macroregional_id");
    DfStrCol    conf_col  = df_get_string(df, "household_conf");
    DfDoubleCol wcnt_col  = df_get_double(df, "weighted_count");
    DfDoubleCol prob_col  = df_get_double(df, "prob_given_size_given_macroregion");

    n_catalog = idx_col.count;
    char (*label_buf)[MAX_ID] = malloc((size_t)(n_catalog > 0 ? n_catalog : 1) * sizeof(*label_buf));
    catalog = (CatalogRow *)calloc((size_t)n_catalog, sizeof(CatalogRow));
    if (!catalog || !label_buf) {
        fprintf(stderr, "Out of memory allocating %d catalog rows\n", n_catalog);
        free(label_buf);
        df_free(df);
        return 1;
    }
    df_get_string_lenient(df, "size_label", label_buf, n_catalog);

    catalog_max_idx = 0;
    for (int i = 0; i < n_catalog; i++) {
        catalog[i].idx             = idx_col.data[i];
        catalog[i].macroregional_id = macro_col.data[i];
        canonicalize_conf(conf_col.data[i], catalog[i].conf, sizeof(catalog[i].conf));
        catalog[i].size_index  = parse_size_label(label_buf[i]);
        catalog[i].n_tokens    = count_tokens(catalog[i].conf);
        catalog[i].weighted_count = wcnt_col.data[i];
        catalog[i].prob        = prob_col.data[i];
        parse_agents(catalog[i].conf, catalog[i].agents);
        if (catalog[i].idx > catalog_max_idx) catalog_max_idx = catalog[i].idx;
    }
    free(label_buf);
    df_free(df);
    return 0;
}

static int load_tracts(const char *path)
{
    DataFrame *df = df_load(path);
    if (!df) { fprintf(stderr, "Failed to load %s\n", path); return 1; }

    n_areas = df->row_count;
    char (*id_buf)[MAX_ID] = malloc((size_t)(n_areas > 0 ? n_areas : 1) * sizeof(*id_buf));
    tracts = (CensusTract *)calloc((size_t)n_areas, sizeof(CensusTract));
    if (!tracts || !id_buf) {
        fprintf(stderr, "Out of memory allocating %d census tracts\n", n_areas);
        free(id_buf);
        df_free(df);
        return 1;
    }
    read_raw_string_column(path, "census_tract_ID", id_buf, n_areas);

    DfIntCol macro_col = df_get_int(df, "macroregional_ID");
    DfIntCol agent_cols[N_AGENTS];
    for (int a = 0; a < N_AGENTS; a++) agent_cols[a] = df_get_int(df, agent_names[a]);
    DfIntCol dwell_cols[N_DWELLINGS];
    for (int s = 0; s < N_DWELLINGS; s++) dwell_cols[s] = df_get_int(df, dwell_names[s]);

    for (int r = 0; r < n_areas; r++) {
        strncpy(tracts[r].tract_id, id_buf[r], MAX_ID - 1);
        tracts[r].tract_id[MAX_ID - 1] = '\0';
        tracts[r].macroregional_id = macro_col.data[r];
        for (int a = 0; a < N_AGENTS; a++) tracts[r].agents[a] = agent_cols[a].data[r];
        for (int s = 0; s < N_DWELLINGS; s++) tracts[r].dwellings[s] = dwell_cols[s].data[r];
    }
    free(id_buf);
    df_free(df);
    return 0;
}

/* PM-PROTO-003-A §5: looks up a canonicalized composition string against
 * catalog[] first, then already-minted extras[] (dedup, so two tracts with
 * the identical forced composition get the same idx -- ExtraConfigRegistry.
 * get_or_create's semantics), minting a new one if neither has it.
 *
 * Returns a motif ARRAY POSITION valid once finalize_motifs runs -- not an
 * idx. This works because finalize_motifs is guaranteed (this file's only
 * caller of it) to copy catalog[] into positions [0,n_catalog) in exactly
 * catalog[]'s order and extras[] into [n_catalog,n_motifs) in exactly
 * extras[]'s mint order, so a catalog hit's final position is just its
 * index i in catalog[], and an extra's is n_catalog + its index in
 * extras[] -- both computable here, before motifs[] exists at all. This is
 * the mechanism that lets the forced pass (part of computing the load-time
 * size, per §5) write directly into area_sparse using the same "array
 * position" currency phase1/phase2 use later, with no second translation
 * pass needed anywhere. */
static int get_or_create_conf_pos(const char *canon_conf)
{
    for (int i = 0; i < n_catalog; i++)
        if (strcmp(catalog[i].conf, canon_conf) == 0) return i;
    for (int e = 0; e < n_extras; e++)
        if (strcmp(extras[e].conf, canon_conf) == 0) return n_catalog + e;

    if (n_extras >= extras_cap) {
        fprintf(stderr,
                "FATAL: extra-config registry exhausted (%d slots, bounded by n_areas per "
                "PM-PROTO-003-A §5) -- more distinct trivial_single/trivial_singles_only "
                "compositions were minted than the brief's stated bound allows\n", extras_cap);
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
 * -- unlike area_sparse_store's regrow path, a trivial tract's forced
 * allocation never changes again after this one write). */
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

/* PM-PROTO-003-A §4: solve_trivial_single_household ported -- the sorted,
 * comma-joined multiset of every agent in the tract (all 32 columns,
 * expanded) becomes one composition, looked up (or minted) and assigned
 * count 1. Forced regardless of whether the composition matches any
 * nominal size expectation -- that's the whole point of this status. */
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
            if (any) raw[used++] = ',';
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

/* PM-PROTO-003-A §4: solve_trivial_all_size1 ported -- every dwelling is
 * size 1, so every agent gets their own single-agent household. */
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

/* PM-PROTO-003-A §5: allocates the final motifs[] (sized catalog_row_count +
 * n_extra_minted, now fully known) and copies catalog rows then extras in,
 * in that order -- the exact ordering get_or_create_conf_pos's returned
 * positions already assume. Nothing sized off n_motifs (h_track, p_track,
 * candidate domains, HiGHS scratch) is allocated before this returns. */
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
        motifs[i].macroregional_id = -1; /* extras are never a candidate -- see file header */
        strncpy(motifs[i].household_conf, extras[e].conf, MAX_CONF - 1);
        motifs[i].household_conf[MAX_CONF - 1] = '\0';
        parse_agents(extras[e].conf, motifs[i].agents);
        motifs[i].n_tokens   = count_tokens(extras[e].conf);
        motifs[i].size_index = (motifs[i].n_tokens >= 6) ? 5 : motifs[i].n_tokens - 1;
        motifs[i].weighted_count = 0.0;
        motifs[i].prob           = 0.0;
        motifs[i].is_extra = 1;
    }
}

/* h_track read directly from the catalog's weighted_count (see file header
 * -- no H_v derivation needed, unlike solver.c). Extras get 0, harmless
 * since they never appear in any candidate domain. */
static void compute_h_track(void)
{
    for (int f = 0; f < n_motifs; f++)
        h_track[f] = motifs[f].is_extra ? 0.0 : motifs[f].weighted_count;
}

/* Seeds p_track with every trivial tract's already-forced allocation
 * (catalog motifs only -- an extra-composition entry never touches
 * p_track/h_track, both indexed only meaningfully over catalog motifs).
 * See file header for why this has to happen before Phase 1. */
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
/* ---- log_stderr / progress bars (ported near-verbatim from solver.c) ---- */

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
/* ---- PM-PROTO-003-B §1: candidate domains ----
 * See file header: population_over's dwelling rows have no upper bound
 * (PM-PROTO-003-A §6), so the usual "target bucket is 0 -> excluded" check
 * would be wrong for it -- it's skipped for that status only. */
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

/* PM-PROTO-002-J §2, ported unchanged: draws up to sample_cap distinct
 * motif indices from source_indices, weighted by max(h[i]-p[i], 0), falling
 * back to uniform weighting the moment weighted selection would stall. */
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

/* Computed once, before Phase 1 -- ladder tracts only (§1). Uses
 * filter_idx_buf as scratch (safe: runs once, sequentially, before solving
 * begins). */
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
/* ---- AreaSparse read/write (ported from solver.c, PM-PROTO-002-G) ---- */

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
/* ---- debugging probe: HiGHS time-limit trip ----
 * User-requested investigation (full-Italy run, --sample-cap 1000
 * --max-patience 1, observed hanging around ladder step 1298/401264):
 * --highs-time-limit SECONDS bounds every single HiGHS_run call; the
 * instant one comes back kHighsModelStatusTimeLimit, dump everything about
 * that specific solve -- the offending tract's raw data, which tier/attempt
 * it was, the exact candidate domain, and whatever HiGHS knows about its
 * own progress (a feasible-but-unproven-optimal incumbent vs. no solution
 * at all, MIP gap, dual bound, node count) -- then exit immediately. This
 * is a one-shot probe, not a retry/recovery mechanism: the goal is a
 * reproducible, inspectable failure case, not to paper over it. */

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

/* Never returns. Tears the progress bar down first (if any) so the dump
 * below isn't garbled by sbars' redraw logic, then prints everything
 * needed to reproduce and inspect this exact solve outside the program. */
static void probe_dump_and_exit(void *highs, const ResidualScratch *rc,
                                const int *motif_indices, int n_subset,
                                int area_idx, int tier, int elastic,
                                int dummy_objective,
                                TractStatus status,
                                const int agent_targets[N_AGENTS],
                                const int dwellings[N_DWELLINGS])
{
    if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }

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

/* ---- PM-PROTO-003-B §2: residual-distance objective, status-conditioned
 * dwelling-row bounds, optionally elastic ----
 *
 * Same abs-value-linearization + always-present-slack-pair machinery as
 * solver.c (PM-PROTO-002-C/-I), generalized to N_AGENTS=32/N_DWELLINGS=6.
 * The one real change (PM-PROTO-003-B §2): each hard row r's slack pair
 * (slack_minus_r "shortfall", slack_plus_r "excess") is no longer
 * uniformly "pinned to 0 unless elastic" -- instead each side is
 * independently either
 *   - "always free" (cost 0, unbounded, regardless of elastic): the target
 *     genuinely has no bound on that side (population_over's excess side,
 *     population_under's shortfall side, per PM-PROTO-003-A §6), or
 *   - "pinned to 0 unless elastic" (solver.c's original behavior): the
 *     target is a real bound on that side.
 * Agent rows and valid's dwelling rows have both sides pinned (exact
 * equality unless Tier 3/elastic) -- byte-identical to solver.c. */
/* dummy_objective (user-proposed): Phase 1's --phase1-dummy-objective mode
 * -- feasibility only, constant (zero) cost on every x_c. Real precedent:
 * generate_households_lp_mcmc.py's own "dummy Phase B"
 * (_solve_lp_attempt(dummy_objective=True)) is exactly this technique,
 * just used there as a late per-tract fallback rather than for the whole
 * first pass. Under a constant objective ANY feasible integer point is
 * trivially optimal (primal bound == dual bound the instant one is found),
 * which is precisely what both probe dumps showed HiGHS grinding to prove
 * anyway -- so this isn't a shortcut so much as skipping work that was
 * never buying us anything in Phase 1 (Phase 2's MCMC sweeps are what
 * actually drive areas toward the global h_track targets; Phase 1 only
 * ever needed to seed every area with SOME feasible starting point).
 *
 * n_t=0 (dummy) doesn't just zero out the t_c columns' cost -- it skips
 * building the whole t_c/abs-value-linearization apparatus (columns AND
 * its two rows per candidate) entirely, since nothing minimizes it under
 * a constant objective: dead weight, not just unmotivated weight, roughly
 * halving both columns and rows for a leaner, faster feasibility-only MIP.
 * Phase 2 must NEVER pass dummy_objective=1 -- its Metropolis accept/
 * reject step needs HiGHS's own choice biased toward low-residual
 * candidates, not an arbitrary feasible re-shuffle (see phase2's own call
 * site, hardcoded to 0). */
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

        /* Agent rows (r < N_AGENTS): never free, same as solver.c.
         * Dwelling rows (r >= N_AGENTS): status-conditioned, PM-PROTO-003-A §6. */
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
     * entirely when n_t==0 (dummy_objective), see this function's own
     * header comment. */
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
    if (g_presolve_off)
        Highs_setStringOptionValue(highs, "presolve", "off");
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
    int feasible = 0; /* probe_dump_and_exit below never returns, but the compiler
                          can't know that -- initialized to silence the resulting
                          (spurious) maybe-uninitialized warning. */
    int timed_out_but_feasible = 0;
    if (model_status == kHighsModelStatusOptimal) {
        feasible = 1;
    } else if (model_status == kHighsModelStatusTimeLimit) {
        /* Timeout policy: a time-limited stop with a feasible (if unproven)
         * incumbent is a normal, expected outcome -- especially at Tier 3,
         * whose whole point is "always succeeds, possibly imperfectly" --
         * not something worth halting the entire run over. Accept it and
         * continue, same as a proven-optimal solve; only escalate to the
         * full diagnostic dump (and exit) when time ran out with NO usable
         * solution at all, which is the genuinely alarming case. The
         * warning log itself (with which constraints are actually broken)
         * fires below, once the incumbent's slack values are in hand. */
        HighsInt sol_status = kHighsSolutionStatusNone;
        Highs_getIntInfoValue(highs, "primal_solution_status", &sol_status);
        if (sol_status == kHighsSolutionStatusFeasible) {
            feasible = 1;
            timed_out_but_feasible = 1;
        } else if (!elastic && g_timeout_to_elastic) {
            /* --timeout-to-elastic: no solution at all at a non-elastic
             * tier, but the caller (solve_area_residual) has been told to
             * skip the normal patience/tier-escalation path and jump
             * straight to Tier 3 for this area instead of halting the run.
             * feasible stays 0 -- the actual escalation decision lives in
             * the caller, this function just reports why. */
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
            /* Nonzero-only, "M02: +2, size_6+: -1" style (user-requested):
             * positive = excess (allocated over target), negative =
             * shortfall (under target) -- the sign convention
             * violation_out already uses everywhere else, just rendered
             * human-readably here instead of consumed programmatically. */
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

/* ---- PM-PROTO-002-J three-tier solve ladder, ported unchanged in
 * structure/semantics (see solver.c's own doc comment for the tier
 * invariants -- Tier 2 needs no retry, Tier 3's domain is the unrestricted
 * macroregion-only set, reaching Tier 3 and still failing is a bug signal).
 * Only real change: status is threaded through to solve_subset_residual for
 * §2's row-bound conditioning. */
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
            /* --timeout-to-elastic: bypass the normal patience/tier-
             * escalation path entirely and jump straight to Tier 3 -- see
             * solve_subset_residual's own comment for the reasoning. */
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

/* ---- PM-PROTO-003-B §1: Phase 1 -- randomized-order first pass over
 * ladder_areas only, updating p_track as it goes. ---- */
static int dump_checkpoint(const char *path);

/* checkpoint_out_path/checkpoint_every_areas: NULL/0 disables mid-pass
 * dumping entirely (matches solver.c's opt-in-via-flag convention). When
 * enabled, dumps every checkpoint_every_areas areas PROCESSED (not
 * necessarily solved -- see area_feasible's skip guard below) plus once,
 * unconditionally, when Phase 1 finishes -- so a crash any time during the
 * single, unavoidable full pass over every ladder area still leaves a
 * recent, usable snapshot. See dump_checkpoint's own comment for why this
 * only needs to cover ladder_areas. */
static void phase1(double elastic_penalty, int sample_cap, int max_patience,
                   int dummy_objective,
                   const char *checkpoint_out_path, int checkpoint_every_areas)
{
    shuffle_perm();
    progress_pass_reset();

    for (int k = 0; k < n_ladder_areas; k++) {
        int a = ladder_areas[perm_buf[k]];

        /* Resume support: an area already marked feasible (either a fresh
         * run's forced-pass state, which is always 0 for ladder areas, or
         * one restored by load_checkpoint) is treated as already solved --
         * this single check is what makes phase1 correctly continue a
         * partial checkpoint (mid-Phase-1) or skip straight through to
         * Phase 2 (checkpoint taken at the Phase 1/2 boundary), uniformly,
         * with no separate "resume mode" flag needed. */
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

/* ---- PM-PROTO-003-B §1: Phase 2 -- MCMC/simulated-annealing refinement
 * sweep over ladder_areas only. ---- */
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
            /* dummy_objective hardcoded 0 here, always -- see
             * solve_subset_residual's header comment: Phase 2's Metropolis
             * accept/reject step needs HiGHS's own choice biased toward
             * low-residual candidates, not an arbitrary feasible
             * re-shuffle, regardless of whether --phase1-dummy-objective
             * was requested for Phase 1. */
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

        /* One dump per completed sweep -- at most max_sweeps (50 by
         * default) dumps total, a natural, already-consistent checkpoint
         * boundary (contrast with Phase 1's counter-based mid-pass dumps,
         * needed because Phase 1 is a single unrepeated pass with no
         * smaller natural boundary to dump at). */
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

/* ---- checkpoint save/resume ----
 * Covers ladder_areas ONLY -- deliberately narrower than solver.c's
 * original dump_checkpoint/load_checkpoint (which covered every area, since
 * solver.c had no status split). trivial_single/trivial_singles_only
 * tracts and the extra-config registry (extras[]/n_extras, freed after
 * finalize_motifs) never need to be persisted: the forced pass they come
 * from (PM-PROTO-003-A §4/§5) is a pure, deterministic function of the
 * input CSVs -- no rand() calls anywhere in classify_tract, solve_trivial_single,
 * solve_trivial_singles_only, or get_or_create_conf_pos -- so it reruns and reproduces byte-identical
 * output (including the same minted idx values, in the same order) on
 * every invocation, as long as --census-path/--config-path are unchanged.
 * Only Phase 1/Phase 2's HiGHS-driven, srand(seed)-dependent ladder work is
 * expensive enough, and stateful enough, to be worth checkpointing.
 *
 * File format -- one line per ladder area, in ladder_areas[] order (itself
 * a deterministic function of the same input files, per the above), no
 * JSON (only a JSON writer exists, not a parser):
 *   <tract_id> <feasible:0|1> <n_pairs> <motif_array_pos_1> <count_1> ...
 * where motif_array_pos values are positions into motifs[] -- stable
 * across a dump/resume pair ONLY because finalize_motifs' catalog-then-
 * extras layout is itself a deterministic function of the same unchanged
 * input files (see above); this is the load-bearing assumption load_checkpoint's
 * per-line tract_id check exists to catch a violation of. */

/* Atomic write (tmp file + rename) so a crash mid-dump can never leave a
 * half-written file mistaken for a valid checkpoint on the next resume. */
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

/* Reads a checkpoint written by dump_checkpoint, matching each line k
 * against ladder_areas[k] BY POSITION (not a string search -- O(n) instead
 * of solver.c's original O(n^2) linear-scan-per-line, load-bearing at
 * real-Siesta scale: n_ladder_areas here is ~400K, and a checkpoint is
 * exactly as large) -- safe only because both orderings are the same
 * deterministic function of the same input files (see this section's own
 * header comment). Every line's tract_id is still checked against that
 * position's actual tract_id, so a mismatch (different/reordered
 * --census-path/--config-path than the run that wrote this checkpoint)
 * fails loudly instead of silently applying one area's solution to
 * another. A checkpoint that covers only part of ladder_areas (dumped
 * mid-Phase-1) is expected, not an error -- phase1's area_feasible guard
 * picks up wherever this leaves off. Populates area_sparse[a]/
 * area_feasible[a] via area_sparse_alloc_exact (safe: a ladder area's
 * AreaSparse is always still {0,0,NULL,NULL} at this point, since only the
 * forced pass touches AreaSparse before this runs, and it only ever
 * touches trivial areas) and adds every resumed area's contribution into
 * p_track (already seeded from trivial tracts by seed_p_track_from_trivial,
 * called earlier -- this only adds to it, never resets it). */
static int load_checkpoint(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open --resume-from path '%s'\n", path);
        return 1;
    }

    char id_buf[MAX_ID];
    int  feasible, n_pairs;
    int  k = 0, n_resumed = 0;
    while (k < n_ladder_areas &&
          fscanf(f, "%63s %d %d", id_buf, &feasible, &n_pairs) == 3) {
        int a = ladder_areas[k];
        if (strcmp(id_buf, tracts[a].tract_id) != 0) {
            fprintf(stderr,
                   "FATAL: checkpoint row %d tract_id='%s' does not match ladder_areas[%d] "
                   "tract_id='%s' -- this checkpoint was written against a different or "
                   "reordered --census-path/--config-path than this run's\n",
                   k, id_buf, k, tracts[a].tract_id);
            fclose(f);
            return 1;
        }
        if (feasible) {
            AreaSparse *as = &area_sparse[a];
            area_sparse_alloc_exact(as, n_pairs);
            for (int i = 0; i < n_pairs; i++) {
                int pos, cnt;
                if (fscanf(f, "%d %d", &pos, &cnt) != 2) {
                    fprintf(stderr, "FATAL: malformed checkpoint '%s' at tract '%s'\n", path, id_buf);
                    fclose(f);
                    return 1;
                }
                as->household_type_indices[i] = pos;
                as->household_type_count[i]   = cnt;
                p_track[pos] += cnt;
            }
            area_feasible[a] = 1;
            n_resumed++;
        }
        k++;
    }
    fclose(f);
    log_stderr("[checkpoint] resumed %d/%d ladder areas from '%s' (%d left for Phase 1)\n",
              n_resumed, n_ladder_areas, path, n_ladder_areas - n_resumed);
    return 0;
}

/* ==================================================================== */
/* ---- PM-PROTO-003-B §3: JSON output, matching checkpoint.json's shape ---- */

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
 * -- no agent_types/objective_mode/seed (solver.c-only bookkeeping with no
 * equivalent in the real target, PM-PROTO-003-B §3). Per-tract keys are
 * exactly macroregional_ID/status/sparse_vector -- no
 * household_validity_id, no violation. sparse_vector keys are motifs[f].idx
 * (catalog/extra idx), read off motifs[], never the array position f
 * itself. Tracts with an excluded status never appear in "data" at all. */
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

    /* Count non-excluded tracts up front so the last entry can omit its
     * trailing comma without a lookahead pass over area_sparse itself. */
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

/* Plain per-tract summary (PM-PROTO-003-A's own deliverable: a main() that
 * prints per-tract status/allocations) -- always printed to stdout,
 * independent of --json-out. */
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

/* ---- main ---- */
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
    int    sample_cap = 2 * N_HARD_ROWS;  /* =76, PM-PROTO-002-J §2's suggested starting point */
    int    max_patience = 5;
    /* HH_CONFIG_PATH/CENSUS_PATH remain the defaults (matching solver.c's
     * hardcoded prototypes/data/ convention) -- --config-path/--census-path
     * override them, e.g. to point at real, schema-compatible data instead
     * of the PM-PROTO-003-A fixture. Whichever path was actually used is
     * what write_json_output's metadata reports, not the default literal. */
    const char *config_path = HH_CONFIG_PATH;
    const char *census_path = CENSUS_PATH;
    /* NULL/0 disables checkpointing entirely (opt-in, matching --json-out's
     * own convention) -- see the "checkpoint save/resume" section's header
     * comment for the file format and why only ladder_areas need covering.
     * checkpoint_every_areas' default (20000) bounds Phase 1's dump
     * overhead to roughly n_ladder_areas/20000 full-file rewrites
     * regardless of scale -- ~20 dumps over a 400K-area run, not one dump
     * per area (which would mean rewriting the whole, ever-growing file on
     * every single area -- O(n^2) I/O at this scale). */
    const char *checkpoint_out_path  = NULL;
    const char *resume_from_path     = NULL;
    int         checkpoint_every_areas = 20000;
    /* --phase1-dummy-objective: user-proposed, see solve_subset_residual's
     * header comment for the full reasoning -- Phase 1 solves feasibility
     * only (constant cost), leaving all the actual global-target-matching
     * work to Phase 2's MCMC sweeps, which already need to run regardless. */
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
        else if (strcmp(argv[i], "--resume-from")     == 0 && i + 1 < argc) resume_from_path       = argv[++i];
        else if (strcmp(argv[i], "--checkpoint-every") == 0 && i + 1 < argc) checkpoint_every_areas = atoi(argv[++i]);
        else if (strcmp(argv[i], "--highs-time-limit") == 0 && i + 1 < argc) g_highs_time_limit     = atof(argv[++i]);
        else if (strcmp(argv[i], "--phase1-dummy-objective") == 0) phase1_dummy_objective = 1;
        else if (strcmp(argv[i], "--mip-rel-gap")       == 0 && i + 1 < argc) g_mip_rel_gap   = atof(argv[++i]);
        else if (strcmp(argv[i], "--timeout-to-elastic") == 0) g_timeout_to_elastic = 1;
        else if (strcmp(argv[i], "--presolve-off")       == 0) g_presolve_off = 1;
        else {
            fprintf(stderr,
                   "Unknown or malformed argument: %s\n"
                   "Usage: %s [--verbose] [--progress] [--seed N] [--t0 N] [--alpha N] "
                   "[--epsilon N] [--max-sweeps N] [--json-out PATH] [--elastic-penalty N] "
                   "[--sample-cap N] [--max-patience N] [--config-path PATH] [--census-path PATH] "
                   "[--checkpoint-out PATH] [--resume-from PATH] [--checkpoint-every N] "
                   "[--highs-time-limit SECONDS] [--phase1-dummy-objective] [--mip-rel-gap N] "
                   "[--timeout-to-elastic] [--presolve-off]\n",
                   argv[i], argv[0]);
            return 1;
        }
    }

    /* Timing messages, not a live bar, around the two df_load() calls:
     * df_load itself is inside skn_df/skn_csv (a shared dependency, opaque
     * to this file -- see read_raw_string_column's own comment on the
     * same constraint), so there's no per-row hook to drive a real
     * progress bar from during the parse itself. This at least tells the
     * user the program isn't frozen and roughly where the wall-clock went,
     * without pretending to a precision we don't have. */
    time_t t_load_start = time(NULL);
    log_stderr("Loading household config catalog from '%s'...\n", config_path);
    if (load_catalog(config_path) != 0) return 1;
    log_stderr("  -> %d catalog rows (%.0fs)\n", n_catalog, difftime(time(NULL), t_load_start));

    t_load_start = time(NULL);
    log_stderr("Loading census tracts from '%s'...\n", census_path);
    if (load_tracts(census_path) != 0) { free(catalog); return 1; }
    log_stderr("  -> %d census tracts (%.0fs)\n", n_areas, difftime(time(NULL), t_load_start));

    /* ---- PM-PROTO-003-A §5: forced pass, before anything sized off
     * n_motifs is allocated (see file header / get_or_create_conf_pos). ----
     * This loop -- not df_load -- is the one genuinely likely to dominate
     * wall-clock here: get_or_create_conf_pos (called once per
     * trivial_single tract, up to N_AGENTS times per trivial_singles_only
     * tract) does a linear strcmp scan over catalog[] (tens of thousands of
     * rows at real scale) on every call -- an O(n_trivial_tracts *
     * n_catalog) cost in the worst case. A live bar here at least makes
     * that visible/honest instead of silent; turning the scan itself into
     * a hash/sorted lookup would be the real fix if this shows up as slow
     * in practice, separate from what was asked for here. */
    tract_status = (int *)calloc((size_t)n_areas, sizeof(int));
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

    for (int t = 0; t < n_areas; t++) {
        TractStatus st = classify_tract(t);
        tract_status[t] = (int)st;
        if (status_excluded(st)) {
            log_stderr("Tract '%s' excluded: %s\n", tracts[t].tract_id, status_names[st]);
        } else if (st == STATUS_TRIVIAL_SINGLE) {
            solve_trivial_single(t);
            area_feasible[t] = 1;
        } else if (st == STATUS_TRIVIAL_SINGLES_ONLY) {
            solve_trivial_singles_only(t);
            area_feasible[t] = 1;
        }
        /* valid/population_over/population_under: left for phase1/phase2 */
        if (pbar) sbars_step(pbar, 0, 1);
    }

    if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }

    finalize_motifs();
    free(catalog); catalog = NULL;
    free(extras);  extras  = NULL;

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

    /* Must precede build_all_candidates(): it uses filter_idx_buf as scratch
     * (see that function's own comment) -- solver.c's original ordering
     * allocates scratch before candidate-building for the same reason. */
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

    if (progress) {
        pbar = sbars_init(2, stderr);
        sbars_config(pbar, 0, n_ladder_areas, 40);
        sbars_config(pbar, 1, n_macro_groups, 40);
        fprintf(stderr, "Progress: bar 0 = ladder areas, bar 1 = macroregions\n");
        sbars_start(pbar);
    }

    if (verbose)
        log_stderr("[MCMC] seed=%u T0=%.4g alpha=%.4g epsilon=%.4g max_sweeps=%d "
                  "elastic_penalty=%.4g sample_cap=%d max_patience=%d n_areas=%d n_ladder_areas=%d "
                  "n_motifs=%d n_extras=%d phase1_dummy_objective=%d highs_time_limit=%.4g "
                  "mip_rel_gap=%.4g timeout_to_elastic=%d presolve_off=%d\n",
                  seed, T0, alpha, epsilon, max_sweeps, elastic_penalty, sample_cap, max_patience,
                  n_areas, n_ladder_areas, n_motifs, n_motifs - n_catalog,
                  phase1_dummy_objective, g_highs_time_limit, g_mip_rel_gap, g_timeout_to_elastic,
                  g_presolve_off);

    srand(seed);

    if (resume_from_path) {
        if (load_checkpoint(resume_from_path) != 0) { free_all(); return 1; }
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
