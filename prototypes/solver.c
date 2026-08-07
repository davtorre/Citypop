/* solver.c — HiGHS constrained optimization solver for synthetic population
 *
 * Two objective modes:
 *   - residual (default): PM-PROTO-002-C's two-phase algorithm. Phase 1 solves
 *     every area once (randomized order) against a running global residual
 *     h_track - p_track; Phase 2 is an MCMC/simulated-annealing refinement
 *     sweep that undoes/re-solves/accepts-or-rejects each area's allocation
 *     to pull the whole run's totals toward the global household-type targets.
 *   - --legacy: PM-PROTO-001-D/PM-PROTO-002-B's single-pass per-area solve
 *     against the plain -log(prob) objective, kept available for quick
 *     feasibility checks without the MCMC machinery (see PM-PROTO-002-C's
 *     Constraints).
 */
#define SKN_CSV_IMPLEMENTATION
#define SKN_LOG_IMPLEMENTATION
#define SKN_DF_IMPLEMENTATION
#define SKN_BAR_IMPLEMENTATION
#include "../deps/ursula/df/skn_df.h"
#include "interfaces/highs_c_api.h"
#include "skn_bar.h"
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- constants ---- */
#define MAX_ID        64
#define N_AGENTS      10   /* {child, teen, young_adult, adult, elderly} x {M, F} */
#define N_DWELLINGS    3

static const char *agent_names[N_AGENTS] = {
    "M_child", "M_teen", "M_young_adult", "M_adult", "M_elderly",
    "F_child", "F_teen", "F_young_adult", "F_adult", "F_elderly"
};

static const char *dwell_names[N_DWELLINGS] = {
    "s_1", "s_2", "s_3+"
};

/* ---- motif catalogue ----
 * MAX_MOTIFS is deliberately not a compile-time #define (PM-PROTO-002-A):
 * with household_validity_id in play, the motif count is the number of
 * (household_id, household_validity_id) rows across all macroregions, only
 * known once marginals.csv is parsed. motifs[] and every scratch buffer below
 * are allocated exactly once at load time, sized off that count (and the
 * runtime area count), and reused for the lifetime of the run — no allocation
 * inside any solve_subset_/solve_area_ variant, or phase1/phase2. */
typedef struct {
    char    id[MAX_ID];
    char    household_validity_id[MAX_ID];
    int     size_index;           /* 0=s_1, 1=s_2, 2=s_3+ */
    int     n_tokens;             /* exact household size (household_structure token count) */
    double  prob;                 /* p(hh|size_label,household_validity_id) */
    int     agents[N_AGENTS];
} Motif;

static Motif *motifs   = NULL;
static int    n_motifs = 0;
static int    n_areas  = 0;

/* load-time scratch buffers shared by both objective modes, sized to
 * n_motifs once and reused across every call. */
static int    *x_result_buf     = NULL;   /* size n_motifs */
static int    *filter_idx_buf   = NULL;   /* size n_motifs */

/* PM-PROTO-002-J: sample_by_exp's load-time scratch (sized to n_motifs, the
 * largest any source domain or drawn sample could ever be) -- no
 * allocation inside the solve ladder itself. Retires selected_idx_buf/
 * picked_buf (greedy_cover's scratch, removed by this brief). */
static int    *sample_idx_buf    = NULL;  /* size n_motifs */
static double *sample_weight_buf = NULL;  /* size n_motifs */
static int    *domain_sample_buf = NULL;  /* size n_motifs, sample_by_exp's output */

/* PM-PROTO-002-C: running global residual. */
static double *h_track      = NULL;   /* size n_motifs, expected count per motif */
static double *p_track      = NULL;   /* size n_motifs, allocated-so-far count per motif */
static int    *area_feasible = NULL;  /* size n_areas */
static int    *perm_buf     = NULL;   /* size n_areas, reused for Fisher-Yates each sweep */

/* PM-PROTO-002-I: per-area hard-row violation, signed (allocated - target),
 * one entry per hard row (agents 0..9, dwellings 10..12 -- same order as
 * everywhere else). Fixed per-area width (13), not n_motifs -- same
 * reasoning as PM-PROTO-002-G's move off a dense n_areas*n_motifs buffer,
 * just smaller from the start since there's no motif dimension here.
 * calloc'd once at load time -- all-zero by default, which is exactly right
 * for exact-match (Tier 1/2, PM-PROTO-002-J) areas. */
static double *area_violation = NULL; /* size n_areas*(N_AGENTS+N_DWELLINGS) */

/* PM-PROTO-002-G: sparse per-area allocation storage, replacing a dense
 * n_areas*n_motifs int buffer (~14GB at national scale -- measured, not
 * estimated, against the real Siesta-derived counts) with two small arrays
 * per area sized to that area's actual nonzero-motif count (typically
 * bounded by N_AGENTS+N_DWELLINGS via greedy_cover). int32_t, not a wider
 * type -- neither motif indices nor per-area counts approach a range that
 * needs 64 bits at this problem's scale, and doubling entry size defeats
 * part of the point. */
typedef struct {
    int32_t  size;                    /* populated slots -- NOT household size
                                          (that's Motif.n_tokens); this is "how
                                          many distinct motifs this area uses" */
    int32_t  capacity;                /* allocated slots -- >= size */
    int32_t *household_type_indices;  /* size capacity, indices into motifs[] */
    int32_t *household_type_count;    /* size capacity, parallel to indices */
} AreaSparse;

/* size n_areas, calloc'd once at load time -- {0,0,NULL,NULL} per entry via
 * calloc's zero-init. Inner arrays are the ONE deliberate exception to
 * load-time-only allocation: allocated lazily on an area's first solve
 * (Phase 1, or the --legacy loop), occasionally regrown in Phase 2 if an
 * accepted re-solve needs more slots than ever before for that area -- see
 * area_sparse_store. Freed (inner arrays too) in free_all. */
static AreaSparse *area_sparse = NULL;

/* PM-PROTO-002-B: solve_subset's HiGHS scratch space for the plain -log(prob)
 * objective (--legacy path). n_subset is at most n_motifs, and the agent+
 * dwelling equality rows contribute at most one nonzero per (row, candidate-
 * motif) pair, so n_motifs * (N_AGENTS + N_DWELLINGS) upper-bounds nnz. */
typedef struct {
    double *col_cost;     /* size n_motifs */
    double *col_lower;    /* size n_motifs */
    double *col_upper;    /* size n_motifs */
    int    *integrality;  /* size n_motifs */
    int    *a_row;        /* size n_motifs*(N_AGENTS+N_DWELLINGS), triplet form */
    int    *a_col;        /* size n_motifs*(N_AGENTS+N_DWELLINGS), triplet form */
    double *a_val;        /* size n_motifs*(N_AGENTS+N_DWELLINGS), triplet form */
    int    *a_start;      /* size n_motifs+1, CSC form */
    int    *col_count;    /* size n_motifs, CSC-conversion scratch */
    int    *fill_pos;     /* size n_motifs, CSC-conversion scratch */
    int    *a_index;      /* size n_motifs*(N_AGENTS+N_DWELLINGS), CSC form */
    double *a_value;      /* size n_motifs*(N_AGENTS+N_DWELLINGS), CSC form */
    double *col_value;    /* size n_motifs, solution readback */
} SolveScratch;

static SolveScratch prob_scratch;

/* PM-PROTO-002-C: residual-distance objective's HiGHS scratch space. Columns
 * are x_c (integer) for c in [0,n_subset) followed by t_c (continuous) for
 * c in [0,n_subset) -- 2*n_subset columns. Rows are the N_AGENTS+N_DWELLINGS
 * hard equalities (on x only) followed by 2 abs-value rows per motif in the
 * subset -- N_AGENTS+N_DWELLINGS+2*n_subset rows. Each abs-value row has
 * exactly 2 nonzeros, so n_motifs*(N_AGENTS+N_DWELLINGS+4) upper-bounds nnz. */
typedef struct {
    double *col_cost;     /* size 2*n_motifs */
    double *col_lower;    /* size 2*n_motifs */
    double *col_upper;    /* size 2*n_motifs */
    int    *integrality;  /* size 2*n_motifs */
    double *row_lower;    /* size N_AGENTS+N_DWELLINGS+2*n_motifs */
    double *row_upper;    /* size N_AGENTS+N_DWELLINGS+2*n_motifs */
    int    *a_row;        /* size nnz_cap, triplet form */
    int    *a_col;        /* size nnz_cap, triplet form */
    double *a_val;        /* size nnz_cap, triplet form */
    int    *a_start;      /* size 2*n_motifs+1, CSC form */
    int    *col_count;    /* size 2*n_motifs, CSC-conversion scratch */
    int    *fill_pos;     /* size 2*n_motifs, CSC-conversion scratch */
    int    *a_index;      /* size nnz_cap, CSC form */
    double *a_value;      /* size nnz_cap, CSC form */
    double *col_value;    /* size 2*n_motifs, solution readback */
} ResidualScratch;

static ResidualScratch res_scratch;

/* PM-PROTO-002-F: distinct household_validity_id values, deduped once at
 * load time (shared by compute_h_track's H_v grouping and the progress
 * bars' per-region completion tracking, per PM-PROTO-002-F's Design). */
typedef struct {
    char name[MAX_ID];
} ValidityGroup;

static ValidityGroup *validity_groups   = NULL;  /* size n_motifs (upper bound) */
static int            n_validity_groups = 0;

/* PM-PROTO-002-F: progress-bar pass tracking, sized off n_validity_groups
 * once known and reused (reset, not reallocated) at the start of every
 * pass -- legacy's single loop, Phase 1's single pass, each Phase 2 sweep. */
static int *total_per_region = NULL;  /* size n_validity_groups, computed once */
static int *done_per_region  = NULL;  /* size n_validity_groups, reset per pass */

/* NULL when --progress is off; a live SknBarSet* for the run's duration
 * (from just before the legacy loop / Phase 1 through the end of Phase 2 /
 * the legacy loop) when it's on. */
static SknBarSet *pbar = NULL;

/* PM-PROTO-002-J: candidate domains for the three-tier solve ladder,
 * write-once at load time (no `capacity`/regrow -- contrast with
 * PM-PROTO-002-G's AreaSparse, which does need to regrow since Phase 2
 * changes an area's allocation; these domains never change after setup). */
typedef struct {
    int32_t  size;
    int32_t *indices;
} AreaCandidates;

/* size n_areas -- validity-match AND per-dimension target-fits (the
 * tightened build_candidate_subset check, PM-PROTO-002-J Design point 1).
 * Tier 1/2's domain. */
static AreaCandidates *area_candidates = NULL;
/* size n_validity_groups -- validity-match only, no target filter. Tier 2's
 * "one deterministic full attempt" domain and Tier 3's sampling source;
 * cached per region (shared by every area in it), not per area. */
static AreaCandidates *validity_candidates = NULL;

/* ---- helper: map {M,F} + band name to agent-category index ---- */
static int agent_idx(char sex, const char *band)
{
    int base;
    if (sex == 'M')      base = 0;
    else if (sex == 'F') base = 5;
    else return -1;

    if      (strcmp(band, "child")       == 0) return base + 0;
    else if (strcmp(band, "teen")        == 0) return base + 1;
    else if (strcmp(band, "young_adult") == 0) return base + 2;
    else if (strcmp(band, "adult")       == 0) return base + 3;
    else if (strcmp(band, "elderly")     == 0) return base + 4;
    return -1;
}

static int parse_size_index(const char *label)
{
    if (strcmp(label, "s_1")  == 0) return 0;
    if (strcmp(label, "s_2")  == 0) return 1;
    if (strcmp(label, "s_3+") == 0) return 2;
    return -1;
}

/* Number of comma-separated tokens in a household_structure string — the
 * exact household size, same derivation PM-PROTO-002-A/D use for size_label. */
static int count_tokens(const char *structure)
{
    int n = 0;
    const char *p = structure;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        n++;
        while (*p && *p != ',') p++;
    }
    return n;
}

/* Parses tokens of the form "{M,F}_{band}" separated by commas, e.g.
 * "M_child,F_young_adult,F_elderly". */
static void parse_household(const char *str, int agents[N_AGENTS])
{
    for (int i = 0; i < N_AGENTS; i++) agents[i] = 0;
    const char *p = str;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char sex = *p++;
        if (*p == '_') p++;
        char band[32];
        int  bi = 0;
        while (*p && *p != ',' && bi < (int)sizeof(band) - 1) band[bi++] = *p++;
        band[bi] = '\0';
        int idx = agent_idx(sex, band);
        if (idx >= 0) agents[idx]++;
        while (*p && *p != ',') p++;
    }
}

static int df_has_column(const DataFrame *df, const char *name)
{
    for (int i = 0; i < df->col_count; i++)
        if (strcmp(df->names[i], name) == 0) return 1;
    return 0;
}

static int find_validity_group(const ValidityGroup *groups, int n_groups, const char *name)
{
    for (int g = 0; g < n_groups; g++)
        if (strcmp(groups[g].name, name) == 0) return g;
    return -1;
}

/* Dedup the household_validity_id values actually used by motifs, into
 * caller-allocated `groups` (size >= n_motifs -- every area's validity is
 * guaranteed, by PM-PROTO-002-A's referential-integrity check, to appear
 * among motifs, so n_motifs upper-bounds the distinct-validity count).
 * Shared by compute_h_track's H_v grouping and PM-PROTO-002-F's progress-bar
 * per-region tracking, per that brief's "reuse, don't duplicate" note. */
static int build_validity_groups(ValidityGroup *groups)
{
    int n_groups = 0;
    for (int f = 0; f < n_motifs; f++) {
        if (find_validity_group(groups, n_groups, motifs[f].household_validity_id) < 0) {
            strncpy(groups[n_groups].name, motifs[f].household_validity_id, MAX_ID - 1);
            groups[n_groups].name[MAX_ID - 1] = '\0';
            n_groups++;
        }
    }
    return n_groups;
}

/* ---- PM-PROTO-002-F: progress bars ----
 * log_stderr() is a drop-in replacement for every fprintf(stderr, ...) call
 * site that fires while bars might be on-screen: when pbar is NULL (--progress
 * off), it's byte-identical to the original fprintf; when bars are active it
 * routes through sbars_log so the bar region gets cleared/redrawn correctly
 * instead of garbled (see skn_bar.h's documented constraint). */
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

/* Reset both bars to 0% at the start of a pass -- legacy's single loop,
 * Phase 1's single pass, or one Phase 2 sweep. No-op when bars are off. */
static void progress_pass_reset(void)
{
    if (!pbar) return;
    for (int g = 0; g < n_validity_groups; g++) done_per_region[g] = 0;
    sbars_update(pbar, 0, 0);
    sbars_update(pbar, 1, 0);
}

/* Call once per area, after it's been visited (solved, regardless of
 * feasibility) within the current pass. Steps bar 0 always; steps bar 1
 * only when this area was the LAST one needed to complete its region --
 * not on first touch, since areas are visited in shuffled/interleaved
 * order across regions (see PM-PROTO-002-F's Design). No-op when bars are off. */
static void progress_area_done(const char *area_validity_id)
{
    if (!pbar) return;
    sbars_step(pbar, 0, 1);
    int g = find_validity_group(validity_groups, n_validity_groups, area_validity_id);
    if (g < 0) return;
    done_per_region[g]++;
    if (done_per_region[g] == total_per_region[g])
        sbars_step(pbar, 1, 1);
}

static int load_motifs(const char *path)
{
    DataFrame *df = df_load(path);
    if (!df) { fprintf(stderr, "Failed to load %s\n", path); return 1; }

    DfStrCol    ids     = df_get_string(df, "household_id");
    DfStrCol    structs = df_get_string(df, "household_structure");
    DfStrCol    labels  = df_get_string(df, "size_label");
    DfStrCol    valids  = df_get_string(df, "household_validity_id");
    DfDoubleCol probs   = df_get_double(df, "p(hh|size_label,household_validity_id)");

    n_motifs = probs.count;
    motifs = (Motif *)calloc((size_t)n_motifs, sizeof(Motif));
    if (!motifs) {
        fprintf(stderr, "Out of memory allocating %d motifs\n", n_motifs);
        df_free(df);
        return 1;
    }

    for (int i = 0; i < n_motifs; i++) {
        strncpy(motifs[i].id, ids.data[i], MAX_ID - 1);
        motifs[i].id[MAX_ID - 1] = '\0';
        strncpy(motifs[i].household_validity_id, valids.data[i], MAX_ID - 1);
        motifs[i].household_validity_id[MAX_ID - 1] = '\0';
        motifs[i].size_index = parse_size_index(labels.data[i]);
        motifs[i].n_tokens   = count_tokens(structs.data[i]);
        motifs[i].prob       = probs.data[i];
        parse_household(structs.data[i], motifs[i].agents);
    }
    df_free(df);
    return 0;
}

/* Allocate all scratch buffers once n_motifs/n_areas are known (load time only). */
static int alloc_scratch(void)
{
    x_result_buf     = (int *)calloc((size_t)n_motifs, sizeof(int));
    filter_idx_buf   = (int *)calloc((size_t)n_motifs, sizeof(int));

    /* PM-PROTO-002-J: sample_by_exp's scratch, sized to n_motifs (the
     * largest any source domain or drawn sample could ever be). */
    sample_idx_buf    = (int *)calloc((size_t)n_motifs, sizeof(int));
    sample_weight_buf = (double *)calloc((size_t)n_motifs, sizeof(double));
    domain_sample_buf = (int *)calloc((size_t)n_motifs, sizeof(int));

    h_track       = (double *)calloc((size_t)n_motifs, sizeof(double));
    p_track       = (double *)calloc((size_t)n_motifs, sizeof(double));
    area_sparse   = (AreaSparse *)calloc((size_t)n_areas, sizeof(AreaSparse));
    area_feasible = (int *)calloc((size_t)n_areas, sizeof(int));
    perm_buf      = (int *)calloc((size_t)n_areas, sizeof(int));
    area_violation = (double *)calloc((size_t)n_areas * (size_t)(N_AGENTS + N_DWELLINGS), sizeof(double));

    /* n_validity_groups is already known here -- build_validity_groups runs
     * right after load_motifs, before this function is called. */
    total_per_region = (int *)calloc((size_t)n_validity_groups, sizeof(int));
    done_per_region  = (int *)calloc((size_t)n_validity_groups, sizeof(int));

    size_t prob_nnz_cap = (size_t)n_motifs * (size_t)(N_AGENTS + N_DWELLINGS);

    prob_scratch.col_cost    = (double *)calloc((size_t)n_motifs, sizeof(double));
    prob_scratch.col_lower   = (double *)calloc((size_t)n_motifs, sizeof(double));
    prob_scratch.col_upper   = (double *)calloc((size_t)n_motifs, sizeof(double));
    prob_scratch.integrality = (int *)calloc((size_t)n_motifs, sizeof(int));
    prob_scratch.a_row       = (int *)calloc(prob_nnz_cap, sizeof(int));
    prob_scratch.a_col       = (int *)calloc(prob_nnz_cap, sizeof(int));
    prob_scratch.a_val       = (double *)calloc(prob_nnz_cap, sizeof(double));
    prob_scratch.a_start     = (int *)calloc((size_t)(n_motifs + 1), sizeof(int));
    prob_scratch.col_count   = (int *)calloc((size_t)n_motifs, sizeof(int));
    prob_scratch.fill_pos    = (int *)calloc((size_t)n_motifs, sizeof(int));
    prob_scratch.a_index     = (int *)calloc(prob_nnz_cap, sizeof(int));
    prob_scratch.a_value     = (double *)calloc(prob_nnz_cap, sizeof(double));
    prob_scratch.col_value   = (double *)calloc((size_t)n_motifs, sizeof(double));

    /* PM-PROTO-002-I: +2*(N_AGENTS+N_DWELLINGS) elastic slack columns
     * (slack_minus_r, slack_plus_r per hard row), always present in the
     * model regardless of n_subset or whether --elastic is passed (pinned
     * to 0 via col_upper when it isn't -- see solve_subset_residual).
     * Zero new rows -- slack attaches directly to the existing 13 hard
     * rows, not a duplicate of the t_c two-row abs-value pattern. */
    size_t res_ncol    = 2 * (size_t)n_motifs + 2 * (size_t)(N_AGENTS + N_DWELLINGS);
    size_t res_nrow    = (size_t)(N_AGENTS + N_DWELLINGS) + 2 * (size_t)n_motifs;
    size_t res_nnz_cap = (size_t)n_motifs * (size_t)(N_AGENTS + N_DWELLINGS + 4)
                        + 2 * (size_t)(N_AGENTS + N_DWELLINGS);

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

    if (!x_result_buf || !filter_idx_buf ||
        !sample_idx_buf || !sample_weight_buf || !domain_sample_buf ||
        !h_track || !p_track || !area_sparse || !area_feasible || !perm_buf || !area_violation ||
        !total_per_region || !done_per_region ||
        !prob_scratch.col_cost || !prob_scratch.col_lower || !prob_scratch.col_upper ||
        !prob_scratch.integrality || !prob_scratch.a_row || !prob_scratch.a_col ||
        !prob_scratch.a_val || !prob_scratch.a_start || !prob_scratch.col_count ||
        !prob_scratch.fill_pos || !prob_scratch.a_index || !prob_scratch.a_value ||
        !prob_scratch.col_value ||
        !res_scratch.col_cost || !res_scratch.col_lower || !res_scratch.col_upper ||
        !res_scratch.integrality || !res_scratch.row_lower || !res_scratch.row_upper ||
        !res_scratch.a_row || !res_scratch.a_col || !res_scratch.a_val ||
        !res_scratch.a_start || !res_scratch.col_count || !res_scratch.fill_pos ||
        !res_scratch.a_index || !res_scratch.a_value || !res_scratch.col_value) {
        fprintf(stderr, "Out of memory allocating scratch buffers\n");
        return 1;
    }
    return 0;
}

static void free_all(void)
{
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
    free(perm_buf);
    free(area_violation);

    if (area_candidates) {
        for (int a = 0; a < n_areas; a++) free(area_candidates[a].indices);
    }
    free(area_candidates);
    if (validity_candidates) {
        for (int g = 0; g < n_validity_groups; g++) free(validity_candidates[g].indices);
    }
    free(validity_candidates);

    free(validity_groups);
    free(total_per_region);
    free(done_per_region);

    free(prob_scratch.col_cost);
    free(prob_scratch.col_lower);
    free(prob_scratch.col_upper);
    free(prob_scratch.integrality);
    free(prob_scratch.a_row);
    free(prob_scratch.a_col);
    free(prob_scratch.a_val);
    free(prob_scratch.a_start);
    free(prob_scratch.col_count);
    free(prob_scratch.fill_pos);
    free(prob_scratch.a_index);
    free(prob_scratch.a_value);
    free(prob_scratch.col_value);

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

/* ---- shared candidate filtering (Improvement 1, from PM-PROTO-001-D;
 * tightened by PM-PROTO-002-J to the full per-dimension exceeds-check) ---- */

/* A motif belongs in an area's candidate domain iff it matches the area's
 * household_validity_id AND its own composition doesn't exceed the area's
 * target on any dimension. The old check only excluded a motif when the
 * TARGET was exactly 0 for a category the motif needed at all; that's a
 * special case of the real rule -- a motif contributing 2 to a category
 * whose target is 1 is exactly as unusable as one contributing to a
 * zero-target category, for the same reason (solve_subset_residual's doc
 * comment on why a target-exceeding motif can never appear in ANY exact
 * solution, elastic or not, regardless of what else is in the model): every
 * row is an equality with non-negative coefficients and non-negative
 * variables, so one motif alone exceeding a row's target makes that row
 * unsatisfiable no matter what else is selected. The dwelling check reduces
 * to the same "== 0" test as before since a motif always contributes
 * exactly 1 to its own size bucket and 0 to the other two -- "exceeds"
 * and "target is 0" coincide there. */
static int build_candidate_subset(const char *area_validity_id,
                                  const int agent_targets[N_AGENTS],
                                  const int dwellings[N_DWELLINGS],
                                  int *filter_idx)
{
    int n_filtered = 0;
    for (int f = 0; f < n_motifs; f++) {
        int ok = 1;
        if (strcmp(motifs[f].household_validity_id, area_validity_id) != 0) ok = 0;
        for (int a = 0; a < N_AGENTS && ok; a++)
            if (motifs[f].agents[a] > agent_targets[a]) ok = 0;
        if (ok && dwellings[motifs[f].size_index] == 0) ok = 0;
        if (ok) filter_idx[n_filtered++] = f;
    }
    return n_filtered;
}

/* PM-PROTO-002-J §4: the unrestricted, validity-only-filtered domain --
 * every motif matching this validity, no target-based filtering at all.
 * Shared by every area in the same macroregion (cached once per region in
 * build_all_candidates, not per area). */
static int build_validity_only_candidates(const char *validity_id, int *out_idx)
{
    int n = 0;
    for (int f = 0; f < n_motifs; f++)
        if (strcmp(motifs[f].household_validity_id, validity_id) == 0)
            out_idx[n++] = f;
    return n;
}

/* PM-PROTO-002-J §2: draws up to sample_cap distinct motif indices from
 * source_indices[0..source_size), weighted by max(h[i]-p[i], 0) -- "how
 * under-represented is this type globally right now" (same weighting
 * Siesta's own sample_config_subset used, and the canvas's "distance
 * (exp - allocated)"). Falls back to uniform weighting -- among whatever
 * remains unselected -- the moment weighted selection would otherwise
 * stall (every remaining candidate already at or over its global target),
 * so a draw always succeeds up to min(sample_cap, source_size) rather than
 * silently returning fewer. Writes into domain_out (caller-supplied,
 * >= min(sample_cap,source_size) -- callers pass domain_sample_buf, sized
 * to n_motifs), returns how many were actually drawn. No allocation --
 * sample_idx_buf/sample_weight_buf are load-time scratch, reused every
 * call (the sampling itself uses the classic in-place "swap selected to
 * the end" technique for without-replacement draws). */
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
        int j = remaining - 1; /* fallback for floating-point rounding at the boundary */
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

/* PM-PROTO-002-J §1/§4: computes area_candidates[]/validity_candidates[]
 * once, before Phase 1 -- not inside the solve ladder, Phase 1, or Phase 2.
 * Uses filter_idx_buf as scratch (safe: this runs once, sequentially,
 * before any solving begins). Returns 0 on success. */
static int build_all_candidates(DfStrCol validity_col, DfIntCol agent_cols[N_AGENTS],
                                DfIntCol dwell_cols[N_DWELLINGS])
{
    validity_candidates = (AreaCandidates *)calloc((size_t)n_validity_groups, sizeof(AreaCandidates));
    area_candidates     = (AreaCandidates *)calloc((size_t)n_areas, sizeof(AreaCandidates));
    if (!validity_candidates || !area_candidates) {
        fprintf(stderr, "Out of memory allocating candidate domains\n");
        return 1;
    }

    for (int g = 0; g < n_validity_groups; g++) {
        int n = build_validity_only_candidates(validity_groups[g].name, filter_idx_buf);
        validity_candidates[g].size = n;
        validity_candidates[g].indices = (int32_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
        if (!validity_candidates[g].indices) {
            fprintf(stderr, "Out of memory allocating validity_candidates[%d]\n", g);
            return 1;
        }
        for (int i = 0; i < n; i++) validity_candidates[g].indices[i] = (int32_t)filter_idx_buf[i];
    }

    for (int r = 0; r < n_areas; r++) {
        int agent_targets[N_AGENTS], dwellings[N_DWELLINGS];
        for (int a = 0; a < N_AGENTS; a++) agent_targets[a] = agent_cols[a].data[r];
        for (int s = 0; s < N_DWELLINGS; s++) dwellings[s] = dwell_cols[s].data[r];
        int n = build_candidate_subset(validity_col.data[r], agent_targets, dwellings, filter_idx_buf);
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

/* ---- PM-PROTO-002-B: plain -log(prob) objective, kept behind --legacy ---- */
static int solve_subset_prob(SolveScratch *sc, int *x_result,
                             const int *motif_indices, int n_subset,
                             const int agent_targets[N_AGENTS],
                             const int dwellings[N_DWELLINGS])
{
    int num_col = n_subset;
    int num_row = N_AGENTS + N_DWELLINGS;

    for (int c = 0; c < num_col; c++) {
        int f = motif_indices[c];
        sc->col_lower[c] = 0.0;
        sc->col_upper[c] = 1e30;
        sc->integrality[c] = (int)kHighsVarTypeInteger;
        sc->col_cost[c] = (motifs[f].prob > 0.0) ? -log(motifs[f].prob) : 0.0;
    }

    double row_lower[N_AGENTS + N_DWELLINGS];
    double row_upper[N_AGENTS + N_DWELLINGS];

    int nnz = 0;
    for (int a = 0; a < N_AGENTS; a++) {
        row_lower[a] = row_upper[a] = (double)agent_targets[a];
        for (int c = 0; c < num_col; c++) {
            int f = motif_indices[c];
            if (motifs[f].agents[a]) {
                sc->a_row[nnz] = a;
                sc->a_col[nnz] = c;
                sc->a_val[nnz] = (double)motifs[f].agents[a];
                nnz++;
            }
        }
    }
    for (int s = 0; s < N_DWELLINGS; s++) {
        int r = N_AGENTS + s;
        row_lower[r] = row_upper[r] = (double)dwellings[s];
        for (int c = 0; c < num_col; c++) {
            int f = motif_indices[c];
            if (motifs[f].size_index == s) {
                sc->a_row[nnz] = r;
                sc->a_col[nnz] = c;
                sc->a_val[nnz] = 1.0;
                nnz++;
            }
        }
    }

    for (int c = 0; c < num_col; c++) sc->col_count[c] = 0;
    for (int k = 0; k < nnz; k++) sc->col_count[sc->a_col[k]]++;
    sc->a_start[0] = 0;
    for (int c = 0; c < num_col; c++)
        sc->a_start[c + 1] = sc->a_start[c] + sc->col_count[c];
    for (int c = 0; c < num_col; c++) sc->fill_pos[c] = sc->a_start[c];
    for (int k = 0; k < nnz; k++) {
        int col = sc->a_col[k];
        int pos = sc->fill_pos[col]++;
        sc->a_index[pos] = sc->a_row[k];
        sc->a_value[pos] = sc->a_val[k];
    }

    void *highs = Highs_create();
    Highs_setBoolOptionValue(highs, "output_flag", 0);
    Highs_passMip(highs, num_col, num_row, nnz,
                 kHighsMatrixFormatColwise, kHighsObjSenseMinimize, 0.0,
                 sc->col_cost, sc->col_lower, sc->col_upper,
                 row_lower, row_upper,
                 sc->a_start, sc->a_index, sc->a_value,
                 sc->integrality);
    Highs_run(highs);

    int feasible = (Highs_getModelStatus(highs) == kHighsModelStatusOptimal);
    if (feasible) {
        Highs_getSolution(highs, sc->col_value, NULL, NULL, NULL);
        for (int c = 0; c < num_col; c++)
            x_result[motif_indices[c]] = (int)(sc->col_value[c] + 0.5);
    }

    Highs_destroy(highs);
    return feasible;
}

/* ---- PM-PROTO-002-G: AreaSparse read/write helpers ---- */

/* "Count of motif_idx for this area, or 0 if absent." Linear scan over
 * as->size -- small by construction (typically bounded by N_AGENTS+
 * N_DWELLINGS via greedy_cover), no need for anything fancier in a
 * prototype. Used wherever a per-candidate "count or 0" read is needed for
 * a candidate that may or may not be one of this area's populated slots
 * (Phase 2's obj_old, the dense CSV expansion). */
static int32_t area_sparse_lookup(const AreaSparse *as, int32_t motif_idx)
{
    for (int32_t i = 0; i < as->size; i++)
        if (as->household_type_indices[i] == motif_idx) return as->household_type_count[i];
    return 0;
}

/* Stores the nonzero entries of x_result over the candidate subset
 * filter_idx[0..n_filtered) into as, replacing whatever was there before.
 * Grows as->household_type_indices/_count if the new solve needs more slots
 * than as->capacity -- the one deliberate exception to load-time-only
 * allocation (see AreaSparse's doc comment): happens once per area on first
 * solve, and only occasionally thereafter in Phase 2 if an accepted
 * re-solve genuinely uses more distinct motifs than ever before for that
 * area. Logged via log_stderr (not the initial lazy allocation) so it's
 * visible under --progress too -- area_id (the real CSV area_id, same
 * convention as the "Warning: area %03d ..." messages, not a row index) is
 * included so a regrowth is traceable back to a specific area afterward. */
static void area_sparse_store(AreaSparse *as, int area_id, const int *filter_idx, int n_filtered, const int *x_result)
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
            fprintf(stderr, "Out of memory growing AreaSparse for area %03d (capacity %d -> %d)\n",
                   area_id, as->capacity, new_cap);
            exit(1);
        }
        as->household_type_indices = new_idx;
        as->household_type_count   = new_cnt;
        if (was_populated)
            log_stderr("AreaSparse regrown for area %03d: capacity %d -> %d\n", area_id, as->capacity, new_cap);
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

static void solve_area_legacy(FILE *out, int area_idx, int area_id, const char *area_validity_id,
                              const int agent_targets[N_AGENTS],
                              const int dwellings[N_DWELLINGS])
{
    memset(x_result_buf, 0, (size_t)n_motifs * sizeof(int));

    /* PM-PROTO-002-J retires greedy_cover -- solves directly against the
     * full (tightened, PM-PROTO-002-J §1) filtered set. --legacy is a
     * single-pass quick feasibility check, not the MCMC hot path Phase 2
     * revisits repeatedly, so losing the greedy-cover speedup here doesn't
     * carry the same cost it would have in Phase 1/2. */
    int n_filtered = build_candidate_subset(area_validity_id, agent_targets, dwellings, filter_idx_buf);
    int feasible = solve_subset_prob(&prob_scratch, x_result_buf, filter_idx_buf, n_filtered,
                                     agent_targets, dwellings);

    /* PM-PROTO-002-E/-G: record into area_sparse/area_feasible too (unused by
     * the CSV path below, which is untouched) so write_json_output can read
     * both --legacy and residual-mode results through the same buffers. */
    area_feasible[area_idx] = feasible;
    if (feasible)
        area_sparse_store(&area_sparse[area_idx], area_id, filter_idx_buf, n_filtered, x_result_buf);

    fprintf(out, "%03d", area_id);
    if (feasible) {
        for (int f = 0; f < n_motifs; f++) fprintf(out, ",%d", x_result_buf[f]);
    } else {
        for (int f = 0; f < n_motifs; f++) fprintf(out, ",-1");
        log_stderr("Warning: area %03d (household_validity_id=%s) infeasible, output -1 sentinels\n",
                   area_id, area_validity_id);
    }
    fprintf(out, "\n");
    progress_area_done(area_validity_id);
}

/* ---- PM-PROTO-002-C/-I: residual-distance objective, optionally elastic ----
 * minimize sum_c t_c [+ elastic_penalty * sum_r (slack_plus_r + slack_minus_r)]
 * s.t.  t_c - x_c >= p_i - h_i,  t_c + x_c >= h_i - p_i
 * (the standard abs-value linearization of t_c >= |x_c + p_i - h_i|), plus
 * the same hard agent/dwelling equalities as solve_subset_prob -- except
 * each hard row r now also carries a slack pair (slack_minus_r, slack_plus_r
 * >= 0) directly attached to it:
 *   sum_c coeff*x_c + slack_minus_r - slack_plus_r == target_r
 * rather than a duplicate of the t_c two-row abs-value pattern -- the row is
 * already an equality, so one slack pair per row is cheaper than two extra
 * rows plus a column (PM-PROTO-002-I's Design point 1). slack_minus_r > 0 =
 * under-allocated on row r; slack_plus_r > 0 = over-allocated; minimizing
 * their sum means the solver never sets both nonzero for the same row (that
 * would be dominated by reducing both by the smaller one), so
 * slack_plus_r - slack_minus_r at the optimum is exactly the signed
 * violation (allocated - target).
 *
 * The 26 slack columns are ALWAYS present in the model, elastic or not --
 * when elastic is 0 they're pinned to exactly 0 via col_upper=0.0 (so the
 * row stays a true hard equality, byte-identical to pre-PM-PROTO-002-I
 * behavior), simpler to reason about than a "large enough never worth it"
 * cost and immune to any floating-point drift from a large-but-finite
 * penalty. x_c integer, t_c continuous (with integer x_c/p_i/h_i, t_c lands
 * on an integer anyway); slack columns continuous for the same reason. */
static int solve_subset_residual(ResidualScratch *rc, int *x_result,
                                 const int *motif_indices, int n_subset,
                                 const int agent_targets[N_AGENTS],
                                 const int dwellings[N_DWELLINGS],
                                 const double *h, const double *p,
                                 int elastic, double elastic_penalty,
                                 double violation_out[N_AGENTS + N_DWELLINGS],
                                 double *obj_out)
{
    int slack_minus_base = 2 * n_subset;
    int slack_plus_base  = slack_minus_base + (N_AGENTS + N_DWELLINGS);
    int num_col = slack_plus_base + (N_AGENTS + N_DWELLINGS);
    int num_row = N_AGENTS + N_DWELLINGS + 2 * n_subset;

    for (int c = 0; c < n_subset; c++) {
        int tc = n_subset + c;
        rc->col_lower[c] = 0.0;
        rc->col_upper[c] = 1e30;
        rc->integrality[c] = (int)kHighsVarTypeInteger;
        rc->col_cost[c] = 0.0;

        rc->col_lower[tc] = 0.0;
        rc->col_upper[tc] = 1e30;
        rc->integrality[tc] = (int)kHighsVarTypeContinuous;
        rc->col_cost[tc] = 1.0;
    }

    for (int r = 0; r < N_AGENTS + N_DWELLINGS; r++) {
        int sm = slack_minus_base + r;
        int sp = slack_plus_base + r;
        rc->integrality[sm] = (int)kHighsVarTypeContinuous;
        rc->integrality[sp] = (int)kHighsVarTypeContinuous;
        rc->col_lower[sm] = 0.0;
        rc->col_lower[sp] = 0.0;
        if (elastic) {
            rc->col_upper[sm] = 1e30;
            rc->col_upper[sp] = 1e30;
            rc->col_cost[sm] = elastic_penalty;
            rc->col_cost[sp] = elastic_penalty;
        } else {
            rc->col_upper[sm] = 0.0;
            rc->col_upper[sp] = 0.0;
            rc->col_cost[sm] = 0.0;
            rc->col_cost[sp] = 0.0;
        }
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

    /* Elastic slack: two nonzeros per hard row, zero new rows. */
    for (int r = 0; r < N_AGENTS + N_DWELLINGS; r++) {
        int sm = slack_minus_base + r;
        int sp = slack_plus_base + r;
        rc->a_row[nnz] = r; rc->a_col[nnz] = sm; rc->a_val[nnz] =  1.0; nnz++;
        rc->a_row[nnz] = r; rc->a_col[nnz] = sp; rc->a_val[nnz] = -1.0; nnz++;
    }

    for (int c = 0; c < n_subset; c++) {
        int f  = motif_indices[c];
        int tc = n_subset + c;
        double p_i = p[f];
        double h_i = h[f];

        int r1 = N_AGENTS + N_DWELLINGS + 2 * c;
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
    Highs_passMip(highs, num_col, num_row, nnz,
                 kHighsMatrixFormatColwise, kHighsObjSenseMinimize, 0.0,
                 rc->col_cost, rc->col_lower, rc->col_upper,
                 rc->row_lower, rc->row_upper,
                 rc->a_start, rc->a_index, rc->a_value,
                 rc->integrality);
    Highs_run(highs);

    int feasible = (Highs_getModelStatus(highs) == kHighsModelStatusOptimal);
    if (feasible) {
        Highs_getSolution(highs, rc->col_value, NULL, NULL, NULL);
        for (int c = 0; c < n_subset; c++)
            x_result[motif_indices[c]] = (int)(rc->col_value[c] + 0.5);
        if (obj_out) *obj_out = Highs_getObjectiveValue(highs);
        if (violation_out) {
            for (int r = 0; r < N_AGENTS + N_DWELLINGS; r++) {
                double sm = rc->col_value[slack_minus_base + r];
                double sp = rc->col_value[slack_plus_base + r];
                violation_out[r] = sp - sm;
            }
        }
    }

    Highs_destroy(highs);
    return feasible;
}

/* ---- PM-PROTO-002-J: three-tier solve ladder ----
 * Solves one area against the residual objective, writing the full
 * (unfiltered-slots-zero) motif-count vector into x_result_buf. Replaces
 * PM-PROTO-002-I's "greedy-cover then, separately, an --elastic flag"
 * design (which could settle for a solution strictly dominated by what a
 * wider candidate set would find -- see PM-PROTO-002-I's own brief file
 * for the hand-traced bug this superseded) with three explicit ordered
 * tiers, escalating only as far as needed:
 *
 *   Tier 1 -- sampled, exact.  domain = sample_by_exp(area_candidates[a]),
 *     retried up to max_patience times with a fresh draw each time (retry
 *     makes sense here specifically because the sample is stochastic).
 *   Tier 2 -- full, exact, ONE deterministic attempt.  domain =
 *     validity_candidates[v] used whole, no sampling, no retry -- proof no
 *     exact solution exists, not another heuristic try (see
 *     build_candidate_subset's doc comment for why the full validity-only
 *     domain can safely stand in for "every exact possibility": a motif
 *     excluded from area_candidates[a] for exceeding some target can never
 *     appear in ANY exact solution regardless of what else is available,
 *     so Tier 2 finds nothing area_candidates[a] wouldn't already show).
 *   Tier 3 -- full, sampled, elastic.  domain =
 *     sample_by_exp(validity_candidates[v]) -- the UNRESTRICTED domain,
 *     not area_candidates[a]: elastic's slack rows are precisely what let
 *     a motif exceed a target at a penalty, so the set of "never helps"
 *     motifs is different under elastic than under exact equality. Always
 *     returns (elastic rows make the model trivially solvable -- even
 *     n_subset=0 satisfies slack_minus_r - slack_plus_r == target_r on its
 *     own -- so a solve reaching Tier 3 and still failing is a loud bug
 *     signal, not expected behavior).
 *
 * If area_candidates[a] is empty to begin with, Tiers 1/2 are both already
 * proven hopeless (nothing can even be considered without exceeding some
 * target) -- skip straight to Tier 3.
 *
 * Every invocation (Phase 1's first pass, every Phase 2 sweep revisit) runs
 * this ladder fresh from Tier 1 -- an area that only succeeded via Tier 2/3
 * in Phase 1 pays the same escalation cost again on every Phase 2 sweep
 * that revisits it. Known, accepted cost for this brief (remembering an
 * area's last-successful tier is a natural future optimization, not
 * required here).
 *
 * violation_out (NULL if caller doesn't need it) receives the signed
 * per-hard-row violation (allocated - target) -- all-zero whenever Tier 1
 * or 2 succeeds (slack columns pinned to 0 for a non-elastic solve). */
static int solve_area_residual(const char *area_validity_id,
                               const AreaCandidates *ac, const AreaCandidates *vc,
                               const int agent_targets[N_AGENTS],
                               const int dwellings[N_DWELLINGS],
                               double elastic_penalty, int sample_cap, int max_patience,
                               double violation_out[N_AGENTS + N_DWELLINGS],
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
            /* int32_t and int are the same width on this platform (see
             * PM-PROTO-002-G's AreaSparse note) -- reinterpret, no copy. */
            domain = (const int *)vc->indices;
            n = vc->size;
        } else {
            domain = domain_sample_buf;
            n = n_domain;
        }

        int feasible = solve_subset_residual(&res_scratch, x_result_buf, domain, n,
                                             agent_targets, dwellings, h_track, p_track,
                                             elastic, elastic_penalty, violation_out, obj_out);
        if (feasible || elastic) {
            if (!feasible)
                log_stderr("BUG: area infeasible even at Tier 3/elastic (household_validity_id=%s) "
                           "-- elastic rows should make this unreachable\n", area_validity_id);
            return feasible;
        }

        /* Not feasible, not elastic yet -- escalate. */
        if (tier == 1) {
            patience++;
            if (patience < max_patience) {
                n_domain = sample_by_exp(domain_sample_buf, ac->indices, ac->size, h_track, p_track, sample_cap);
                continue;
            }
            tier = 2;
            continue;
        }
        /* tier == 2 failed: Tier 3 */
        n_domain = sample_by_exp(domain_sample_buf, vc->indices, vc->size, h_track, p_track, sample_cap);
        tier = 3;
        elastic = 1;
    }
}

/* ---- PM-PROTO-002-C: global target h_track = H_v * p(hh_i|size_label_i,v) ---- */

/* Uses the shared validity_groups/n_validity_groups (built once in main via
 * build_validity_groups, PM-PROTO-002-F) rather than deduping its own --
 * H_v itself (below) is local/transient since only this function needs it. */
static void compute_h_track(DataFrame *sdf, DfIntCol id_col, DfStrCol validity_col,
                            DfIntCol agent_cols[N_AGENTS], DfIntCol dwell_cols[N_DWELLINGS])
{
    /* One-time load-time setup allocation -- not inside a solve/sweep hot path. */
    double *Hv = (double *)calloc((size_t)n_validity_groups, sizeof(double));

    int has_dwelling_cols = df_has_column(sdf, "s_1") && df_has_column(sdf, "s_2") &&
                            df_has_column(sdf, "s_3+");

    if (has_dwelling_cols) {
        /* Tier 1: H_v = total dwellings (s_1+s_2+s_3+) across areas of validity v. */
        for (int r = 0; r < id_col.count; r++) {
            int g = find_validity_group(validity_groups, n_validity_groups, validity_col.data[r]);
            if (g < 0) continue; /* can't happen once referential integrity is validated */
            Hv[g] += (double)(dwell_cols[0].data[r] + dwell_cols[1].data[r] + dwell_cols[2].data[r]);
        }
    } else {
        /* Tier 2: H_v = population(v) / avg_size(v) -- dwelling fields unavailable. */
        double *population = (double *)calloc((size_t)n_validity_groups, sizeof(double));
        double *avg_size   = (double *)calloc((size_t)n_validity_groups, sizeof(double));

        for (int r = 0; r < id_col.count; r++) {
            int g = find_validity_group(validity_groups, n_validity_groups, validity_col.data[r]);
            if (g < 0) continue;
            int pop = 0;
            for (int a = 0; a < N_AGENTS; a++) pop += agent_cols[a].data[r];
            population[g] += (double)pop;
        }
        for (int f = 0; f < n_motifs; f++) {
            int g = find_validity_group(validity_groups, n_validity_groups, motifs[f].household_validity_id);
            /* size_i: exact token count from household_structure, not the
             * s_1/s_2/s_3+ bucket midpoint -- purely from the already-
             * normalized probability table, no dependency on H_v. */
            avg_size[g] += motifs[f].prob * (double)motifs[f].n_tokens;
        }
        for (int g = 0; g < n_validity_groups; g++)
            Hv[g] = (avg_size[g] > 0.0) ? population[g] / avg_size[g] : 0.0;

        free(population);
        free(avg_size);
    }

    for (int f = 0; f < n_motifs; f++) {
        int g = find_validity_group(validity_groups, n_validity_groups, motifs[f].household_validity_id);
        h_track[f] = Hv[g] * motifs[f].prob;
    }

    /* Sanity assertion: probabilities sum to 1 within each (size_label,
     * household_validity_id) group (PM-PROTO-002-A's marginals check), so
     * h_track summed over that SAME grouping must equal H_v for that
     * validity -- for EACH size bucket independently, not summed across all
     * three at once (that would equal H_v times the number of size buckets
     * present, since each bucket's probabilities separately sum to 1). */
    for (int g = 0; g < n_validity_groups; g++) {
        for (int s = 0; s < N_DWELLINGS; s++) {
            double subsum = 0.0;
            int any = 0;
            for (int f = 0; f < n_motifs; f++) {
                if (motifs[f].size_index == s &&
                    strcmp(motifs[f].household_validity_id, validity_groups[g].name) == 0) {
                    subsum += h_track[f];
                    any = 1;
                }
            }
            if (any && fabs(subsum - Hv[g]) > 1e-6) {
                fprintf(stderr,
                       "FATAL: h_track sanity check failed for household_validity_id='%s', "
                       "size bucket %d: sum=%.10g, expected H_v=%.10g (diff=%.10g)\n",
                       validity_groups[g].name, s, subsum, Hv[g], subsum - Hv[g]);
                free(Hv);
                exit(1);
            }
        }
    }

    free(Hv);
}

static double residual_l1(void)
{
    double s = 0.0;
    for (int f = 0; f < n_motifs; f++) s += fabs(h_track[f] - p_track[f]);
    return s;
}

static void shuffle_perm(void)
{
    for (int i = 0; i < n_areas; i++) perm_buf[i] = i;
    for (int i = n_areas - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = perm_buf[i]; perm_buf[i] = perm_buf[j]; perm_buf[j] = tmp;
    }
}

/* ---- Phase 1: randomized-order first pass, updating p_track as it goes ---- */
static void phase1(DfIntCol id_col, DfStrCol validity_col,
                   DfIntCol agent_cols[N_AGENTS], DfIntCol dwell_cols[N_DWELLINGS],
                   double elastic_penalty, int sample_cap, int max_patience)
{
    shuffle_perm();
    progress_pass_reset();

    for (int k = 0; k < n_areas; k++) {
        int a = perm_buf[k];
        int agent_targets[N_AGENTS], dwellings[N_DWELLINGS];
        for (int t = 0; t < N_AGENTS; t++) agent_targets[t] = agent_cols[t].data[a];
        for (int s = 0; s < N_DWELLINGS; s++) dwellings[s] = dwell_cols[s].data[a];
        const char *validity = validity_col.data[a];
        int vidx = find_validity_group(validity_groups, n_validity_groups, validity);
        const AreaCandidates *vc = &validity_candidates[vidx];

        /* PM-PROTO-002-J: always read violation back -- it's all-zero
         * whenever Tier 1/2 succeeds (slack columns pinned to 0 for a
         * non-elastic solve), exactly the right default for area_violation's
         * exact-match areas. */
        double violation[N_AGENTS + N_DWELLINGS];
        int feasible = solve_area_residual(validity, &area_candidates[a], vc,
                                           agent_targets, dwellings,
                                           elastic_penalty, sample_cap, max_patience,
                                           violation, NULL);
        area_feasible[a] = feasible;
        if (feasible) {
            /* vc (the full validity-scoped domain) is a superset of
             * whichever tier's domain actually won -- area_candidates[a]
             * and every sampled domain are always drawn from it -- so
             * scanning it is guaranteed to catch every nonzero position in
             * x_result_buf regardless of which tier succeeded, no need to
             * track which one it was. */
            area_sparse_store(&area_sparse[a], id_col.data[a], (const int *)vc->indices, vc->size, x_result_buf);
            for (int i = 0; i < area_sparse[a].size; i++)
                p_track[area_sparse[a].household_type_indices[i]] += area_sparse[a].household_type_count[i];
            for (int r = 0; r < N_AGENTS + N_DWELLINGS; r++)
                area_violation[a * (N_AGENTS + N_DWELLINGS) + r] = violation[r];
        } else {
            log_stderr("Warning: area %03d (household_validity_id=%s) infeasible in Phase 1\n",
                      id_col.data[a], validity);
        }
        progress_area_done(validity);
    }
}

/* ---- Phase 2: MCMC/simulated-annealing refinement sweep ---- */
static void phase2(DfIntCol id_col, DfStrCol validity_col,
                   DfIntCol agent_cols[N_AGENTS], DfIntCol dwell_cols[N_DWELLINGS],
                   double T0, double alpha, double epsilon, int max_sweeps, int verbose,
                   double elastic_penalty, int sample_cap, int max_patience,
                   int *out_n_sweeps)
{
    double T = T0;
    int sweeps_run = 0;

    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        shuffle_perm();
        progress_pass_reset();
        int improved_any = 0;

        for (int k = 0; k < n_areas; k++) {
            int a = perm_buf[k];
            const char *validity = validity_col.data[a];
            if (!area_feasible[a]) { progress_area_done(validity); continue; }

            int agent_targets[N_AGENTS], dwellings[N_DWELLINGS];
            for (int t = 0; t < N_AGENTS; t++) agent_targets[t] = agent_cols[t].data[a];
            for (int s = 0; s < N_DWELLINGS; s++) dwellings[s] = dwell_cols[s].data[a];

            int vidx = find_validity_group(validity_groups, n_validity_groups, validity);
            const AreaCandidates *vc = &validity_candidates[vidx];

            /* undo -- iterate only this area's populated slots (PM-PROTO-002-G:
             * strictly cheaper than a dense scan, and behaviorally identical,
             * since subtracting zero for anything not stored is a no-op). */
            for (int i = 0; i < area_sparse[a].size; i++) {
                int f = area_sparse[a].household_type_indices[i];
                p_track[f] -= area_sparse[a].household_type_count[i];
            }

            /* obj_old needs, for EVERY candidate a re-solve could possibly
             * pick (PM-PROTO-002-J: that's vc, the full validity-scoped
             * domain -- the ladder's actual winning tier might sample a
             * narrower slice, but vc is always a superset of it), "what was
             * this area's stored count for motif f, or 0 if absent" --
             * area_sparse_lookup, not a dense read. */
            double obj_old = 0.0;
            for (int i = 0; i < vc->size; i++) {
                int f = (int)vc->indices[i];
                obj_old += fabs((double)area_sparse_lookup(&area_sparse[a], f) + p_track[f] - h_track[f]);
            }
            /* PM-PROTO-002-I point 6, still required under PM-PROTO-002-J:
             * obj_old/obj_new must include the elastic penalty term or the
             * accept/reject decision is blind to hard-target violation --
             * unconditional now (elastic is an automatic per-area fallback,
             * not a global flag, so there's no more "off" case to gate
             * against). area_violation is local (unlike p_track), so no
             * undo bookkeeping needed -- just read the last-accepted
             * violation, stored from a prior accept (or Phase 1). */
            for (int r = 0; r < N_AGENTS + N_DWELLINGS; r++)
                obj_old += elastic_penalty * fabs(area_violation[a * (N_AGENTS + N_DWELLINGS) + r]);

            double violation[N_AGENTS + N_DWELLINGS];
            int feasible = solve_area_residual(validity, &area_candidates[a], vc,
                                               agent_targets, dwellings,
                                               elastic_penalty, sample_cap, max_patience,
                                               violation, NULL);

            if (!feasible) {
                /* Tier 3/elastic always returns feasible (see
                 * solve_area_residual) -- this shouldn't happen. Restore
                 * defensively and move on; area_sparse[a] is unchanged
                 * since the undo above, so re-adding its populated slots
                 * exactly restores p_track. */
                for (int i = 0; i < area_sparse[a].size; i++) {
                    int f = area_sparse[a].household_type_indices[i];
                    p_track[f] += area_sparse[a].household_type_count[i];
                }
                progress_area_done(validity);
                continue;
            }

            /* obj_new must be evaluated over the SAME candidate set as
             * obj_old (vc, the full validity-scoped domain) -- NOT
             * solve_area_residual's own HiGHS objective value, which is
             * typically computed over a narrower winning-tier domain and
             * would silently omit the |0 + p_i - h_i| contribution of
             * every vc candidate outside that domain, deflating delta and
             * biasing the Metropolis test. x_result_buf is fully memset to
             * 0 at the top of solve_area_residual, so excluded candidates
             * correctly contribute 0 here. */
            double obj_new = 0.0;
            for (int i = 0; i < vc->size; i++) {
                int f = (int)vc->indices[i];
                obj_new += fabs((double)x_result_buf[f] + p_track[f] - h_track[f]);
            }
            for (int r = 0; r < N_AGENTS + N_DWELLINGS; r++)
                obj_new += elastic_penalty * fabs(violation[r]);

            /* HiGHS's LP relaxation carries floating-point tolerance noise
             * (e.g. delta = -1e-12 on a truly-tied re-solve) -- guard the
             * comparison so that doesn't masquerade as a genuine improving
             * move and defeat the no-improvement stopping criterion. */
            double delta = obj_new - obj_old;
            int accept;
            if (delta < -1e-6) {
                accept = 1;
            } else {
                double u = (double)rand() / ((double)RAND_MAX + 1.0);
                accept = (u < exp(-delta / T));
            }

            if (accept) {
                area_sparse_store(&area_sparse[a], id_col.data[a], (const int *)vc->indices, vc->size, x_result_buf);
                for (int i = 0; i < area_sparse[a].size; i++)
                    p_track[area_sparse[a].household_type_indices[i]] += area_sparse[a].household_type_count[i];
                for (int r = 0; r < N_AGENTS + N_DWELLINGS; r++)
                    area_violation[a * (N_AGENTS + N_DWELLINGS) + r] = violation[r];
                if (delta < -1e-6) improved_any = 1;
            } else {
                /* Reject: area_sparse[a] hasn't been touched since the undo
                 * above, so re-adding its (still-old) populated slots exactly
                 * restores p_track to its pre-undo state. area_violation[a]
                 * left untouched too, same as area_sparse[a] itself. */
                for (int i = 0; i < area_sparse[a].size; i++) {
                    int f = area_sparse[a].household_type_indices[i];
                    p_track[f] += area_sparse[a].household_type_count[i];
                }
            }
            progress_area_done(validity);
        }

        sweeps_run = sweep + 1;

        T *= alpha;
        if (T < 1e-6) T = 1e-6;

        double r_l1 = residual_l1();
        if (verbose)
            log_stderr("[MCMC] sweep %d  T=%.6g  ||r||_1=%.6g\n", sweep, T, r_l1);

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

/* ---- PM-PROTO-002-E: sparse JSON output (Siesta-checkpoint-shaped) ---- */

/* Escapes and writes a JSON string literal (with surrounding quotes).
 * Our own data (motif ids, household_validity_id) is simple alnum/underscore/
 * plus-sign, but escape defensively per the JSON spec anyway -- cheap and
 * removes a whole class of future bugs if that ever changes. */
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

/* One entry per hard row, agents (0..N_AGENTS-1) then dwellings
 * (N_AGENTS..N_AGENTS+N_DWELLINGS-1) -- same order used everywhere else
 * (agent_names[]/dwell_names[], solve_subset_residual's row layout). */
static const char *hard_row_name(int r)
{
    return (r < N_AGENTS) ? agent_names[r] : dwell_names[r - N_AGENTS];
}

/* Writes metadata + one sparse-per-area entry per row of id_col/validity_col,
 * reading solved counts from area_sparse/area_feasible -- populated by both
 * solve_area_legacy and phase1/phase2, so this is objective-mode-agnostic.
 * No allocation: a pure formatting pass over already-loaded/solved buffers
 * (motifs[], area_sparse, area_violation), consistent with the settled
 * dynamic-memory policy.
 * PM-PROTO-002-G note: this is simpler than before, not just equivalent --
 * area_sparse's populated slots are iterated directly instead of scanning
 * all n_motifs and skipping zeros.
 *
 * `status` (PM-PROTO-002-I: three-value, was two) is citypop's own
 * vocabulary, mapped from area_feasible[]/area_violation[] -- NOT a
 * reproduction of Siesta's richer status set (no_dwellings/population_over/
 * etc.), which citypop's solver still has no concept of:
 *   "valid"      -- feasible via Tier 1 or 2 (PM-PROTO-002-J), zero
 *                   violation on every hard row
 *   "elastic"    -- feasible only via Tier 3, nonzero violation on at
 *                   least one hard row -- --legacy never reaches this,
 *                   residual mode always can (elastic is now an automatic
 *                   last-resort fallback, not a flag-gated mode)
 *   "infeasible" -- HiGHS itself failed even at Tier 3; should not occur
 *                   (PM-PROTO-002-I point 1) -- solve_area_residual logs a
 *                   loud bug signal if it does, this isn't silent */
static void write_json_output(FILE *out, DfIntCol id_col, DfStrCol validity_col,
                              const char *objective_mode, unsigned seed,
                              int n_sweeps_completed, int has_sweeps)
{
    char now[32];
    json_now_iso8601(now, sizeof(now));

    fprintf(out, "{\n  \"metadata\": {\n    \"agent_types\": [");
    for (int a = 0; a < N_AGENTS; a++) {
        if (a) fprintf(out, ", ");
        json_write_string(out, agent_names[a]);
    }
    fprintf(out, "],\n    \"objective_mode\": ");
    json_write_string(out, objective_mode);
    fprintf(out, ",\n    \"seed\": %u", seed);
    fprintf(out, ",\n    \"n_sweeps_completed\": ");
    if (has_sweeps) fprintf(out, "%d", n_sweeps_completed);
    else fprintf(out, "null");
    fprintf(out, ",\n    \"created_at\": ");
    json_write_string(out, now);
    fprintf(out, "\n  },\n  \"data\": {\n");

    for (int r = 0; r < id_col.count; r++) {
        char area_id_str[16];
        snprintf(area_id_str, sizeof(area_id_str), "%d", id_col.data[r]);

        int any_violation = 0;
        if (area_feasible[r]) {
            for (int rr = 0; rr < N_AGENTS + N_DWELLINGS; rr++) {
                if (area_violation[r * (N_AGENTS + N_DWELLINGS) + rr] != 0.0) { any_violation = 1; break; }
            }
        }
        const char *status = !area_feasible[r] ? "infeasible" : (any_violation ? "elastic" : "valid");

        fprintf(out, "    ");
        json_write_string(out, area_id_str);
        fprintf(out, ": {\n      \"household_validity_id\": ");
        json_write_string(out, validity_col.data[r]);
        fprintf(out, ",\n      \"status\": ");
        json_write_string(out, status);
        fprintf(out, ",\n      \"sparse_vector\": {");

        int first = 1;
        if (area_feasible[r]) {
            for (int i = 0; i < area_sparse[r].size; i++) {
                int f   = area_sparse[r].household_type_indices[i];
                int cnt = area_sparse[r].household_type_count[i];
                fprintf(out, first ? "\n        " : ",\n        ");
                json_write_string(out, motifs[f].id);
                fprintf(out, ": %d", cnt);
                first = 0;
            }
        }
        fprintf(out, first ? "}" : "\n      }");

        fprintf(out, ",\n      \"violation\": {");
        int vfirst = 1;
        if (any_violation) {
            for (int rr = 0; rr < N_AGENTS + N_DWELLINGS; rr++) {
                double v = area_violation[r * (N_AGENTS + N_DWELLINGS) + rr];
                if (v == 0.0) continue;
                long vi = (long)(v >= 0.0 ? v + 0.5 : v - 0.5); /* lands on an integer at optimum */
                fprintf(out, vfirst ? "\n        " : ",\n        ");
                json_write_string(out, hard_row_name(rr));
                fprintf(out, ": %ld", vi);
                vfirst = 0;
            }
        }
        fprintf(out, vfirst ? "}\n" : "\n      }\n");

        fprintf(out, "    }%s\n", (r == id_col.count - 1) ? "" : ",");
    }

    fprintf(out, "  }\n}\n");
}

/* ---- PM-PROTO-002-H: checkpoint / resume ----
 * Depends on PM-PROTO-002-G's AreaSparse. Residual mode only -- --legacy has
 * no phases and no h_track/p_track to reconstruct (checked in main).
 *
 * Not a memory fix (-G already handles that) -- this is crash/interrupt
 * resilience on a long national-scale run, and fast Phase-2 hyperparameter
 * iteration (checkpoint once after Phase 1, then resume straight into
 * Phase 2 repeatedly with different T0/alpha/epsilon/max-sweeps/seed,
 * without re-solving Phase 1 every time).
 *
 * File format -- one line per area, dead-simple, no JSON (we only have a
 * JSON writer, not a parser -- see PM-PROTO-002-E):
 *   <area_id> <status:0|1> <n_pairs> <motif_idx_1> <count_1> ...
 * status=0 (infeasible) always has n_pairs=0. No household_validity_id
 * (always available from spatial_data.csv on reload, matched by area_id).
 * No h_track/p_track (h_track re-derived via compute_h_track against the
 * same input CSVs -- caller responsibility to keep those consistent, not
 * something the loader can verify beyond a basic row-count sanity check;
 * p_track reconstructed by summing every loaded area's sparse entries). */

/* The conceptual per-line unit dump/load work with -- area_id (matched by
 * VALUE against id_col.data[], not row position, since a resumed run's
 * spatial_data.csv row order isn't guaranteed to match the run that wrote
 * the checkpoint) plus its AreaSparse solution. dump_checkpoint/
 * load_checkpoint operate directly on the existing area_sparse[]/
 * area_feasible[] globals (reusing area_sparse_store rather than a parallel
 * implementation) rather than building an array of these -- this struct
 * documents the file format's row shape, per PM-PROTO-002-G's AreaSparse. */
typedef struct {
    uint32_t   area_id;
    AreaSparse sol;
} AreaSolution;

/* Writes the current area_sparse[]/area_feasible[] state, one line per area.
 * Works the same whether that state came from Phase-1-only (--max-sweeps 0)
 * or a full Phase-1+Phase-2 run -- it's just "whatever's in the arrays now." */
static int dump_checkpoint(DfIntCol id_col, const char *path)
{
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "Failed to open --checkpoint-out path '%s'\n", path);
        return 1;
    }
    for (int r = 0; r < n_areas; r++) {
        int feasible = area_feasible[r];
        int n_pairs  = feasible ? area_sparse[r].size : 0;
        fprintf(f, "%d %d %d", id_col.data[r], feasible ? 1 : 0, n_pairs);
        for (int i = 0; i < n_pairs; i++)
            fprintf(f, " %d %d", area_sparse[r].household_type_indices[i],
                   area_sparse[r].household_type_count[i]);
        fprintf(f, "\n");
    }
    fclose(f);
    return 0;
}

/* Reads the checkpoint, matching each line's area_id by value against
 * id_col.data[], populating area_sparse[a]/area_feasible[a] for the matched
 * row via area_sparse_store (reusing filter_idx_buf/x_result_buf as scratch
 * -- safe here since area_sparse_store only ever reads x_result at the
 * exact filter_idx[i] positions given, so leftover stale content elsewhere
 * in x_result_buf is never touched). Reconstructs p_track by summing every
 * loaded area's sparse entries afterward. Returns 0 on success. */
static int load_checkpoint(const char *path, DfIntCol id_col)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open --resume-from path '%s'\n", path);
        return 1;
    }

    int lines_read = 0;
    int area_id, status, n_pairs;
    while (fscanf(f, "%d %d %d", &area_id, &status, &n_pairs) == 3) {
        int a = -1;
        for (int r = 0; r < id_col.count; r++) {
            if (id_col.data[r] == area_id) { a = r; break; }
        }

        if (a < 0) {
            fprintf(stderr, "Warning: checkpoint area_id=%d not found in spatial_data.csv, skipping\n",
                   area_id);
            for (int i = 0; i < n_pairs; i++) {
                int idx, cnt;
                if (fscanf(f, "%d %d", &idx, &cnt) != 2) {
                    fprintf(stderr, "Malformed checkpoint file '%s'\n", path);
                    fclose(f);
                    return 1;
                }
            }
            lines_read++;
            continue;
        }

        area_feasible[a] = status;
        if (status) {
            for (int i = 0; i < n_pairs; i++) {
                int idx, cnt;
                if (fscanf(f, "%d %d", &idx, &cnt) != 2) {
                    fprintf(stderr, "Malformed checkpoint file '%s'\n", path);
                    fclose(f);
                    return 1;
                }
                filter_idx_buf[i] = idx;
                x_result_buf[idx] = cnt;
            }
            area_sparse_store(&area_sparse[a], area_id, filter_idx_buf, n_pairs, x_result_buf);
        } else {
            for (int i = 0; i < n_pairs; i++) {
                int idx, cnt;
                if (fscanf(f, "%d %d", &idx, &cnt) != 2) {
                    fprintf(stderr, "Malformed checkpoint file '%s'\n", path);
                    fclose(f);
                    return 1;
                }
            }
        }
        lines_read++;
    }
    fclose(f);

    if (lines_read != id_col.count) {
        fprintf(stderr,
               "Warning: checkpoint has %d area lines, spatial_data.csv has %d areas "
               "(row-count mismatch -- possible stale/mismatched checkpoint)\n",
               lines_read, id_col.count);
    }

    /* p_track is fully re-derivable: sum every loaded area's sparse entries. */
    for (int f_idx = 0; f_idx < n_motifs; f_idx++) p_track[f_idx] = 0.0;
    for (int a = 0; a < n_areas; a++) {
        if (!area_feasible[a]) continue;
        for (int i = 0; i < area_sparse[a].size; i++)
            p_track[area_sparse[a].household_type_indices[i]] += area_sparse[a].household_type_count[i];
    }

    return 0;
}

/* ---- main ---- */
int main(int argc, char **argv)
{
    unsigned seed = (unsigned)time(NULL);
    double T0 = 10.0;          /* initial MCMC temperature */
    double alpha = 0.9;        /* per-sweep cooling factor */
    double epsilon = 0.5;      /* ||r||_1 stop threshold, raw counts (not normalized) */
    int    max_sweeps = 50;
    int    legacy = 0;
    int    verbose = 0;
    int    progress = 0;
    const char *json_out_path       = NULL;
    const char *checkpoint_out_path = NULL;
    const char *resume_from_path    = NULL;
    /* PM-PROTO-002-J: elastic is now an automatic per-area Tier 3 fallback
     * in residual mode (no more --elastic gate, superseding PM-PROTO-002-I's
     * opt-in flag) -- --elastic-penalty stays as the tunable for whenever
     * Tier 3 is actually reached. */
    double elastic_penalty = 1e4;   /* unvalidated starting point -- see PM-PROTO-002-I's Note */
    int    elastic_penalty_set = 0;
    int    sample_cap = 2 * (N_AGENTS + N_DWELLINGS);  /* =26, PM-PROTO-002-J §2's suggested starting point */
    int    max_patience = 5;                           /* Tier 1 retry budget before escalating to Tier 2 */

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "--legacy")   == 0) legacy   = 1;
        else if (strcmp(argv[i], "--verbose")  == 0) verbose  = 1;
        else if (strcmp(argv[i], "--progress") == 0) progress = 1;
        else if (strcmp(argv[i], "--seed")       == 0 && i + 1 < argc) seed       = (unsigned)atoi(argv[++i]);
        else if (strcmp(argv[i], "--t0")         == 0 && i + 1 < argc) T0         = atof(argv[++i]);
        else if (strcmp(argv[i], "--alpha")      == 0 && i + 1 < argc) alpha      = atof(argv[++i]);
        else if (strcmp(argv[i], "--epsilon")    == 0 && i + 1 < argc) epsilon    = atof(argv[++i]);
        else if (strcmp(argv[i], "--max-sweeps") == 0 && i + 1 < argc) max_sweeps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--json-out")   == 0 && i + 1 < argc) json_out_path       = argv[++i];
        else if (strcmp(argv[i], "--checkpoint-out") == 0 && i + 1 < argc) checkpoint_out_path = argv[++i];
        else if (strcmp(argv[i], "--resume-from")    == 0 && i + 1 < argc) resume_from_path    = argv[++i];
        else if (strcmp(argv[i], "--sample-cap")     == 0 && i + 1 < argc) sample_cap          = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-patience")   == 0 && i + 1 < argc) max_patience        = atoi(argv[++i]);
        else if (strcmp(argv[i], "--elastic-penalty") == 0 && i + 1 < argc) {
            elastic_penalty = atof(argv[++i]);
            elastic_penalty_set = 1;
        } else {
            fprintf(stderr,
                   "Unknown or malformed argument: %s\n"
                   "Usage: %s [--legacy] [--verbose] [--progress] [--seed N] [--t0 N] "
                   "[--alpha N] [--epsilon N] [--max-sweeps N] [--json-out PATH] "
                   "[--checkpoint-out PATH] [--resume-from PATH] "
                   "[--elastic-penalty N] [--sample-cap N] [--max-patience N]\n",
                   argv[i], argv[0]);
            return 1;
        }
    }

    /* PM-PROTO-002-H: residual-mode only -- --legacy has no phases and no
     * h_track/p_track to reconstruct. */
    if (legacy && (checkpoint_out_path || resume_from_path)) {
        fprintf(stderr,
               "Error: --checkpoint-out/--resume-from are residual-mode only, "
               "not valid together with --legacy\n");
        return 1;
    }
    /* PM-PROTO-002-I/-J: same pattern -- elastic softening (now an
     * automatic Tier 3 fallback) has no meaning for --legacy's
     * hard-equality-only single-pass solve, which never reaches it. */
    if (elastic_penalty_set && legacy) {
        fprintf(stderr, "Warning: --elastic-penalty has no effect with --legacy\n");
    }

    if (load_motifs("prototypes/data/marginals.csv") != 0)
        return 1;

    /* PM-PROTO-002-F: dedup validity groups right after motifs are loaded --
     * needed both by compute_h_track (residual mode only) and by the
     * progress bars' per-region tracking (both modes), so it happens
     * unconditionally here rather than inside either. */
    validity_groups = (ValidityGroup *)calloc((size_t)n_motifs, sizeof(ValidityGroup));
    if (!validity_groups) {
        fprintf(stderr, "Out of memory allocating validity groups\n");
        free(motifs);
        return 1;
    }
    n_validity_groups = build_validity_groups(validity_groups);

    DataFrame *sdf = df_load("prototypes/data/spatial_data.csv");
    if (!sdf) {
        fprintf(stderr, "Failed to load spatial_data.csv\n");
        free(motifs);
        free(validity_groups);
        return 1;
    }

    DfIntCol id_col       = df_get_int(sdf, "ID");
    DfStrCol validity_col = df_get_string(sdf, "household_validity_id");
    DfIntCol agent_cols[N_AGENTS];
    for (int a = 0; a < N_AGENTS; a++)
        agent_cols[a] = df_get_int(sdf, agent_names[a]);
    DfIntCol dwell_cols[N_DWELLINGS];
    for (int s = 0; s < N_DWELLINGS; s++)
        dwell_cols[s] = df_get_int(sdf, dwell_names[s]);

    n_areas = id_col.count;
    if (alloc_scratch() != 0) {
        df_free(sdf);
        free_all();
        return 1;
    }

    /* One-time load-time pass: how many areas each region has, so the
     * progress bars know when a region is fully visited within a pass. */
    for (int r = 0; r < n_areas; r++) {
        int g = find_validity_group(validity_groups, n_validity_groups, validity_col.data[r]);
        if (g >= 0) total_per_region[g]++;
    }

    if (progress) {
        pbar = sbars_init(2, stderr);
        sbars_config(pbar, 0, n_areas, 40);
        sbars_config(pbar, 1, n_validity_groups, 40);
        /* No per-bar label field in skn_bar.h -- print the legend once,
         * plain, before the bars exist (safe: nothing to garble yet). */
        fprintf(stderr, "Progress: bar 0 = areas, bar 1 = macroregions\n");
        sbars_start(pbar);
    }

    if (legacy) {
        printf("area_id");
        for (int f = 0; f < n_motifs; f++) printf(",%s", motifs[f].id);
        printf("\n");
        progress_pass_reset();
        for (int r = 0; r < n_areas; r++) {
            int agents[N_AGENTS], dwellings[N_DWELLINGS];
            for (int a = 0; a < N_AGENTS; a++) agents[a] = agent_cols[a].data[r];
            for (int s = 0; s < N_DWELLINGS; s++) dwellings[s] = dwell_cols[s].data[r];
            solve_area_legacy(stdout, r, id_col.data[r], validity_col.data[r], agents, dwellings);
        }

        if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }

        if (json_out_path) {
            FILE *jf = fopen(json_out_path, "w");
            if (!jf) {
                fprintf(stderr, "Failed to open --json-out path '%s'\n", json_out_path);
            } else {
                write_json_output(jf, id_col, validity_col, "legacy", seed, 0, 0);
                fclose(jf);
            }
        }
    } else {
        /* PM-PROTO-002-J: area_candidates[]/validity_candidates[] computed
         * once here, before Phase 1 -- residual-mode only (--legacy never
         * uses the solve ladder, so it doesn't pay this setup cost). */
        if (build_all_candidates(validity_col, agent_cols, dwell_cols) != 0) {
            if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }
            df_free(sdf);
            free_all();
            return 1;
        }

        compute_h_track(sdf, id_col, validity_col, agent_cols, dwell_cols);

        if (verbose)
            log_stderr("[MCMC] seed=%u T0=%.4g alpha=%.4g epsilon=%.4g max_sweeps=%d "
                      "elastic_penalty=%.4g sample_cap=%d max_patience=%d\n",
                      seed, T0, alpha, epsilon, max_sweeps, elastic_penalty, sample_cap, max_patience);

        srand(seed);

        /* PM-PROTO-002-H: --resume-from skips Phase 1 entirely, loading its
         * output from a prior run's --checkpoint-out instead. h_track is
         * still recomputed fresh above either way (needed for consistency
         * with whatever marginals.csv/spatial_data.csv this invocation
         * loaded -- caller's responsibility to keep those matched to the
         * checkpoint, per PM-PROTO-002-H's Design). */
        if (resume_from_path) {
            if (load_checkpoint(resume_from_path, id_col) != 0) {
                if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }
                df_free(sdf);
                free_all();
                return 1;
            }
            if (verbose)
                log_stderr("[MCMC] resumed from '%s': ||r||_1=%.6g\n", resume_from_path, residual_l1());
        } else {
            phase1(id_col, validity_col, agent_cols, dwell_cols, elastic_penalty, sample_cap, max_patience);
            if (verbose) log_stderr("[MCMC] after Phase 1: ||r||_1=%.6g\n", residual_l1());
        }

        /* --max-sweeps 0 already means "Phase 1 (or the resumed checkpoint)
         * only" -- phase2's own for-loop just never executes, no separate
         * flag needed for that half (PM-PROTO-002-H's Context). */
        int sweeps_run = 0;
        phase2(id_col, validity_col, agent_cols, dwell_cols, T0, alpha, epsilon, max_sweeps, verbose,
              elastic_penalty, sample_cap, max_patience, &sweeps_run);

        if (pbar) { sbars_finish(pbar); sbars_free(pbar); pbar = NULL; }

        /* Checkpoint dump happens once, right before the final CSV/JSON
         * output step -- works the same whether the state above came from
         * Phase 1, a resumed checkpoint, or a full Phase 1+2 run. */
        if (checkpoint_out_path) {
            if (dump_checkpoint(id_col, checkpoint_out_path) != 0) {
                df_free(sdf);
                free_all();
                return 1;
            }
        }

        printf("area_id");
        for (int f = 0; f < n_motifs; f++) printf(",%s", motifs[f].id);
        printf("\n");
        /* Dense CSV still needs one value per motif column regardless of
         * storage format (PM-PROTO-002-G) -- scatter each area's small
         * sparse entry list into a zeroed reusable scratch row (x_result_buf,
         * unused from here to the end of the run) rather than an O(n_motifs)
         * area_sparse_lookup per column. This path remains impractical at
         * national scale for the same reason PM-PROTO-002-E's JSON writer
         * exists -- this brief fixes the in-memory tracked state during the
         * run, not the dense CSV's output size. */
        for (int r = 0; r < n_areas; r++) {
            printf("%03d", id_col.data[r]);
            if (area_feasible[r]) {
                memset(x_result_buf, 0, (size_t)n_motifs * sizeof(int));
                for (int i = 0; i < area_sparse[r].size; i++)
                    x_result_buf[area_sparse[r].household_type_indices[i]] = area_sparse[r].household_type_count[i];
                for (int f = 0; f < n_motifs; f++) printf(",%d", x_result_buf[f]);
            } else {
                for (int f = 0; f < n_motifs; f++) printf(",-1");
            }
            printf("\n");
        }

        if (json_out_path) {
            FILE *jf = fopen(json_out_path, "w");
            if (!jf) {
                fprintf(stderr, "Failed to open --json-out path '%s'\n", json_out_path);
            } else {
                /* PM-PROTO-002-J: elastic is now a per-area, per-attempt
                 * fallback rather than a global mode toggle -- each area's
                 * own "status" field (valid/elastic/infeasible) already
                 * conveys whether it needed elastic, so objective_mode no
                 * longer carries an "-elastic" run-level variant. */
                write_json_output(jf, id_col, validity_col, "residual", seed, sweeps_run, 1);
                fclose(jf);
            }
        }
    }

    df_free(sdf);
    free_all();
    return 0;
}
