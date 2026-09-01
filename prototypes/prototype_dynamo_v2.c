/* prototype_dynamo_v2.c — centroid-clustering / warm-start solve spike,
 * DYNAMO/SCB schema variant.
 *
 * NOT brief-driven -- forked directly from prototype_siesta_v2.c (itself not
 * brief-driven) to answer a follow-up question after that file's own
 * findings: does the (exact vs. warm, presolve on/off, area-scoped vs.
 * global presolve-off) picture change with a much smaller per-macroregion
 * column count? DYNAMO's catalog is N_AGENTS=8/N_DWELLINGS=10 (N_HARD_ROWS=18
 * vs. Siesta's 38) and its macroregions top out around ~650 catalog rows
 * (vs. Siesta's 6,500-10,400) -- roughly an order of magnitude fewer
 * "unknown variables" per solve. Same experiment, same four solve/timing
 * variants (cold vs. warm x presolve on/off/--area-presolve-off), run
 * against DYNAMO's real data instead, to see whether problem size changes
 * which cost (presolve vs. branch-and-bound) dominates.
 *
 * Every mechanic below (AreaCandidates/macro_candidates as the sole, fixed,
 * unsampled domain; the dummy/feasibility objective for the exact tier;
 * elastic's real penalty objective; k-means over the N_HARD_ROWS-dim b
 * vectors; per-centroid LP/MIP anchors; solve_cold vs. solve_warm; the
 * --presolve-off / --area-presolve-off toggles) is unchanged from
 * prototype_siesta_v2.c -- see that file's own header for the full
 * rationale. Only the schema-specific loading layer below differs, ported
 * from prototype_dynamo.c (PMD-003/PMD-004) the same way
 * prototype_siesta_v2.c's loading layer was ported from prototype_siesta.c:
 *   - household_conf tokens are '|'-joined (CODEBOOK.md), not ','-joined.
 *   - Agent tokens are variable-length strings ("adult_F".."youth_M"), not
 *     ISTAT's fixed 3-character codes -- agent_token_index is a plain 8-way
 *     strcmp scan.
 *   - Every dwelling bucket is single-width (DWELL_SIZE_MIN[s]==MAX[s]),
 *     no ISTAT-style open-ended top bucket.
 *   - census_tract_ID (DeSO codes, e.g. "0114A0010") is read with a plain
 *     df_get_string -- always contains a letter, so skn_csv's inference
 *     never misclassifies it DF_INT the way ISTAT's all-digit IDs do.
 *   - weighted_count/prob_given_size_given_macroregion need
 *     df_get_double_lenient (DYNAMO-real-data-specific: an all-integer
 *     weighted_count column and a prob column contaminated by scientific
 *     notation in ~0.7% of rows -- see that function's own comment, ported
 *     verbatim from prototype_dynamo.c where it was found and fixed).
 */
#define SKN_CSV_IMPLEMENTATION
#define SKN_LOG_IMPLEMENTATION
#define SKN_DF_IMPLEMENTATION
#include "../deps/ursula/df/skn_df.h"
#include "interfaces/highs_c_api.h"
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- dimension constants (PMD-003 §1) ---- */
#define MAX_ID        64
#define MAX_CONF    2048
#define MAX_TOKENS   512
#define N_AGENTS       8
#define N_DWELLINGS   10
#define N_HARD_ROWS (N_AGENTS + N_DWELLINGS)

static const char *agent_names[N_AGENTS] = {
    "adult_F", "adult_M", "child_F", "child_M",
    "senior_F", "senior_M", "youth_F", "youth_M",
};
static const char *dwell_names[N_DWELLINGS] = {
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"
};
static const int DWELL_SIZE_MIN[N_DWELLINGS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
static const int DWELL_SIZE_MAX[N_DWELLINGS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

/* Real national (Sweden) data (see prototypes/data/) -- overridable via
 * --config-path/--census-path, same convention as prototype_siesta_v2.c. */
#define HH_CONFIG_PATH "prototypes/data/household_config_dynamo_real.csv"
#define CENSUS_PATH    "prototypes/data/census_tracts_dynamo_real.csv"

/* ---- status classification (PM-PROTO-003-A §3, ported unchanged) ---- */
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

static int status_excluded(TractStatus s)
{
    return s == STATUS_FICTITIOUS || s == STATUS_NO_DWELLINGS || s == STATUS_INVALID_VALUES;
}
static int status_trivial(TractStatus s)
{
    return s == STATUS_TRIVIAL_SINGLE || s == STATUS_TRIVIAL_SINGLES_ONLY;
}
static int status_ladder(TractStatus s)
{
    return s == STATUS_VALID || s == STATUS_POPULATION_OVER || s == STATUS_POPULATION_UNDER;
}

/* ---- data (ported unchanged from prototype_siesta.c) ---- */
typedef struct {
    char tract_id[MAX_ID];
    int  macroregional_id;
    int  agents[N_AGENTS];
    int  dwellings[N_DWELLINGS];
} CensusTract;

static CensusTract *tracts = NULL;
static int          n_areas = 0;
static int         *tract_status = NULL;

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

typedef struct {
    int  idx;
    char conf[MAX_CONF];
} ExtraEntry;

static ExtraEntry *extras     = NULL;
static int         n_extras   = 0;
static int         extras_cap = 0;

typedef struct {
    int    idx;
    int    macroregional_id;   /* -1 for extras */
    char   household_conf[MAX_CONF];
    int    size_index;
    int    n_tokens;
    double weighted_count;
    double prob;
    int    agents[N_AGENTS];
    int    is_extra;
} Motif;

static Motif *motifs   = NULL;
static int    n_motifs = 0;

/* ---- sparse per-area allocation storage (PM-PROTO-002-G's design, ported
 * only far enough to hold the trivial forced pass's results -- this file
 * doesn't write the ladder's own results back into it, see file header). */
typedef struct {
    int32_t  size;
    int32_t  capacity;
    int32_t *household_type_indices;
    int32_t *household_type_count;
} AreaSparse;

static AreaSparse *area_sparse   = NULL;
static int        *area_feasible = NULL;

typedef struct { int id; } MacroGroup;
static MacroGroup *macro_groups   = NULL;
static int          n_macro_groups = 0;

/* Fixed per-macroregion candidate domain -- exactly PM-PROTO-002-J's
 * validity_candidates / prototype_siesta.c's macro_candidates. THE ONLY
 * domain used anywhere in this file (no Tier-1 sampling, see file header). */
typedef struct {
    int32_t  size;
    int32_t *indices;
} AreaCandidates;

static AreaCandidates *macro_candidates = NULL; /* size n_macro_groups */

static int *ladder_areas   = NULL;
static int  n_ladder_areas = 0;

static int    *filter_idx_buf = NULL; /* size n_motifs, load-time scratch only */

static double g_mip_rel_gap     = 0.01;   /* prototype_siesta.c's tuned default */
static double g_highs_time_limit = 30.0;  /* per-solve safety net -- see file header */
static double g_elastic_penalty  = 1e4;
/* --presolve-off (diagnostic, added post-1000-tract-run): the full-scale
 * benchmark showed mip_nodes<=1 for 98.3% of areas and near-zero warm LP
 * iteration counts, yet total time spread from 8ms to 35s on same-size
 * models -- i.e. neither B&B search nor simplex re-optimization (the part
 * warm-starting actually accelerates) explains the variance. Leading
 * hypothesis: HiGHS's presolve, which reruns from scratch on every
 * Highs_run call regardless of the basis handed in, and whose cost depends
 * on the specific row bounds (bound-propagation/probing), not just model
 * size. This flag tests that directly. */
static int    g_presolve_off = 0;
/* --area-presolve-off: narrower than --presolve-off -- keeps presolve ON for
 * the k anchor solves (paid once per centroid, as before) but OFF for every
 * per-area warm re-solve (both the LP relaxation and the MIP, including any
 * elastic escalation). Isolates the specific question "does warm-starting
 * help once we stop re-paying presolve on every area, while still letting
 * the anchor itself benefit from a fully presolved basis?" -- distinct from
 * --presolve-off, which disables it everywhere (anchors, area solves, and
 * the cold baseline) and answers a different question. NOTE: this is not
 * guaranteed sound the way the same-b*-only-RHS-changes warm start is --
 * presolve doesn't just re-solve the same problem faster, it REDUCES it
 * (fixes/removes columns, tightens bounds) in a way specific to whatever b*
 * it was given. HiGHS translates the resulting basis back to original-
 * problem space, so reusing it is API-legal, but it's a basis shaped by a
 * different (reduced) model than the one the area solve, un-presolved, will
 * actually see -- worth testing empirically rather than assuming it helps. */
static int    g_area_presolve_off = 0;

/* Slack columns' lower bound is always 0 regardless of status/elastic flavor
 * -- Highs_changeColsBoundsBySet needs an explicit array, not NULL. */
static const double zero_slack_lower[2 * N_HARD_ROWS] = {0};

/* ==================================================================== */
/* ---- helpers: tokens, canonicalization, agent parsing (ported unchanged) ---- */

static int cmp_token(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* '|'-joined (CODEBOOK.md), not ','-joined -- see file header. */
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
            fprintf(stderr, "FATAL: canonicalize_conf: too many tokens in '%s' (max %d)\n", raw, MAX_TOKENS);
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

/* Maps "adult_F".."youth_M" to 0..7 (agent_names' own order) -- plain 8-way
 * strcmp scan, no numeric decode possible for variable-length string tokens. */
static int agent_token_index(const char *tok)
{
    for (int a = 0; a < N_AGENTS; a++)
        if (strcmp(tok, agent_names[a]) == 0) return a;
    return -1;
}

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

/* size_label is a plain integer string "1".."10" here -- no "6+" bucket. */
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
/* ---- loading (ported unchanged from prototype_siesta.c) ---- */

static int df_col_index(const DataFrame *df, const char *name)
{
    for (int i = 0; i < df->col_count; i++)
        if (strcmp(df->names[i], name) == 0) return i;
    return -1;
}

static void df_get_string_lenient(const DataFrame *df, const char *name,
                                  char out_buf[][MAX_ID], int row_count)
{
    int idx = df_col_index(df, name);
    if (idx < 0) { fprintf(stderr, "FATAL: column '%s' not found\n", name); exit(1); }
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

/* Reads column `name` into out_buf as doubles regardless of whether skn_csv's
 * type inference classified it DF_DOUBLE, DF_INT, or DF_STRING -- DYNAMO's
 * real weighted_count column is always a bare integer (DF_INT, would hard-
 * exit a plain df_get_double) and prob_given_size_given_macroregion has
 * ~0.7% of rows in scientific notation (demotes the whole column to
 * DF_STRING; strtod, unlike skn_csv's inference, understands exponents).
 * Ported verbatim from prototype_dynamo.c, where both were found running
 * against the real (not fixture) data. */
static void df_get_double_lenient(const DataFrame *df, const char *name,
                                  double *out_buf, int row_count)
{
    int idx = df_col_index(df, name);
    if (idx < 0) { fprintf(stderr, "FATAL: column '%s' not found\n", name); exit(1); }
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
        free(label_buf); free(wcnt_buf); free(prob_buf);
        df_free(df);
        return 1;
    }
    df_get_string_lenient(df, "size_label", label_buf, n_catalog);
    df_get_double_lenient(df, "weighted_count", wcnt_buf, n_catalog);
    df_get_double_lenient(df, "prob_given_size_given_macroregion", prob_buf, n_catalog);

    catalog_max_idx = 0;
    for (int i = 0; i < n_catalog; i++) {
        catalog[i].idx              = idx_col.data[i];
        catalog[i].macroregional_id = macro_col.data[i];
        canonicalize_conf(conf_col.data[i], catalog[i].conf, sizeof(catalog[i].conf));
        catalog[i].size_index = parse_size_label(label_buf[i]);
        if (catalog[i].size_index < 0) {
            fprintf(stderr, "FATAL: catalog row %d (idx=%d) has an out-of-range size_label '%s'\n",
                    i, catalog[i].idx, label_buf[i]);
            exit(1);
        }
        catalog[i].n_tokens       = count_tokens(catalog[i].conf);
        catalog[i].weighted_count = wcnt_buf[i];
        catalog[i].prob           = prob_buf[i];
        parse_agents(catalog[i].conf, catalog[i].agents);
        if (catalog[i].idx > catalog_max_idx) catalog_max_idx = catalog[i].idx;
    }
    free(label_buf); free(wcnt_buf); free(prob_buf);
    df_free(df);
    return 0;
}

/* census_tract_ID (DeSO codes, e.g. "0114A0010") always contains exactly one
 * letter, so skn_csv's inference always classifies this column DF_STRING --
 * unlike ISTAT's all-digit IDs, no raw-byte fallback is needed here (see
 * file header). */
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

static int get_or_create_conf_pos(const char *canon_conf)
{
    for (int i = 0; i < n_catalog; i++)
        if (strcmp(catalog[i].conf, canon_conf) == 0) return i;
    for (int e = 0; e < n_extras; e++)
        if (strcmp(extras[e].conf, canon_conf) == 0) return n_catalog + e;

    if (n_extras >= extras_cap) {
        fprintf(stderr, "FATAL: extra-config registry exhausted (%d slots)\n", extras_cap);
        exit(1);
    }
    strncpy(extras[n_extras].conf, canon_conf, MAX_CONF - 1);
    extras[n_extras].conf[MAX_CONF - 1] = '\0';
    extras[n_extras].idx = catalog_max_idx + 1 + n_extras;
    int pos = n_catalog + n_extras;
    n_extras++;
    return pos;
}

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
                fprintf(stderr, "FATAL: trivial_single composition too long for tract '%s'\n", tracts[t].tract_id);
                exit(1);
            }
            if (any) raw[used++] = '|';
            memcpy(raw + used, agent_names[a], len);
            used += len;
            raw[used] = '\0';
            any = 1;
        }
    }
    if (!any) { area_sparse_alloc_exact(&area_sparse[t], 0); return; }

    char canon[MAX_CONF];
    canonicalize_conf(raw, canon, sizeof(canon));
    int pos = get_or_create_conf_pos(canon);

    area_sparse_alloc_exact(&area_sparse[t], 1);
    area_sparse[t].household_type_indices[0] = pos;
    area_sparse[t].household_type_count[0]   = 1;
}

static void solve_trivial_singles_only(int t)
{
    int32_t pos_buf[N_AGENTS];
    int32_t cnt_buf[N_AGENTS];
    int     n = 0;
    for (int a = 0; a < N_AGENTS; a++) {
        int count = tracts[t].agents[a];
        if (count <= 0) continue;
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

static void finalize_motifs(void)
{
    n_motifs = n_catalog + n_extras;
    motifs = (Motif *)calloc((size_t)n_motifs, sizeof(Motif));
    if (!motifs) { fprintf(stderr, "Out of memory allocating %d motifs\n", n_motifs); exit(1); }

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
        motifs[i].macroregional_id = -1;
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

/* Tier 2/3's unrestricted domain -- macroregion match only, extras excluded.
 * THE ONLY domain this file ever solves against (see file header). */
static int build_macro_only_candidates(int macro_id, int *out_idx)
{
    int n = 0;
    for (int f = 0; f < n_motifs; f++)
        if (!motifs[f].is_extra && motifs[f].macroregional_id == macro_id)
            out_idx[n++] = f;
    return n;
}

static int build_macro_candidates(void)
{
    macro_candidates = (AreaCandidates *)calloc((size_t)n_macro_groups, sizeof(AreaCandidates));
    if (!macro_candidates) { fprintf(stderr, "Out of memory allocating macro_candidates\n"); return 1; }
    for (int g = 0; g < n_macro_groups; g++) {
        int n = build_macro_only_candidates(macro_groups[g].id, filter_idx_buf);
        macro_candidates[g].size    = n;
        macro_candidates[g].indices = (int32_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
        if (!macro_candidates[g].indices) {
            fprintf(stderr, "Out of memory allocating macro_candidates[%d]\n", g);
            return 1;
        }
        for (int i = 0; i < n; i++) macro_candidates[g].indices[i] = (int32_t)filter_idx_buf[i];
    }
    return 0;
}

static void log_stderr(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* ==================================================================== */
/* ---- dummy-objective (feasibility-only) model construction, shared by
 * both the persistent "warm" group models and the "cold" from-scratch
 * baseline -- see file header on why both use the exact same domain. ----
 *
 * Column layout: [0, n_subset) = x_c (household-type counts), then
 * N_HARD_ROWS "shortfall" slacks, then N_HARD_ROWS "excess" slacks.
 * Row layout: N_HARD_ROWS hard equality rows only (no t_c abs-value rows --
 * dummy objective always, ported from prototype_siesta.c's
 * --phase1-dummy-objective path, ALWAYS on here, not just Phase 1: this
 * file never does Phase 2/MCMC refinement, see file header). Status
 * conditions which side of which dwelling row's slack is unconditionally
 * free (population_over's excess, population_under's shortfall, per
 * PM-PROTO-003-A §6); elastic additionally frees every otherwise-pinned
 * side at a cost of elastic_penalty instead of the hard pin. */
typedef struct {
    double *col_cost;
    double *col_lower;
    double *col_upper;
    int    *integrality;   /* MIP flavor: x_c integer, slacks continuous */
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
} ModelScratch;

static ModelScratch ms;
static int *integrality_lp_buf = NULL; /* all-continuous, shared across every group's lp_highs */

static int max_n_subset  = 0;
static int max_num_col   = 0; /* max_n_subset + 2*N_HARD_ROWS */
static size_t max_nnz    = 0;

/* Fills col_upper/col_cost for the 2*N_HARD_ROWS slack columns only, per
 * status/elastic flavor -- pure function, no HiGHS calls, shared by both
 * model-array construction (fresh build) and persistent-instance
 * reconfiguration (Highs_changeColsBoundsBySet/CostBySet). */
static void slack_flavor(TractStatus status, int elastic,
                         double col_upper_slack[2 * N_HARD_ROWS],
                         double col_cost_slack[2 * N_HARD_ROWS])
{
    for (int r = 0; r < N_HARD_ROWS; r++) {
        int free_minus = 0, free_plus = 0;
        if (r >= N_AGENTS) {
            if (status == STATUS_POPULATION_OVER)  free_plus  = 1;
            if (status == STATUS_POPULATION_UNDER) free_minus = 1;
        }
        col_upper_slack[r]              = (free_minus || elastic) ? 1e30 : 0.0;
        col_cost_slack[r]               = free_minus ? 0.0 : (elastic ? g_elastic_penalty : 0.0);
        col_upper_slack[N_HARD_ROWS + r] = (free_plus || elastic) ? 1e30 : 0.0;
        col_cost_slack[N_HARD_ROWS + r]  = free_plus ? 0.0 : (elastic ? g_elastic_penalty : 0.0);
    }
}

/* Builds the full model into `ms` (col_cost/lower/upper/integrality,
 * row_lower/upper, CSC matrix) for the given domain, status/elastic flavor
 * and target b (agent_targets/dwellings). Reused for every group's initial
 * structure AND every cold from-scratch solve. */
static void build_model_arrays(const int32_t *motif_indices, int n_subset,
                               TractStatus status, int elastic,
                               const int agent_targets[N_AGENTS], const int dwellings[N_DWELLINGS],
                               int *out_num_col, int *out_num_row, int *out_nnz)
{
    int num_col = n_subset + 2 * N_HARD_ROWS;
    int num_row = N_HARD_ROWS;
    int slack_minus_base = n_subset;
    int slack_plus_base  = n_subset + N_HARD_ROWS;

    for (int c = 0; c < n_subset; c++) {
        ms.col_lower[c] = 0.0;
        ms.col_upper[c] = 1e30;
        ms.integrality[c] = (int)kHighsVarTypeInteger;
        ms.col_cost[c] = 0.0;
    }

    double col_upper_slack[2 * N_HARD_ROWS], col_cost_slack[2 * N_HARD_ROWS];
    slack_flavor(status, elastic, col_upper_slack, col_cost_slack);
    for (int r = 0; r < N_HARD_ROWS; r++) {
        int sm = slack_minus_base + r, sp = slack_plus_base + r;
        ms.integrality[sm] = ms.integrality[sp] = (int)kHighsVarTypeContinuous;
        ms.col_lower[sm] = ms.col_lower[sp] = 0.0;
        ms.col_upper[sm] = col_upper_slack[r];
        ms.col_cost[sm]  = col_cost_slack[r];
        ms.col_upper[sp] = col_upper_slack[N_HARD_ROWS + r];
        ms.col_cost[sp]  = col_cost_slack[N_HARD_ROWS + r];
    }

    int nnz = 0;
    for (int a = 0; a < N_AGENTS; a++) {
        ms.row_lower[a] = ms.row_upper[a] = (double)agent_targets[a];
        for (int c = 0; c < n_subset; c++) {
            int f = motif_indices[c];
            if (motifs[f].agents[a]) {
                ms.a_row[nnz] = a; ms.a_col[nnz] = c; ms.a_val[nnz] = (double)motifs[f].agents[a];
                nnz++;
            }
        }
    }
    for (int s = 0; s < N_DWELLINGS; s++) {
        int r = N_AGENTS + s;
        ms.row_lower[r] = ms.row_upper[r] = (double)dwellings[s];
        for (int c = 0; c < n_subset; c++) {
            int f = motif_indices[c];
            if (motifs[f].size_index == s) {
                ms.a_row[nnz] = r; ms.a_col[nnz] = c; ms.a_val[nnz] = 1.0;
                nnz++;
            }
        }
    }
    for (int r = 0; r < N_HARD_ROWS; r++) {
        int sm = slack_minus_base + r, sp = slack_plus_base + r;
        ms.a_row[nnz] = r; ms.a_col[nnz] = sm; ms.a_val[nnz] =  1.0; nnz++;
        ms.a_row[nnz] = r; ms.a_col[nnz] = sp; ms.a_val[nnz] = -1.0; nnz++;
    }

    for (int c = 0; c < num_col; c++) ms.col_count[c] = 0;
    for (int k = 0; k < nnz; k++) ms.col_count[ms.a_col[k]]++;
    ms.a_start[0] = 0;
    for (int c = 0; c < num_col; c++) ms.a_start[c + 1] = ms.a_start[c] + ms.col_count[c];
    for (int c = 0; c < num_col; c++) ms.fill_pos[c] = ms.a_start[c];
    for (int k = 0; k < nnz; k++) {
        int col = ms.a_col[k];
        int pos = ms.fill_pos[col]++;
        ms.a_index[pos] = ms.a_row[k];
        ms.a_value[pos] = ms.a_val[k];
    }

    *out_num_col = num_col;
    *out_num_row = num_row;
    *out_nnz     = nnz;
}

/* ==================================================================== */
/* ---- k-means over N_HARD_ROWS-dim right-hand-side vectors (b) ---- */

static void kmeans(double (*points)[N_HARD_ROWS], int n_points, int k,
                   double (*centroids)[N_HARD_ROWS])
{
    if (k > n_points) k = n_points;
    if (k <= 0) return;

    int *idx = (int *)malloc((size_t)n_points * sizeof(int));
    for (int i = 0; i < n_points; i++) idx[i] = i;
    for (int i = n_points - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
    for (int c = 0; c < k; c++)
        memcpy(centroids[c], points[idx[c]], sizeof(double) * N_HARD_ROWS);
    free(idx);

    int    *assign = (int *)malloc((size_t)n_points * sizeof(int));
    double *sum     = (double *)malloc((size_t)k * N_HARD_ROWS * sizeof(double));
    int    *cnt     = (int *)malloc((size_t)k * sizeof(int));
    if (!assign || !sum || !cnt) { fprintf(stderr, "Out of memory in kmeans\n"); exit(1); }

    for (int p = 0; p < n_points; p++) assign[p] = -1;

    for (int iter = 0; iter < 25; iter++) {
        int changed = 0;
        for (int p = 0; p < n_points; p++) {
            int best = 0;
            double best_d = INFINITY;
            for (int c = 0; c < k; c++) {
                double d = 0.0;
                for (int dd = 0; dd < N_HARD_ROWS; dd++) {
                    double diff = points[p][dd] - centroids[c][dd];
                    d += diff * diff;
                }
                if (d < best_d) { best_d = d; best = c; }
            }
            if (assign[p] != best) { assign[p] = best; changed = 1; }
        }

        memset(sum, 0, (size_t)k * N_HARD_ROWS * sizeof(double));
        memset(cnt, 0, (size_t)k * sizeof(int));
        for (int p = 0; p < n_points; p++) {
            int c = assign[p];
            cnt[c]++;
            for (int dd = 0; dd < N_HARD_ROWS; dd++) sum[c * N_HARD_ROWS + dd] += points[p][dd];
        }
        for (int c = 0; c < k; c++)
            if (cnt[c] > 0)
                for (int dd = 0; dd < N_HARD_ROWS; dd++)
                    centroids[c][dd] = sum[c * N_HARD_ROWS + dd] / cnt[c];

        if (!changed) break;
    }

    free(assign); free(sum); free(cnt);
}

/* ==================================================================== */
/* ---- anchors: one LP-relaxation basis+solution per centroid, per
 * (status, elastic) flavor ---- */

typedef struct {
    int    *col_status; /* size num_col */
    int    *row_status; /* size num_row (== N_HARD_ROWS) */
    double *col_value;  /* size num_col */
} Anchor;

static void anchor_alloc(Anchor *an, int num_col, int num_row)
{
    an->col_status = (int *)malloc((size_t)num_col * sizeof(int));
    an->row_status = (int *)malloc((size_t)num_row * sizeof(int));
    an->col_value  = (double *)malloc((size_t)num_col * sizeof(double));
}
static void anchor_free(Anchor *an)
{
    free(an->col_status); free(an->row_status); free(an->col_value);
}

/* Solves the LP relaxation cold (fresh logical basis) at row bounds `b`,
 * under whatever column flavor `highs` is currently configured for, and
 * stores the resulting basis+solution into *an. Used only for the k
 * per-bucket anchors -- cheap, few calls per bucket. */
static void solve_anchor(void *highs, const double b[N_HARD_ROWS], int num_col, Anchor *an)
{
    double lower[N_HARD_ROWS], upper[N_HARD_ROWS];
    for (int r = 0; r < N_HARD_ROWS; r++) lower[r] = upper[r] = b[r];
    Highs_setLogicalBasis(highs);
    Highs_changeRowsBoundsByRange(highs, 0, N_HARD_ROWS - 1, lower, upper);
    Highs_run(highs);
    Highs_getBasis(highs, an->col_status, an->row_status);
    Highs_getSolution(highs, an->col_value, NULL, NULL, NULL);
    (void)num_col;
}

/* ==================================================================== */
/* ---- benchmark bookkeeping ---- */

typedef struct {
    int         area_idx;
    char        tract_id[MAX_ID];
    int         macro_id;
    TractStatus status;
    int         n_subset;
    int         outcome; /* 0=exact 1=elastic 2=infeasible(unexpected) */
    double      violation_l1;

    int     warm_lp_iters;
    double  warm_lp_ms;
    int64_t warm_mip_nodes;
    double  warm_mip_ms;

    int         used_elastic;
    int         warm_elastic_lp_iters;
    double      warm_elastic_lp_ms;
    int64_t     warm_elastic_mip_nodes;
    double      warm_elastic_mip_ms;

    int64_t cold_exact_nodes;
    double  cold_exact_ms;
    int64_t cold_elastic_nodes;
    double  cold_elastic_ms;
} BenchRow;

static BenchRow *bench_rows = NULL;
static int       n_bench = 0;

/* Runs the MIP fresh (Highs_create/passMip/run/destroy every call) --
 * exactly prototype_siesta.c's solve_subset_residual behavior, the "no
 * caching at all" baseline. Returns 1 if a usable (optimal or feasible-at-
 * time-limit) solution was found. */
static int solve_cold(const int32_t *motif_indices, int n_subset, TractStatus status,
                      const int agent_targets[N_AGENTS], const int dwellings[N_DWELLINGS],
                      int elastic, int64_t *nodes_out, double *ms_out)
{
    int num_col, num_row, nnz;
    build_model_arrays(motif_indices, n_subset, status, elastic, agent_targets, dwellings,
                       &num_col, &num_row, &nnz);

    double t0 = now_ms();
    void *highs = Highs_create();
    Highs_setBoolOptionValue(highs, "output_flag", 0);
    if (g_presolve_off) Highs_setStringOptionValue(highs, "presolve", "off");
    if (g_highs_time_limit > 0.0) Highs_setDoubleOptionValue(highs, "time_limit", g_highs_time_limit);
    Highs_setDoubleOptionValue(highs, "mip_rel_gap", g_mip_rel_gap);
    Highs_passMip(highs, num_col, num_row, nnz, kHighsMatrixFormatColwise, kHighsObjSenseMinimize, 0.0,
                 ms.col_cost, ms.col_lower, ms.col_upper, ms.row_lower, ms.row_upper,
                 ms.a_start, ms.a_index, ms.a_value, ms.integrality);
    Highs_run(highs);
    double elapsed = now_ms() - t0;

    HighsInt model_status = Highs_getModelStatus(highs);
    int ok = 0;
    if (model_status == kHighsModelStatusOptimal) {
        ok = 1;
    } else if (model_status == kHighsModelStatusTimeLimit) {
        HighsInt sol_status = kHighsSolutionStatusNone;
        Highs_getIntInfoValue(highs, "primal_solution_status", &sol_status);
        ok = (sol_status == kHighsSolutionStatusFeasible);
    }
    int64_t nodes = 0;
    Highs_getInt64InfoValue(highs, "mip_node_count", &nodes);
    Highs_destroy(highs);

    if (nodes_out) *nodes_out = nodes;
    if (ms_out) *ms_out = elapsed;
    return ok;
}

/* One area, warm path: nearest-centroid lookup, LP warm re-solve, MIP warm
 * solve; escalates to elastic (from the elastic anchor set) on failure. */
static void solve_warm(void *lp_highs, void *mip_highs, int num_col,
                       const Anchor *exact_anchors, const Anchor *elastic_anchors,
                       double (*centroids)[N_HARD_ROWS], int k,
                       int n_subset, TractStatus status,
                       const int agent_targets[N_AGENTS], const int dwellings[N_DWELLINGS],
                       BenchRow *row)
{
    double b[N_HARD_ROWS];
    for (int a = 0; a < N_AGENTS; a++) b[a] = (double)agent_targets[a];
    for (int s = 0; s < N_DWELLINGS; s++) b[N_AGENTS + s] = (double)dwellings[s];

    int nearest = 0;
    double best_d = INFINITY;
    for (int c = 0; c < k; c++) {
        double d = 0.0;
        for (int dd = 0; dd < N_HARD_ROWS; dd++) {
            double diff = b[dd] - centroids[c][dd];
            d += diff * diff;
        }
        if (d < best_d) { best_d = d; nearest = c; }
    }

    double lower[N_HARD_ROWS], upper[N_HARD_ROWS];
    for (int r = 0; r < N_HARD_ROWS; r++) lower[r] = upper[r] = b[r];

    /* --- exact tier, warm-started from the nearest centroid's exact anchor --- */
    double t0 = now_ms();
    Highs_setBasis(lp_highs, exact_anchors[nearest].col_status, exact_anchors[nearest].row_status);
    Highs_changeRowsBoundsByRange(lp_highs, 0, N_HARD_ROWS - 1, lower, upper);
    Highs_run(lp_highs);
    row->warm_lp_ms = now_ms() - t0;
    HighsInt lp_iters = 0;
    Highs_getIntInfoValue(lp_highs, "simplex_iteration_count", &lp_iters);
    row->warm_lp_iters = (int)lp_iters;

    static int    *lp_col_status = NULL, *lp_row_status = NULL;
    static double *lp_col_value  = NULL;
    static int alloc_num_col = 0;
    if (num_col > alloc_num_col) {
        free(lp_col_status); free(lp_row_status); free(lp_col_value);
        lp_col_status = (int *)malloc((size_t)num_col * sizeof(int));
        lp_row_status = (int *)malloc((size_t)N_HARD_ROWS * sizeof(int));
        lp_col_value  = (double *)malloc((size_t)num_col * sizeof(double));
        alloc_num_col = num_col;
    }
    Highs_getBasis(lp_highs, lp_col_status, lp_row_status);
    Highs_getSolution(lp_highs, lp_col_value, NULL, NULL, NULL);

    double t1 = now_ms();
    Highs_setBasis(mip_highs, lp_col_status, lp_row_status);
    Highs_setSolution(mip_highs, lp_col_value, NULL, NULL, NULL);
    Highs_changeRowsBoundsByRange(mip_highs, 0, N_HARD_ROWS - 1, lower, upper);
    Highs_run(mip_highs);
    row->warm_mip_ms = now_ms() - t1;
    int64_t mip_nodes = 0;
    Highs_getInt64InfoValue(mip_highs, "mip_node_count", &mip_nodes);
    row->warm_mip_nodes = mip_nodes;

    HighsInt model_status = Highs_getModelStatus(mip_highs);
    int exact_ok = 0;
    if (model_status == kHighsModelStatusOptimal) {
        exact_ok = 1;
    } else if (model_status == kHighsModelStatusTimeLimit) {
        HighsInt sol_status = kHighsSolutionStatusNone;
        Highs_getIntInfoValue(mip_highs, "primal_solution_status", &sol_status);
        exact_ok = (sol_status == kHighsSolutionStatusFeasible);
    }

    int slack_minus_base = n_subset, slack_plus_base = n_subset + N_HARD_ROWS;
    double *final_col_value = NULL;

    if (exact_ok) {
        row->outcome = 0;
        row->used_elastic = 0;
        static double *mip_col_value = NULL;
        static int mip_alloc = 0;
        if (num_col > mip_alloc) { free(mip_col_value); mip_col_value = (double *)malloc((size_t)num_col * sizeof(double)); mip_alloc = num_col; }
        Highs_getSolution(mip_highs, mip_col_value, NULL, NULL, NULL);
        final_col_value = mip_col_value;
    } else {
        row->used_elastic = 1;

        /* BUG FIX (found via smoke test): the elastic anchor's basis was
         * being fed into lp_highs/mip_highs while their column bounds/costs
         * were still configured for the EXACT flavor (pinned-zero slacks on
         * non-free sides) -- a mismatched model that can genuinely come
         * back infeasible even though elastic mode (all slacks free) can
         * never actually be infeasible (x_c=0, slack_plus=target is always
         * a feasible point). Must reconfigure both instances to elastic
         * flavor before running, same as main()'s bucket-level setup does
         * for the anchor solves themselves. */
        double col_upper_slack[2 * N_HARD_ROWS], col_cost_slack[2 * N_HARD_ROWS];
        slack_flavor(status, 1, col_upper_slack, col_cost_slack);
        int slack_set[2 * N_HARD_ROWS];
        for (int r = 0; r < 2 * N_HARD_ROWS; r++) slack_set[r] = n_subset + r;
        Highs_changeColsBoundsBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
        Highs_changeColsCostBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);
        Highs_changeColsBoundsBySet(mip_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
        Highs_changeColsCostBySet(mip_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);

        double t2 = now_ms();
        Highs_setBasis(lp_highs, elastic_anchors[nearest].col_status, elastic_anchors[nearest].row_status);
        Highs_changeRowsBoundsByRange(lp_highs, 0, N_HARD_ROWS - 1, lower, upper);
        Highs_run(lp_highs);
        row->warm_elastic_lp_ms = now_ms() - t2;
        HighsInt e_lp_iters = 0;
        Highs_getIntInfoValue(lp_highs, "simplex_iteration_count", &e_lp_iters);
        row->warm_elastic_lp_iters = (int)e_lp_iters;
        Highs_getBasis(lp_highs, lp_col_status, lp_row_status);
        Highs_getSolution(lp_highs, lp_col_value, NULL, NULL, NULL);

        double t3 = now_ms();
        Highs_setBasis(mip_highs, lp_col_status, lp_row_status);
        Highs_setSolution(mip_highs, lp_col_value, NULL, NULL, NULL);
        Highs_changeRowsBoundsByRange(mip_highs, 0, N_HARD_ROWS - 1, lower, upper);
        Highs_run(mip_highs);
        row->warm_elastic_mip_ms = now_ms() - t3;
        int64_t e_nodes = 0;
        Highs_getInt64InfoValue(mip_highs, "mip_node_count", &e_nodes);
        row->warm_elastic_mip_nodes = e_nodes;

        HighsInt e_status = Highs_getModelStatus(mip_highs);
        int elastic_ok = (e_status == kHighsModelStatusOptimal);
        if (!elastic_ok && e_status == kHighsModelStatusTimeLimit) {
            HighsInt sol_status = kHighsSolutionStatusNone;
            Highs_getIntInfoValue(mip_highs, "primal_solution_status", &sol_status);
            elastic_ok = (sol_status == kHighsSolutionStatusFeasible);
        }
        row->outcome = elastic_ok ? 1 : 2;
        if (elastic_ok) {
            static double *e_col_value = NULL;
            static int e_alloc = 0;
            if (num_col > e_alloc) { free(e_col_value); e_col_value = (double *)malloc((size_t)num_col * sizeof(double)); e_alloc = num_col; }
            Highs_getSolution(mip_highs, e_col_value, NULL, NULL, NULL);
            final_col_value = e_col_value;
        }
        if (row->outcome == 2)
            log_stderr("Warning: area '%s' infeasible even at elastic tier (unexpected)\n", row->tract_id);
    }

    if (final_col_value) {
        double v = 0.0;
        for (int r = 0; r < N_HARD_ROWS; r++) {
            double sm = final_col_value[slack_minus_base + r];
            double sp = final_col_value[slack_plus_base + r];
            v += fabs(sp - sm);
        }
        row->violation_l1 = v;
    }
}

/* ==================================================================== */

int main(int argc, char **argv)
{
    unsigned seed = (unsigned)time(NULL);
    int    n_sample = 1000;
    int    kmeans_k = 10;
    const char *config_path = HH_CONFIG_PATH;
    const char *census_path = CENSUS_PATH;
    const char *report_path = "prototype_dynamo_v2_report.csv";
    int    verbose = 0;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "--verbose") == 0) verbose = 1;
        else if (strcmp(argv[i], "--seed")            == 0 && i + 1 < argc) seed            = (unsigned)atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-sample")        == 0 && i + 1 < argc) n_sample        = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kmeans-k")        == 0 && i + 1 < argc) kmeans_k        = atoi(argv[++i]);
        else if (strcmp(argv[i], "--config-path")     == 0 && i + 1 < argc) config_path     = argv[++i];
        else if (strcmp(argv[i], "--census-path")     == 0 && i + 1 < argc) census_path     = argv[++i];
        else if (strcmp(argv[i], "--report-out")      == 0 && i + 1 < argc) report_path     = argv[++i];
        else if (strcmp(argv[i], "--elastic-penalty") == 0 && i + 1 < argc) g_elastic_penalty  = atof(argv[++i]);
        else if (strcmp(argv[i], "--mip-rel-gap")     == 0 && i + 1 < argc) g_mip_rel_gap      = atof(argv[++i]);
        else if (strcmp(argv[i], "--highs-time-limit")== 0 && i + 1 < argc) g_highs_time_limit = atof(argv[++i]);
        else if (strcmp(argv[i], "--presolve-off")    == 0) g_presolve_off = 1;
        else if (strcmp(argv[i], "--area-presolve-off") == 0) g_area_presolve_off = 1;
        else {
            fprintf(stderr,
                   "Unknown or malformed argument: %s\n"
                   "Usage: %s [--verbose] [--seed N] [--n-sample N] [--kmeans-k N] "
                   "[--config-path PATH] [--census-path PATH] [--report-out PATH] "
                   "[--presolve-off] [--area-presolve-off] "
                   "[--elastic-penalty N] [--mip-rel-gap N] [--highs-time-limit SECONDS]\n",
                   argv[i], argv[0]);
            return 1;
        }
    }

    srand(seed);

    double t_load = now_ms();
    log_stderr("Loading household config catalog from '%s'...\n", config_path);
    if (load_catalog(config_path) != 0) return 1;
    log_stderr("  -> %d catalog rows (%.0fms)\n", n_catalog, now_ms() - t_load);

    t_load = now_ms();
    log_stderr("Loading census tracts from '%s'...\n", census_path);
    if (load_tracts(census_path) != 0) { free(catalog); return 1; }
    log_stderr("  -> %d census tracts (%.0fms)\n", n_areas, now_ms() - t_load);

    tract_status  = (int *)calloc((size_t)n_areas, sizeof(int));
    area_sparse   = (AreaSparse *)calloc((size_t)n_areas, sizeof(AreaSparse));
    area_feasible = (int *)calloc((size_t)n_areas, sizeof(int));
    extras_cap = n_areas;
    extras = (ExtraEntry *)calloc((size_t)(extras_cap > 0 ? extras_cap : 1), sizeof(ExtraEntry));
    if (!tract_status || !area_sparse || !area_feasible || !extras) {
        fprintf(stderr, "Out of memory allocating per-tract state\n");
        return 1;
    }

    log_stderr("Classifying tracts + forced trivial pass...\n");
    for (int t = 0; t < n_areas; t++) {
        TractStatus st = classify_tract(t);
        tract_status[t] = (int)st;
        if (status_excluded(st)) {
            /* silently excluded, matches prototype_siesta.c */
        } else if (st == STATUS_TRIVIAL_SINGLE) {
            solve_trivial_single(t);
            area_feasible[t] = 1;
        } else if (st == STATUS_TRIVIAL_SINGLES_ONLY) {
            solve_trivial_singles_only(t);
            area_feasible[t] = 1;
        }
    }

    finalize_motifs();
    free(catalog); catalog = NULL;
    free(extras);  extras  = NULL;
    log_stderr("  -> %d motifs (%d catalog + %d extras)\n", n_motifs, n_catalog, n_motifs - n_catalog);

    if (build_macro_groups() != 0) return 1;
    log_stderr("  -> %d macroregions\n", n_macro_groups);

    ladder_areas = (int *)calloc((size_t)(n_areas > 0 ? n_areas : 1), sizeof(int));
    n_ladder_areas = 0;
    for (int t = 0; t < n_areas; t++)
        if (status_ladder((TractStatus)tract_status[t])) ladder_areas[n_ladder_areas++] = t;
    log_stderr("  -> %d ladder-eligible tracts (valid/population_over/population_under)\n", n_ladder_areas);

    filter_idx_buf = (int *)calloc((size_t)n_motifs, sizeof(int));
    if (build_macro_candidates() != 0) return 1;

    max_n_subset = 0;
    for (int g = 0; g < n_macro_groups; g++)
        if (macro_candidates[g].size > max_n_subset) max_n_subset = macro_candidates[g].size;
    max_num_col = max_n_subset + 2 * N_HARD_ROWS;
    max_nnz     = (size_t)max_n_subset * (size_t)(N_HARD_ROWS + 4) + 2 * (size_t)N_HARD_ROWS;

    ms.col_cost    = (double *)calloc((size_t)max_num_col, sizeof(double));
    ms.col_lower   = (double *)calloc((size_t)max_num_col, sizeof(double));
    ms.col_upper   = (double *)calloc((size_t)max_num_col, sizeof(double));
    ms.integrality = (int *)calloc((size_t)max_num_col, sizeof(int));
    ms.row_lower   = (double *)calloc((size_t)N_HARD_ROWS, sizeof(double));
    ms.row_upper   = (double *)calloc((size_t)N_HARD_ROWS, sizeof(double));
    ms.a_row       = (int *)calloc(max_nnz, sizeof(int));
    ms.a_col       = (int *)calloc(max_nnz, sizeof(int));
    ms.a_val       = (double *)calloc(max_nnz, sizeof(double));
    ms.a_start     = (int *)calloc((size_t)max_num_col + 1, sizeof(int));
    ms.col_count   = (int *)calloc((size_t)max_num_col, sizeof(int));
    ms.fill_pos    = (int *)calloc((size_t)max_num_col, sizeof(int));
    ms.a_index     = (int *)calloc(max_nnz, sizeof(int));
    ms.a_value     = (double *)calloc(max_nnz, sizeof(double));
    integrality_lp_buf = (int *)calloc((size_t)max_num_col, sizeof(int)); /* all zero = continuous */
    if (!ms.col_cost || !ms.col_lower || !ms.col_upper || !ms.integrality || !ms.row_lower ||
        !ms.row_upper || !ms.a_row || !ms.a_col || !ms.a_val || !ms.a_start || !ms.col_count ||
        !ms.fill_pos || !ms.a_index || !ms.a_value || !integrality_lp_buf) {
        fprintf(stderr, "Out of memory allocating model scratch\n");
        return 1;
    }
    log_stderr("  -> max n_subset=%d (max_num_col=%d, max_nnz=%zu)\n", max_n_subset, max_num_col, max_nnz);

    /* ---- sample n_sample ladder areas (Fisher-Yates over ladder_areas) ---- */
    if (n_sample > n_ladder_areas) n_sample = n_ladder_areas;
    int *sample_areas = (int *)malloc((size_t)n_sample * sizeof(int));
    {
        int *perm = (int *)malloc((size_t)n_ladder_areas * sizeof(int));
        for (int i = 0; i < n_ladder_areas; i++) perm[i] = ladder_areas[i];
        for (int i = n_ladder_areas - 1; i > 0; i--) {
            int j = rand() % (i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        for (int i = 0; i < n_sample; i++) sample_areas[i] = perm[i];
        free(perm);
    }
    log_stderr("Sampled %d ladder tracts (seed=%u) for the benchmark.\n", n_sample, seed);

    bench_rows = (BenchRow *)calloc((size_t)n_sample, sizeof(BenchRow));
    n_bench = 0;

    /* ---- process one macroregion at a time: persistent lp_highs/mip_highs,
     * bucketed by status within the region, k-means + anchors per bucket. ---- */
    for (int g = 0; g < n_macro_groups; g++) {
        int macro_id  = macro_groups[g].id;
        int n_subset  = macro_candidates[g].size;
        const int32_t *dom = macro_candidates[g].indices;
        if (n_subset == 0) continue;

        /* areas in the sample belonging to this macroregion */
        int *group_areas = (int *)malloc((size_t)n_sample * sizeof(int));
        int  n_group = 0;
        for (int i = 0; i < n_sample; i++)
            if (tracts[sample_areas[i]].macroregional_id == macro_id) group_areas[n_group++] = sample_areas[i];
        if (n_group == 0) { free(group_areas); continue; }

        log_stderr("Macroregion %d: n_subset=%d, %d sampled areas\n", macro_id, n_subset, n_group);

        int num_col = n_subset + 2 * N_HARD_ROWS;
        int num_row = N_HARD_ROWS;
        int nnz;
        int dummy_agents[N_AGENTS] = {0};
        int dummy_dwellings[N_DWELLINGS] = {0};
        build_model_arrays(dom, n_subset, STATUS_VALID, 0, dummy_agents, dummy_dwellings,
                           &num_col, &num_row, &nnz);

        void *lp_highs = Highs_create();
        Highs_setBoolOptionValue(lp_highs, "output_flag", 0);
        if (g_presolve_off) Highs_setStringOptionValue(lp_highs, "presolve", "off");
        Highs_passMip(lp_highs, num_col, num_row, nnz, kHighsMatrixFormatColwise, kHighsObjSenseMinimize, 0.0,
                     ms.col_cost, ms.col_lower, ms.col_upper, ms.row_lower, ms.row_upper,
                     ms.a_start, ms.a_index, ms.a_value, integrality_lp_buf);

        void *mip_highs = Highs_create();
        Highs_setBoolOptionValue(mip_highs, "output_flag", 0);
        if (g_presolve_off) Highs_setStringOptionValue(mip_highs, "presolve", "off");
        if (g_highs_time_limit > 0.0) Highs_setDoubleOptionValue(mip_highs, "time_limit", g_highs_time_limit);
        Highs_setDoubleOptionValue(mip_highs, "mip_rel_gap", g_mip_rel_gap);
        Highs_passMip(mip_highs, num_col, num_row, nnz, kHighsMatrixFormatColwise, kHighsObjSenseMinimize, 0.0,
                     ms.col_cost, ms.col_lower, ms.col_upper, ms.row_lower, ms.row_upper,
                     ms.a_start, ms.a_index, ms.a_value, ms.integrality);

        /* one bucket per status present among this group's sampled areas */
        TractStatus statuses[3] = {STATUS_VALID, STATUS_POPULATION_OVER, STATUS_POPULATION_UNDER};
        for (int si = 0; si < 3; si++) {
            TractStatus status = statuses[si];
            int *bucket = (int *)malloc((size_t)n_group * sizeof(int));
            int  n_bucket = 0;
            for (int i = 0; i < n_group; i++)
                if ((TractStatus)tract_status[group_areas[i]] == status) bucket[n_bucket++] = group_areas[i];
            if (n_bucket == 0) { free(bucket); continue; }

            log_stderr("  status=%s: %d areas\n", status_names[status], n_bucket);

            /* b vectors for this bucket */
            double (*points)[N_HARD_ROWS] = malloc((size_t)n_bucket * sizeof(*points));
            for (int i = 0; i < n_bucket; i++) {
                int t = bucket[i];
                for (int a = 0; a < N_AGENTS; a++) points[i][a] = (double)tracts[t].agents[a];
                for (int s = 0; s < N_DWELLINGS; s++) points[i][N_AGENTS + s] = (double)tracts[t].dwellings[s];
            }
            int k = kmeans_k < n_bucket ? kmeans_k : n_bucket;
            double (*centroids)[N_HARD_ROWS] = malloc((size_t)k * sizeof(*centroids));
            kmeans(points, n_bucket, k, centroids);

            double col_upper_slack[2 * N_HARD_ROWS], col_cost_slack[2 * N_HARD_ROWS];
            int slack_set[2 * N_HARD_ROWS];
            for (int r = 0; r < 2 * N_HARD_ROWS; r++) slack_set[r] = n_subset + r;

            /* --area-presolve-off: presolve stays on (HiGHS default) for
             * these anchor solves -- explicitly re-enabled here since a
             * prior bucket iteration in this same macro group may have
             * turned it off before its own per-area loop, below. */
            if (g_area_presolve_off) {
                Highs_setStringOptionValue(lp_highs, "presolve", "choose");
                Highs_setStringOptionValue(mip_highs, "presolve", "choose");
            }

            /* exact-flavor anchors */
            slack_flavor(status, 0, col_upper_slack, col_cost_slack);
            Highs_changeColsBoundsBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
            Highs_changeColsCostBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);
            Anchor *exact_anchors = (Anchor *)calloc((size_t)k, sizeof(Anchor));
            for (int c = 0; c < k; c++) {
                anchor_alloc(&exact_anchors[c], num_col, num_row);
                solve_anchor(lp_highs, centroids[c], num_col, &exact_anchors[c]);
            }

            /* elastic-flavor anchors */
            slack_flavor(status, 1, col_upper_slack, col_cost_slack);
            Highs_changeColsBoundsBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
            Highs_changeColsCostBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);
            Anchor *elastic_anchors = (Anchor *)calloc((size_t)k, sizeof(Anchor));
            for (int c = 0; c < k; c++) {
                anchor_alloc(&elastic_anchors[c], num_col, num_row);
                solve_anchor(lp_highs, centroids[c], num_col, &elastic_anchors[c]);
            }

            /* back to exact flavor for the area solves (solve_warm expects
             * lp_highs/mip_highs to start in exact-flavor configuration) */
            slack_flavor(status, 0, col_upper_slack, col_cost_slack);
            Highs_changeColsBoundsBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
            Highs_changeColsCostBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);
            Highs_changeColsBoundsBySet(mip_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
            Highs_changeColsCostBySet(mip_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);

            /* Anchors are done (presolved normally, above) -- now turn
             * presolve off for every per-area warm re-solve in this bucket,
             * including any elastic escalation inside solve_warm (which
             * reuses these same two instances and never touches this
             * option itself). */
            if (g_area_presolve_off) {
                Highs_setStringOptionValue(lp_highs, "presolve", "off");
                Highs_setStringOptionValue(mip_highs, "presolve", "off");
            }

            for (int i = 0; i < n_bucket; i++) {
                int t = bucket[i];
                BenchRow *row = &bench_rows[n_bench++];
                memset(row, 0, sizeof(*row));
                row->area_idx = t;
                strncpy(row->tract_id, tracts[t].tract_id, MAX_ID - 1);
                row->macro_id = macro_id;
                row->status   = status;
                row->n_subset = n_subset;

                solve_warm(lp_highs, mip_highs, num_col, exact_anchors, elastic_anchors,
                          centroids, k, n_subset, status, tracts[t].agents, tracts[t].dwellings, row);

                /* restore exact flavor if solve_warm escalated to elastic */
                if (row->used_elastic) {
                    Highs_changeColsBoundsBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
                    Highs_changeColsCostBySet(lp_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);
                    Highs_changeColsBoundsBySet(mip_highs, 2 * N_HARD_ROWS, slack_set, zero_slack_lower, col_upper_slack);
                    Highs_changeColsCostBySet(mip_highs, 2 * N_HARD_ROWS, slack_set, col_cost_slack);
                }

                /* cold baseline, same area, same domain */
                int cold_ok = solve_cold(dom, n_subset, status, tracts[t].agents, tracts[t].dwellings,
                                         0, &row->cold_exact_nodes, &row->cold_exact_ms);
                if (!cold_ok)
                    solve_cold(dom, n_subset, status, tracts[t].agents, tracts[t].dwellings,
                              1, &row->cold_elastic_nodes, &row->cold_elastic_ms);

                if (verbose)
                    log_stderr("    [%d/%d] '%s' outcome=%s warm=%.2fms cold=%.2fms\n",
                              n_bench, n_sample, row->tract_id,
                              row->outcome == 0 ? "exact" : (row->outcome == 1 ? "elastic" : "INFEASIBLE"),
                              row->warm_lp_ms + row->warm_mip_ms + row->warm_elastic_lp_ms + row->warm_elastic_mip_ms,
                              row->cold_exact_ms + row->cold_elastic_ms);
            }

            for (int c = 0; c < k; c++) { anchor_free(&exact_anchors[c]); anchor_free(&elastic_anchors[c]); }
            free(exact_anchors); free(elastic_anchors);
            free(centroids); free(points); free(bucket);
        }

        Highs_destroy(lp_highs);
        Highs_destroy(mip_highs);
        free(group_areas);
    }

    /* ---- report ---- */
    FILE *rf = fopen(report_path, "w");
    if (!rf) {
        fprintf(stderr, "Failed to open --report-out path '%s'\n", report_path);
    } else {
        fprintf(rf, "area_idx,tract_id,macro_id,status,n_subset,outcome,violation_l1,"
                    "warm_lp_iters,warm_lp_ms,warm_mip_nodes,warm_mip_ms,"
                    "used_elastic,warm_elastic_lp_iters,warm_elastic_lp_ms,warm_elastic_mip_nodes,warm_elastic_mip_ms,"
                    "cold_exact_nodes,cold_exact_ms,cold_elastic_nodes,cold_elastic_ms\n");
        for (int i = 0; i < n_bench; i++) {
            BenchRow *r = &bench_rows[i];
            fprintf(rf, "%d,%s,%d,%s,%d,%s,%.6g,"
                       "%d,%.4f,%lld,%.4f,"
                       "%d,%d,%.4f,%lld,%.4f,"
                       "%lld,%.4f,%lld,%.4f\n",
                   r->area_idx, r->tract_id, r->macro_id, status_names[r->status], r->n_subset,
                   r->outcome == 0 ? "exact" : (r->outcome == 1 ? "elastic" : "infeasible"), r->violation_l1,
                   r->warm_lp_iters, r->warm_lp_ms, (long long)r->warm_mip_nodes, r->warm_mip_ms,
                   r->used_elastic, r->warm_elastic_lp_iters, r->warm_elastic_lp_ms,
                   (long long)r->warm_elastic_mip_nodes, r->warm_elastic_mip_ms,
                   (long long)r->cold_exact_nodes, r->cold_exact_ms,
                   (long long)r->cold_elastic_nodes, r->cold_elastic_ms);
        }
        fclose(rf);
        log_stderr("Wrote %d rows to '%s'\n", n_bench, report_path);
    }

    /* ---- summary ---- */
    {
        double warm_total = 0.0, cold_total = 0.0;
        int n_exact = 0, n_elastic = 0, n_infeasible = 0;
        for (int i = 0; i < n_bench; i++) {
            BenchRow *r = &bench_rows[i];
            warm_total += r->warm_lp_ms + r->warm_mip_ms + r->warm_elastic_lp_ms + r->warm_elastic_mip_ms;
            cold_total += r->cold_exact_ms + r->cold_elastic_ms;
            if (r->outcome == 0) n_exact++;
            else if (r->outcome == 1) n_elastic++;
            else n_infeasible++;
        }
        fprintf(stdout, "\n=== prototype_dynamo_v2 benchmark summary ===\n");
        fprintf(stdout, "areas benchmarked: %d (exact=%d elastic=%d infeasible=%d)\n",
               n_bench, n_exact, n_elastic, n_infeasible);
        fprintf(stdout, "total warm time:   %.1fms (avg %.3fms/area)\n", warm_total, n_bench ? warm_total / n_bench : 0.0);
        fprintf(stdout, "total cold time:   %.1fms (avg %.3fms/area)\n", cold_total, n_bench ? cold_total / n_bench : 0.0);
        fprintf(stdout, "speedup (cold/warm): %.2fx\n", warm_total > 0.0 ? cold_total / warm_total : 0.0);
    }

    free(sample_areas);
    free(bench_rows);
    return 0;
}
