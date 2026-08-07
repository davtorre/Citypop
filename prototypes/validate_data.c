/* validate_data.c — validate marginals.csv and spatial_data.csv integrity */
#define SKN_CSV_IMPLEMENTATION
#define SKN_LOG_IMPLEMENTATION
#define SKN_DF_IMPLEMENTATION
#include "../deps/ursula/df/skn_df.h"
#include <math.h>
#include <string.h>

static int all_ok = 1;

static void check(int cond, const char *label)
{
    printf("  %s — %s\n", label, cond ? "PASS" : "FAIL");
    if (!cond) all_ok = 0;
}

/* Recompute the size bucket from a household_structure string's token count
 * (comma-separated tokens) — the same derivation gen_households.c (PM-PROTO-002-D)
 * uses to assign size_label in the first place. PM-PROTO-002-A check 5. */
static const char *size_bucket_from_structure(const char *structure)
{
    int n_tokens = 0;
    const char *p = structure;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        n_tokens++;
        while (*p && *p != ',') p++;
    }
    if (n_tokens == 1) return "s_1";
    if (n_tokens == 2) return "s_2";
    return "s_3+";
}

static int validate_marginals(DataFrame *df)
{
    printf("=== marginals.csv ===\n");

    /* Check 1 (updated, was PM-PROTO-001-A): group by (size_label,
     * household_validity_id) instead of size_label alone — each group's
     * probabilities must sum to 1. */
    DfGrouped grp = df_group_by(df, (const char *[]){"size_label", "household_validity_id"}, 2);
    DataFrame *summarized = df_sum(&grp);

    DfStrCol    labels = df_get_string(summarized, "size_label");
    DfStrCol    valids = df_get_string(summarized, "household_validity_id");
    DfDoubleCol probs   = df_get_double(summarized, "p(hh|size_label,household_validity_id)");

    int marginals_ok = 1;
    for (int i = 0; i < probs.count; i++) {
        int ok = fabs(probs.data[i] - 1.0) < 1e-9;
        printf("  size_label='%s' household_validity_id='%s' sum=%.10g  %s\n",
               labels.data[i], valids.data[i], probs.data[i], ok ? "OK" : "FAIL");
        if (!ok) marginals_ok = 0;
    }
    if (probs.count == 0) {
        printf("  No groups found — FAIL\n");
        marginals_ok = 0;
    }
    check(marginals_ok, "All marginals sum to 1 within (size_label, household_validity_id)");
    df_free(summarized);

    DfStrCol ids     = df_get_string(df, "household_id");
    DfStrCol valids_r = df_get_string(df, "household_validity_id");
    DfStrCol structs  = df_get_string(df, "household_structure");
    DfStrCol labels_r = df_get_string(df, "size_label");

    /* Check 3 (new): (household_id, household_validity_id) pairs unique. */
    int uniq_ok = 1;
    for (int i = 0; i < ids.count; i++) {
        for (int j = i + 1; j < ids.count; j++) {
            if (strcmp(ids.data[i], ids.data[j]) == 0 &&
                strcmp(valids_r.data[i], valids_r.data[j]) == 0) {
                printf("  Duplicate (household_id='%s', household_validity_id='%s') at rows %d,%d — FAIL\n",
                       ids.data[i], valids_r.data[i], i + 1, j + 1);
                uniq_ok = 0;
            }
        }
    }
    check(uniq_ok, "(household_id, household_validity_id) pairs unique");

    /* Check 4 (new): composition (household_structure, size_label) must be
     * identical across every household_validity_id repeat of a household_id —
     * composition is validity-independent, only prevalence varies. */
    int composition_ok = 1;
    for (int i = 0; i < ids.count; i++) {
        for (int j = i + 1; j < ids.count; j++) {
            if (strcmp(ids.data[i], ids.data[j]) != 0) continue;
            if (strcmp(structs.data[i], structs.data[j]) != 0 ||
                strcmp(labels_r.data[i], labels_r.data[j]) != 0) {
                printf("  household_id='%s' has inconsistent composition between rows %d and %d — FAIL\n",
                       ids.data[i], i + 1, j + 1);
                composition_ok = 0;
            }
        }
    }
    check(composition_ok, "Composition consistent across household_validity_id repeats");

    /* Check 5 (new): size_label matches the bucket recomputed from
     * household_structure's token count. */
    int derived_ok = 1;
    for (int i = 0; i < structs.count; i++) {
        const char *expected = size_bucket_from_structure(structs.data[i]);
        if (strcmp(expected, labels_r.data[i]) != 0) {
            printf("  household_id='%s' row %d: size_label='%s' but structure implies '%s' — FAIL\n",
                   ids.data[i], i + 1, labels_r.data[i], expected);
            derived_ok = 0;
        }
    }
    check(derived_ok, "size_label matches structure-derived bucket");

    return marginals_ok && uniq_ok && composition_ok && derived_ok;
}

static int validate_spatial(DataFrame *df)
{
    printf("\n=== spatial_data.csv ===\n");

    /* All counts are stored as integers by the CSV parser.
     * Agent categories: 5 age bands (child/teen/young_adult/adult/elderly)
     * x 2 sexes = 10 columns (PM-PROTO-002-A, per PM-PROTO-002-D's real
     * ISTAT data — supersedes the earlier 4-band/8-column placeholder). */
    static const char *num_cols[] = {
        "M_child", "M_teen", "M_young_adult", "M_adult", "M_elderly",
        "F_child", "F_teen", "F_young_adult", "F_adult", "F_elderly",
        "s_1", "s_2", "s_3+"
    };
    int n_num = sizeof(num_cols) / sizeof(num_cols[0]);

    /* Check all numeric columns are non-negative */
    int neg_ok = 1;
    for (int c = 0; c < n_num; c++) {
        DfIntCol col = df_get_int(df, num_cols[c]);
        for (int r = 0; r < col.count; r++) {
            if (col.data[r] < 0) {
                printf("  Negative value in '%s' at row %d: %d\n",
                       num_cols[c], r + 1, col.data[r]);
                neg_ok = 0;
                all_ok = 0;
            }
        }
    }
    check(neg_ok, "All counts non-negative");

    /* Check each area has >0 dwellings */
    DfIntCol s1 = df_get_int(df, "s_1");
    DfIntCol s2 = df_get_int(df, "s_2");
    DfIntCol s3 = df_get_int(df, "s_3+");
    int dwell_ok = 1;
    for (int r = 0; r < s1.count; r++) {
        if (s1.data[r] + s2.data[r] + s3.data[r] <= 0) {
            printf("  Area row %d has zero dwellings — FAIL\n", r + 1);
            dwell_ok = 0;
            all_ok = 0;
        }
    }
    check(dwell_ok, "All areas have >0 dwellings");

    /* Check each area has >0 population */
    DfIntCol mc = df_get_int(df, "M_child");
    DfIntCol mt = df_get_int(df, "M_teen");
    DfIntCol my = df_get_int(df, "M_young_adult");
    DfIntCol ma = df_get_int(df, "M_adult");
    DfIntCol me = df_get_int(df, "M_elderly");
    DfIntCol fc = df_get_int(df, "F_child");
    DfIntCol ft = df_get_int(df, "F_teen");
    DfIntCol fy = df_get_int(df, "F_young_adult");
    DfIntCol fa = df_get_int(df, "F_adult");
    DfIntCol fe = df_get_int(df, "F_elderly");
    int pop_ok = 1;
    for (int r = 0; r < mc.count; r++) {
        int total = mc.data[r] + mt.data[r] + my.data[r] + ma.data[r] + me.data[r]
                  + fc.data[r] + ft.data[r] + fy.data[r] + fa.data[r] + fe.data[r];
        if (total <= 0) {
            printf("  Area row %d has zero population — FAIL\n", r + 1);
            pop_ok = 0;
            all_ok = 0;
        }
    }
    check(pop_ok, "All areas have >0 population");

    /* PM-PROTO-001-B: Population vs household size consistency (unchanged,
     * check 6 — does not depend on household_validity_id) */
    DfIntCol id_col = df_get_int(df, "ID");
    int hh_ok = 1;
    for (int r = 0; r < mc.count; r++) {
        int total_pop = mc.data[r] + mt.data[r] + my.data[r] + ma.data[r] + me.data[r]
                       + fc.data[r] + ft.data[r] + fy.data[r] + fa.data[r] + fe.data[r];
        int min_hh_pop = s1.data[r] * 1 + s2.data[r] * 2 + s3.data[r] * 3;
        int ok = total_pop >= min_hh_pop;
        if (!ok) {
            printf("  ID=%d: total_pop=%d, min_hh_pop=%d → FAIL (deficit %d)\n",
                   id_col.data[r], total_pop, min_hh_pop, min_hh_pop - total_pop);
            hh_ok = 0;
            all_ok = 0;
        } else {
            printf("  ID=%d: total_pop=%d, min_hh_pop=%d → OK\n",
                   id_col.data[r], total_pop, min_hh_pop);
        }
    }
    check(hh_ok, "Population vs household sizes consistent");

    return all_ok;
}

/* Check 2 (new): every household_validity_id referenced in spatial_data.csv
 * must exist in marginals.csv — cross-file, needs both frames. */
static int validate_referential(DataFrame *mdf, DataFrame *sdf)
{
    printf("\n=== cross-file: household_validity_id referential integrity ===\n");

    DfStrCol marg_valids = df_get_string(mdf, "household_validity_id");
    DfStrCol area_valids = df_get_string(sdf, "household_validity_id");
    DfIntCol id_col      = df_get_int(sdf, "ID");

    int ref_ok = 1;
    for (int r = 0; r < area_valids.count; r++) {
        int found = 0;
        for (int m = 0; m < marg_valids.count; m++) {
            if (strcmp(area_valids.data[r], marg_valids.data[m]) == 0) { found = 1; break; }
        }
        if (!found) {
            printf("  ID=%d references unknown household_validity_id='%s' — FAIL\n",
                   id_col.data[r], area_valids.data[r]);
            ref_ok = 0;
            all_ok = 0;
        }
    }
    check(ref_ok, "Every spatial area's household_validity_id exists in marginals");
    return ref_ok;
}

int main(void)
{
    DataFrame *mdf = df_load("prototypes/data/marginals.csv");
    if (!mdf) { printf("Failed to load prototypes/data/marginals.csv — FAIL\n"); all_ok = 0; }

    DataFrame *sdf = df_load("prototypes/data/spatial_data.csv");
    if (!sdf) { printf("Failed to load prototypes/data/spatial_data.csv — FAIL\n"); all_ok = 0; }

    if (mdf) validate_marginals(mdf);
    if (sdf) validate_spatial(sdf);
    if (mdf && sdf) validate_referential(mdf, sdf);

    df_free(mdf);
    df_free(sdf);

    printf("\n%s\n", all_ok ? "All checks passed." : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
