/* validate_data.c — validate marginals.csv and spatial_data.csv integrity */
#define SKN_CSV_IMPLEMENTATION
#define SKN_LOG_IMPLEMENTATION
#define SKN_DF_IMPLEMENTATION
#include "../deps/ursula/df/skn_df.h"
#include <math.h>

static int all_ok = 1;

static void check(int cond, const char *label)
{
    printf("  %s — %s\n", label, cond ? "PASS" : "FAIL");
    if (!cond) all_ok = 0;
}

static int validate_marginals(const char *path)
{
    printf("=== marginals.csv ===\n");

    DataFrame *df = df_load(path);
    if (!df) { printf("  Failed to load %s — FAIL\n", path); all_ok = 0; return 0; }

    DfGrouped grp = df_group_by(df, (const char *[]){"size_label"}, 1);
    DataFrame *summarized = df_sum(&grp);

    DfStrCol   labels = df_get_string(summarized, "size_label");
    DfDoubleCol probs  = df_get_double(summarized, "p(hh|size_label)");

    for (int i = 0; i < probs.count; i++) {
        int ok = fabs(probs.data[i] - 1.0) < 1e-9;
        printf("  size_label='%s' sum=%.10g  %s\n",
               labels.data[i], probs.data[i], ok ? "OK" : "FAIL");
        if (!ok) all_ok = 0;
    }

    if (probs.count == 0) {
        printf("  No groups found — FAIL\n");
        all_ok = 0;
    }

    check(all_ok, "All marginals sum to 1");

    df_free(summarized);
    df_free(df);
    return all_ok;
}

static int validate_spatial(const char *path)
{
    printf("\n=== spatial_data.csv ===\n");

    DataFrame *df = df_load(path);
    if (!df) { printf("  Failed to load %s — FAIL\n", path); all_ok = 0; return 0; }

    /* All counts are stored as integers by the CSV parser */
    static const char *num_cols[] = {
        "F_child", "F_teen", "F_adults", "F_elderly",
        "M_child", "M_teen", "M_adults", "M_elderly",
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
    DfIntCol fc = df_get_int(df, "F_child");
    DfIntCol ft = df_get_int(df, "F_teen");
    DfIntCol fa = df_get_int(df, "F_adults");
    DfIntCol fe = df_get_int(df, "F_elderly");
    DfIntCol mc = df_get_int(df, "M_child");
    DfIntCol mt = df_get_int(df, "M_teen");
    DfIntCol ma = df_get_int(df, "M_adults");
    DfIntCol me = df_get_int(df, "M_elderly");
    int pop_ok = 1;
    for (int r = 0; r < fc.count; r++) {
        int total = fc.data[r] + ft.data[r] + fa.data[r] + fe.data[r]
                  + mc.data[r] + mt.data[r] + ma.data[r] + me.data[r];
        if (total <= 0) {
            printf("  Area row %d has zero population — FAIL\n", r + 1);
            pop_ok = 0;
            all_ok = 0;
        }
    }
    check(pop_ok, "All areas have >0 population");

    /* PM-PROTO-001-B: Population vs household size consistency */
    DfIntCol id_col = df_get_int(df, "ID");
    int hh_ok = 1;
    for (int r = 0; r < fc.count; r++) {
        int total_pop = fc.data[r] + ft.data[r] + fa.data[r] + fe.data[r]
                      + mc.data[r] + mt.data[r] + ma.data[r] + me.data[r];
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

    df_free(df);
    return all_ok;
}

int main(void)
{
    validate_marginals("prototypes/data/marginals.csv");
    validate_spatial("prototypes/data/spatial_data.csv");

    printf("\n%s\n", all_ok ? "All checks passed." : "SOME CHECKS FAILED");
    return all_ok ? 0 : 1;
}
