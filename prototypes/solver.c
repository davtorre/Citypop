/* solver.c — GLPK constrained optimization solver for synthetic population */
#define SKN_CSV_IMPLEMENTATION
#define SKN_LOG_IMPLEMENTATION
#define SKN_DF_IMPLEMENTATION
#include "../deps/ursula/df/skn_df.h"
#include <glpk.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- constants ---- */
#define MAX_MOTIFS   128
#define MAX_ID        64
#define N_AGENTS       8
#define N_DWELLINGS    3

static const char *agent_names[N_AGENTS] = {
    "F_child", "F_teen", "F_adults", "F_elderly",
    "M_child", "M_teen", "M_adults", "M_elderly"
};

static const char *dwell_names[N_DWELLINGS] = {
    "s_1", "s_2", "s_3+"
};

/* ---- motif catalogue ---- */
typedef struct {
    char    id[MAX_ID];
    int     size_index;           /* 0=s_1, 1=s_2, 2=s_3+ */
    double  prob;                 /* p(hh|size_label) */
    int     agents[N_AGENTS];
} Motif;

static Motif motifs[MAX_MOTIFS];
static int   n_motifs;

/* ---- helper: map M/F + C/T/A/E to agent-category index ---- */
static int agent_idx(char sex, char age)
{
    if (sex == 'F') {
        switch (age) {
            case 'C': return 0;
            case 'T': return 1;
            case 'A': return 2;
            case 'E': return 3;
        }
    } else if (sex == 'M') {
        switch (age) {
            case 'C': return 4;
            case 'T': return 5;
            case 'A': return 6;
            case 'E': return 7;
        }
    }
    return -1;
}

static int parse_size_index(const char *label)
{
    if (strcmp(label, "s_1")  == 0) return 0;
    if (strcmp(label, "s_2")  == 0) return 1;
    if (strcmp(label, "s_3+") == 0) return 2;
    return -1;
}

static void parse_household(const char *str, int agents[N_AGENTS])
{
    for (int i = 0; i < N_AGENTS; i++) agents[i] = 0;
    const char *p = str;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char sex = *p++;
        if (*p == '_') p++;
        char age = *p ? *p : '\0';
        int idx = agent_idx(sex, age);
        if (idx >= 0) agents[idx]++;
        while (*p && *p != ',') p++;
    }
}

static int load_motifs(const char *path)
{
    DataFrame *df = df_load(path);
    if (!df) { fprintf(stderr, "Failed to load %s\n", path); return 1; }

    DfStrCol   ids     = df_get_string(df, "household_id");
    DfStrCol   structs = df_get_string(df, "household_structure");
    DfStrCol   labels  = df_get_string(df, "size_label");
    DfDoubleCol probs  = df_get_double(df, "p(hh|size_label)");

    n_motifs = probs.count;
    for (int i = 0; i < n_motifs && i < MAX_MOTIFS; i++) {
        strncpy(motifs[i].id, ids.data[i], MAX_ID - 1);
        motifs[i].id[MAX_ID - 1] = '\0';
        motifs[i].size_index = parse_size_index(labels.data[i]);
        motifs[i].prob       = probs.data[i];
        parse_household(structs.data[i], motifs[i].agents);
    }
    df_free(df);
    return 0;
}

/* ---- build and solve GLPK for a given subset of motif indices ---- */
static int solve_subset(int x_result[MAX_MOTIFS],
                        const int motif_indices[], int n_subset,
                        const int agent_targets[N_AGENTS],
                        const int dwellings[N_DWELLINGS])
{
    glp_prob *lp = glp_create_prob();
    glp_set_prob_name(lp, "citypop");
    glp_set_obj_dir(lp, GLP_MIN);

    /* columns: one per motif in the subset */
    glp_add_cols(lp, n_subset);
    for (int c = 1; c <= n_subset; c++) {
        int f = motif_indices[c - 1];
        glp_set_col_kind(lp, c, GLP_IV);
        glp_set_col_bnds(lp, c, GLP_LO, 0.0, 0.0);
        /* Improvement 3: -log(prob) objective */
        double w = (motifs[f].prob > 0.0) ? -log(motifs[f].prob) : 0.0;
        glp_set_obj_coef(lp, c, w);
    }

    /* rows: N_AGENTS + N_DWELLINGS */
    glp_add_rows(lp, N_AGENTS + N_DWELLINGS);

    /* Agent equality: Σ CA[a][f] · x_f = A[a] */
    for (int a = 1; a <= N_AGENTS; a++) {
        int  ia[1 + MAX_MOTIFS];
        double va[1 + MAX_MOTIFS];
        int len = 0;
        for (int c = 0; c < n_subset; c++) {
            int f = motif_indices[c];
            if (motifs[f].agents[a - 1]) {
                len++;
                ia[len] = c + 1;
                va[len] = (double)motifs[f].agents[a - 1];
            }
        }
        glp_set_row_bnds(lp, a, GLP_FX,
                         (double)agent_targets[a - 1],
                         (double)agent_targets[a - 1]);
        if (len > 0)
            glp_set_mat_row(lp, a, len, ia, va);
    }

    /* Dwelling equality: Σ_{size(f)=s} x_f = D[s] */
    for (int s = 1; s <= N_DWELLINGS; s++) {
        int  ia[1 + MAX_MOTIFS];
        double va[1 + MAX_MOTIFS];
        int len = 0;
        for (int c = 0; c < n_subset; c++) {
            int f = motif_indices[c];
            if (motifs[f].size_index == s - 1) {
                len++;
                ia[len] = c + 1;
                va[len] = 1.0;
            }
        }
        int row = N_AGENTS + s;
        glp_set_row_bnds(lp, row, GLP_FX,
                         (double)dwellings[s - 1],
                         (double)dwellings[s - 1]);
        if (len > 0)
            glp_set_mat_row(lp, row, len, ia, va);
    }

    /* solve */
    glp_smcp smcp;
    glp_init_smcp(&smcp);
    smcp.msg_lev = GLP_MSG_ERR;
    glp_simplex(lp, &smcp);

    int feasible = 0;
    int stat = glp_get_status(lp);
    if (stat == GLP_OPT || stat == GLP_FEAS) {
        glp_iocp iocp;
        glp_init_iocp(&iocp);
        iocp.msg_lev = GLP_MSG_ERR;
        glp_intopt(lp, &iocp);
        int mip_stat = glp_mip_status(lp);
        if (mip_stat == GLP_OPT || mip_stat == GLP_FEAS)
            feasible = 1;
    }

    if (feasible) {
        for (int c = 0; c < n_subset; c++)
            x_result[motif_indices[c]] = (int)(glp_mip_col_val(lp, c + 1) + 0.5);
    }

    glp_delete_prob(lp);
    return feasible;
}

/* ---- solve one area with filtering + greedy cover ---- */
static void solve_area(FILE *out, int area_id,
                       const int agent_targets[N_AGENTS],
                       const int dwellings[N_DWELLINGS])
{
    int nf = n_motifs;
    int x_result[MAX_MOTIFS] = {0};

    /* ---- Improvement 1: filter incompatible motifs ---- */
    int filter_idx[MAX_MOTIFS], n_filtered = 0;
    for (int f = 0; f < nf; f++) {
        int ok = 1;
        for (int a = 0; a < N_AGENTS && ok; a++)
            if (agent_targets[a] == 0 && motifs[f].agents[a] > 0) ok = 0;
        for (int s = 0; s < N_DWELLINGS && ok; s++)
            if (dwellings[s] == 0 && motifs[f].size_index == s) ok = 0;
        if (ok) filter_idx[n_filtered++] = f;
    }

    /* ---- Improvement 2: greedy covering subset ---- */
    int selected_idx[MAX_MOTIFS], n_selected = 0;
    int picked[MAX_MOTIFS] = {0};

    int uncov_agent[N_AGENTS], uncov_dwell[N_DWELLINGS];
    int dims_left = 0;
    for (int a = 0; a < N_AGENTS; a++) {
        uncov_agent[a] = (agent_targets[a] > 0) ? 1 : 0;
        dims_left += uncov_agent[a];
    }
    for (int s = 0; s < N_DWELLINGS; s++) {
        uncov_dwell[s] = (dwellings[s] > 0) ? 1 : 0;
        dims_left += uncov_dwell[s];
    }

    while (dims_left > 0) {
        int best_f = -1, best_score = 0;
        for (int i = 0; i < n_filtered; i++) {
            int f = filter_idx[i];
            if (picked[f]) continue;
            int score = 0;
            for (int a = 0; a < N_AGENTS; a++)
                if (uncov_agent[a] && motifs[f].agents[a] > 0) score++;
            for (int s = 0; s < N_DWELLINGS; s++)
                if (uncov_dwell[s] && motifs[f].size_index == s) score++;
            if (score > best_score) { best_score = score; best_f = f; }
        }
        if (best_score == 0) break;
        picked[best_f] = 1;
        selected_idx[n_selected++] = best_f;
        for (int a = 0; a < N_AGENTS; a++)
            if (uncov_agent[a] && motifs[best_f].agents[a] > 0) {
                uncov_agent[a] = 0; dims_left--;
            }
        for (int s = 0; s < N_DWELLINGS; s++)
            if (uncov_dwell[s] && motifs[best_f].size_index == s) {
                uncov_dwell[s] = 0; dims_left--;
            }
    }

    int feasible;
    if (dims_left > 0 || n_selected == 0) {
        /* Covering failed — use all filtered */
        feasible = solve_subset(x_result, filter_idx, n_filtered,
                                agent_targets, dwellings);
    } else {
        /* Try greedy cover first */
        feasible = solve_subset(x_result, selected_idx, n_selected,
                                agent_targets, dwellings);
        /* Fallback: retry with all filtered if greedy subset infeasible */
        if (!feasible)
            feasible = solve_subset(x_result, filter_idx, n_filtered,
                                    agent_targets, dwellings);
    }

    /* ---- output (full motif array, unfiltered = 0) ---- */
    fprintf(out, "%03d", area_id);
    if (feasible) {
        for (int f = 0; f < nf; f++)
            fprintf(out, ",%d", x_result[f]);
    } else {
        for (int f = 0; f < nf; f++)
            fprintf(out, ",-1");
        fprintf(stderr, "Warning: area %03d infeasible, output -1 sentinels\n",
                area_id);
    }
    fprintf(out, "\n");
}

/* ---- main ---- */
int main(void)
{
    if (load_motifs("prototypes/data/marginals.csv") != 0)
        return 1;

    DataFrame *sdf = df_load("prototypes/data/spatial_data.csv");
    if (!sdf) { fprintf(stderr, "Failed to load spatial_data.csv\n"); return 1; }

    DfIntCol id_col = df_get_int(sdf, "ID");
    DfIntCol agent_cols[N_AGENTS];
    for (int a = 0; a < N_AGENTS; a++)
        agent_cols[a] = df_get_int(sdf, agent_names[a]);
    DfIntCol dwell_cols[N_DWELLINGS];
    for (int s = 0; s < N_DWELLINGS; s++)
        dwell_cols[s] = df_get_int(sdf, dwell_names[s]);

    printf("area_id");
    for (int f = 0; f < n_motifs; f++)
        printf(",%s", motifs[f].id);
    printf("\n");

    for (int r = 0; r < id_col.count; r++) {
        int agents[N_AGENTS], dwellings[N_DWELLINGS];
        for (int a = 0; a < N_AGENTS; a++)
            agents[a] = agent_cols[a].data[r];
        for (int s = 0; s < N_DWELLINGS; s++)
            dwellings[s] = dwell_cols[s].data[r];
        solve_area(stdout, id_col.data[r], agents, dwellings);
    }

    df_free(sdf);
    return 0;
}
