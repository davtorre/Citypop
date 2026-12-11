#!/usr/bin/env python3
"""Co-presence by setting (school, university, work) in the SIESTA population vs Prem 2017 and Mistry 2021.

Synthetic: every agent with an activity has a building_id. A building is a *school* if any agent there attends
infancy, primary, middle or high school; otherwise a *university* if any agent attends university; otherwise a
*workplace*. Everyone with that building_id is in the setting, so teachers and staff (ms_*) count in their school
or university. Unemployed agents are left out.
With n_bi agents of age class i in building b, the co-presence matrix is
    C_ij = sum_b n_bi (n_bj - [i = j]) / sum_b n_bi      (mean co-present agents of class j per agent of class i)
It is all-to-all within the building: no classes, departments or teams.

Computed on 16 five-year classes (0-4 ... 75+), the references' own, then aggregated to 8 ten-year classes
(0-9 ... 60-69, 70+): synthetic exactly (pair counts and participants summed), Prem rows weighted by the Italian
population of each five-year class (Mistry's age distribution). Figures and the slide use ten-year classes; the JSON
has r for both (r_*, r5_*).
References:
  Prem 2017  MUestimates_{school,work}_1.xlsx, sheet Italy (rows: participant, columns: contact)
  Mistry 2021  Italy_country_level_F_{school,work}_setting_85.csv (mobs-lab/mixing-patterns), per-capita F_ij:
               contacts M_ij = F_ij N_j, aggregated to 5-year classes weighting rows by N_i
Every matrix is divided by its mean (as on slide VContacts); r is Pearson over the rows with synthetic participants.
Also: the share of workers aged 65+ / 75+ and of university students aged 30+ (slide VSettings).

  ../Siesta/SiestaWP14/.venv/bin/python -I scripts/setting_contacts.py
Writes assets/validation/setting_contacts.json and assets/img/res_contacts_{school,university,work}.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

SEM = Path(__file__).resolve().parents[1]
SIESTA = SEM.parents[1] / 'Siesta'
POP = SIESTA / 'SiestaWP14' / 'data' / 'pop_parquet'
PREM = SIESTA / 'data_backup' / 'data' / 'contact_matrices' / 'prem_2017'
MISTRY = SEM / 'assets' / 'contacts_ref'
MISTRY_AGES = SIESTA / 'SiestaWP14' / 'data' / 'preprocessed_data' / 'contact_matrices_ita' / 'Italy_Mistry_age_distribution.csv'
OUT_JSON = SEM / 'assets' / 'validation' / 'setting_contacts.json'
OUT_IMG = SEM / 'assets' / 'img'

SCHOOL = ['infancy', 'primary', 'middle school', 'high school']
K = 16
K10 = 8
TO10 = np.minimum(np.arange(K) // 2, K10 - 1)          # five-year class -> ten-year class (70-74, 75+ -> 70+)
A10 = np.zeros((K10, K)); A10[TO10, np.arange(K)] = 1
INK, BG = '#173753', '#f5f7fa'


def synthetic():
    lf = (pl.scan_parquet(sorted(POP.glob('*.parquet')))
          .select('age', 'activity_type', 'building_id')
          .filter(pl.col('activity_type') != 'unemployed'))
    kind = (lf.group_by('building_id')
            .agg(pl.col('activity_type').is_in(SCHOOL).any().alias('s'), (pl.col('activity_type') == 'university').any().alias('u'))
            .select('building_id', pl.when('s').then(pl.lit('school')).when('u').then(pl.lit('university'))
                    .otherwise(pl.lit('work')).alias('setting')))
    cnt = (lf.with_columns(pl.min_horizontal(pl.col('age') // 5, K - 1).cast(pl.Int8).alias('a'))
           .group_by('building_id', 'a').agg(pl.len().alias('n'))
           .join(kind, on='building_id').collect())
    res = {}
    for st in ('school', 'university', 'work'):
        d = cnt.filter(pl.col('setting') == st)
        b = d['building_id'].unique().sort()
        ix = np.searchsorted(b.to_numpy(), d['building_id'].to_numpy())
        X = np.zeros((len(b), K))
        X[ix, d['a'].to_numpy()] = d['n'].to_numpy()
        N = X.sum(0)
        C = X.T @ X - np.diag(N)
        rate = np.divide(C, N[:, None], out=np.zeros_like(C), where=N[:, None] > 0)
        C10, N10 = A10 @ C @ A10.T, A10 @ N
        rate10 = np.divide(C10, N10[:, None], out=np.zeros_like(C10), where=N10[:, None] > 0)
        roles = (pl.scan_parquet(sorted(POP.glob('*.parquet'))).select('activity_type', 'building_id')
                 .join(kind.filter(pl.col('setting') == st).lazy(), on='building_id')
                 .group_by('activity_type').agg(pl.len()).collect()) if st != 'work' else None
        res[st] = {'rate': rate, 'N': N, 'rate10': rate10, 'N10': N10, 'buildings': len(b), 'agents': int(N.sum()),
                   'median_size': float(np.median(X.sum(1))),
                   'roles': {r['activity_type']: r['len'] for r in roles.iter_rows(named=True)} if roles is not None else None}
    return res


def prem(setting):
    return pl.read_excel(PREM / f'MUestimates_{setting}_1.xlsx', sheet_name='Italy').to_numpy()


def pop5():
    """Italian population per five-year class (Mistry's 85 single-year ages, 84+ last)."""
    Na = np.loadtxt(MISTRY_AGES, delimiter=',')[:, 1]
    return np.bincount(np.minimum(np.arange(85) // 5, K - 1), weights=Na, minlength=K)


def to10(m):
    """Five-year reference matrix (mean contacts per participant) -> ten-year, rows weighted by population."""
    w = pop5()
    return (A10 @ (m * w[:, None]) @ A10.T) / (A10 @ w)[:, None]


def mistry(setting, width=5):
    F = np.loadtxt(MISTRY / f'Italy_country_level_F_{setting}_setting_85.csv', delimiter=',')
    Na = np.loadtxt(MISTRY_AGES, delimiter=',')[:, 1]
    M = F * Na[None, :]                                    # contacts of one agent aged a with agents aged b
    kk = K if width == 5 else K10
    cls = np.minimum(np.arange(85) // width, kk - 1)
    out = np.zeros((kk, kk))
    for i in range(kk):
        ri = cls == i
        row = (M[ri] * Na[ri, None]).sum(0) / Na[ri].sum()  # mean over participants of class i
        out[i] = np.bincount(cls, weights=row, minlength=kk)
    return out


def norm(m):
    return m / m.mean()


def heat(ax, m, title, vmax, ylab=True):
    ax.imshow(m, origin='lower', cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#ffffff', '#1d70a2', INK]),
              vmin=0, vmax=vmax, aspect='equal')
    ax.set_title(title, color=INK, fontsize=30, fontweight='bold')
    t, lab = [0, 2, 4, 7], ['0', '20', '40', '70+']   # ten-year classes; 60 left out, it would touch 70+
    ax.set_xticks(t, lab)
    ax.set_yticks(t, lab if ylab else [])
    ax.set_xlabel('Contact', color=INK, fontsize=26)
    if ylab: ax.set_ylabel('Participant', color=INK, fontsize=26)
    ax.tick_params(colors=INK, labelsize=22, length=0)
    for s in ax.spines.values(): s.set_visible(False)


def figure(path, syn, ref=None, ref_name=None):
    """Synthetic (and reference) heatmaps on one colour scale; r goes in the slide caption, from the JSON."""
    vmax = np.quantile(np.concatenate([syn.ravel()] + ([ref.ravel()] if ref is not None else [])), 0.99)
    if ref is None:
        fig = plt.figure(figsize=(6.2, 5.6), facecolor=BG)
        heat(fig.add_axes([0.2, 0.17, 0.75, 0.7]), syn, 'Synthetic', vmax)
    else:
        fig = plt.figure(figsize=(11.4, 5.6), facecolor=BG)
        heat(fig.add_axes([0.1, 0.17, 0.42, 0.7]), syn, 'Synthetic', vmax)
        heat(fig.add_axes([0.55, 0.17, 0.42, 0.7]), ref, ref_name, vmax, ylab=False)
    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


def main():
    syn = synthetic()
    out = {}
    r = lambda a, b, rows: float(np.corrcoef(a[rows].ravel(), b[rows].ravel())[0, 1])
    for st in ('school', 'university', 'work'):
        s = syn[st]
        S5, S = norm(s['rate']), norm(s['rate10'])
        rows5, rows = np.where(s['N'] > 0)[0], np.where(s['N10'] > 0)[0]
        o = {'buildings': s['buildings'], 'agents': s['agents'], 'median_size': s['median_size'],
             'participant_classes_10y': [int(i) for i in rows], 'roles': s['roles']}
        if st == 'university':
            figure(OUT_IMG / f'res_contacts_{st}.png', S)
        else:
            P5 = prem(st)
            P, Mi = norm(to10(P5)), norm(mistry(st, 10))
            o['r_prem2017'], o['r_mistry2021'], o['cells'] = r(S, P, rows), r(S, Mi, rows), int(len(rows) * K10)
            o['r5_prem2017'], o['r5_mistry2021'] = r(S5, norm(P5), rows5), r(S5, norm(mistry(st)), rows5)
            figure(OUT_IMG / f'res_contacts_{st}.png', S, P, 'Prem 2017')
        out[st] = o
        print(st, {k: v for k, v in o.items() if not k.startswith('participant')})
    w = pl.scan_parquet(sorted(POP.glob('*.parquet'))).select('age', 'activity_type')
    out['workers'] = (w.filter(pl.col('activity_type').str.starts_with('ms_'))
                      .select((pl.col('age') >= 65).mean().alias('ge65'), (pl.col('age') >= 75).mean().alias('ge75')).collect().row(0, named=True))
    out['university_students'] = (w.filter(pl.col('activity_type') == 'university')
                                  .select((pl.col('age') >= 30).mean().alias('ge30')).collect().row(0, named=True))
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(OUT_JSON)


if __name__ == '__main__':
    main()
