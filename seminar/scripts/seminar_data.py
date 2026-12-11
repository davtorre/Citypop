#!/usr/bin/env python3
"""#Data source `d` of siesta_seminar.tt.md: the preprocessed SIESTA tables as the slides show them, the DAG, and the
numbers derived from the validation (assets/validation/validation.json, written by siesta_validation.py).

Every table is a few real rows of the file the pipeline reads, picked around the Turin tract of the method slides
(001272 0003037), with the file's full shape for the caption. Prints one JSON line.
"""
import json
from pathlib import Path

import polars as pl

SEM = Path(__file__).resolve().parents[1]
PRE = SEM.parents[1] / 'Siesta' / 'SiestaWP14' / 'data' / 'preprocessed_data'
TURIN, TRACT = '001272', '0012720003037'


def tab(df, fmt=None, rename=None):
    fmt = fmt or {}
    rows = []
    for r in df.iter_rows():
        rows.append([fmt[c](v) if c in fmt and v is not None else ('' if v is None else str(v)) for c, v in zip(df.columns, r)])
    cols = [(rename or {}).get(c, c) for c in df.columns]
    return {'columns': cols, 'rows': rows}


def shape(df):
    return {'rows': df.height, 'cols': df.width}


pct = lambda v: f'{v:.4f}'
out, shapes = {}, {}

# census tracts b_t: the Turin tract and two neighbours, a few of the 32 + 6 count columns
ct = pl.read_parquet(PRE / 'census_tracts_preprocessed.parquet')
shapes['census'] = shape(ct)
ct = ct.with_columns(pl.col('census_tract_ID').str.zfill(13))
i = ct.with_row_index('i').filter(pl.col('census_tract_ID') == TRACT)['i'][0]
sel = ct.slice(i - 1, 3).select('census_tract_ID', 'macroregional_ID', 'M01', 'M06', 'M16', 'F01', 'F06', 'F16', '1', '2', '3', '6+', 'status')
out['census'] = tab(sel, rename={'census_tract_ID': 'census_tract_ID', 'macroregional_ID': 'macro'})

# household mix H_r: the solver's target (household_config_siesta.csv), North-West, most common
hc = pl.read_csv(PRE / 'household_config_siesta.csv', schema_overrides={'size_label': pl.Utf8})
shapes['hmix'] = shape(hc)
shapes['hmix_types_nw'] = hc.filter(pl.col('macroregional_id') == 1).height
out['hmix'] = tab(hc.filter(pl.col('macroregional_id') == 1).sort('prob_given_macroregion', descending=True).head(5)
                  .select('idx', 'household_conf', 'macroregional_id', 'size_label', 'prob_given_macroregion'),
                  fmt={'prob_given_macroregion': pct}, rename={'macroregional_id': 'macro', 'prob_given_macroregion': 'prob'})

# household type | composition
ht = pl.read_parquet(PRE / 'household_type_given_conf.parquet')
shapes['htype'] = shape(ht)
out['htype'] = tab(ht.filter(pl.col('household_conf').is_in(['F14,M15', 'F08,M09,M01'])).sort('household_conf', 'household_type')
                   .select('household_conf', 'household_type', 'prob_given_conf'), fmt={'prob_given_conf': pct})
if not out['htype']['rows']:
    out['htype'] = tab(ht.sort('weighted_count', descending=True).head(4).select('household_conf', 'household_type', 'prob_given_conf'),
                       fmt={'prob_given_conf': pct})

# age pyramid, Turin, women 25-29
ap = pl.read_parquet(PRE / 'age_pyramid_by_municipality.parquet')
shapes['age'] = shape(ap)
out['age'] = tab(ap.filter((pl.col('procom') == TURIN) & (pl.col('sex') == 'F') & pl.col('age').is_between(25, 29)).sort('age'),
                 fmt={'prob': pct, 'count': lambda v: f'{v:,}'})

# professional condition, Turin
pc = pl.read_parquet(PRE / 'professional_condition.parquet')
shapes['cond'] = shape(pc)
out['cond'] = tab(pc.filter(pl.col('procom') == TURIN).sort('sex', 'AGE_NOCLASS').filter(pl.col('AGE_NOCLASS').is_in(['Y19-24', 'Y25-49', 'Y_GE65']))
                  .select('procom', 'sex', 'AGE_NOCLASS', 'p_employed', 'p_unemployed', 'p_student'),
                  fmt={c: lambda v: f'{v:.3f}' for c in ('p_employed', 'p_unemployed', 'p_student')}, rename={'AGE_NOCLASS': 'band'})

# working status (sector), Turin
ws = pl.read_parquet(PRE / 'working_status.parquet')
shapes['sector'] = shape(ws)
out['sector'] = tab(ws.filter(pl.col('procom') == TURIN).sort('sex').select('procom', 'sex', *[f'ms_0{k}' for k in range(1, 7)]),
                    fmt={f'ms_0{k}': (lambda v: f'{v:.3f}') for k in range(1, 7)})

# OD, from Turin, workers in ms_06, top destinations
od = pl.read_parquet(PRE / 'origin_destination_data_by_activity.parquet')
shapes['od'] = shape(od)
out['od'] = tab(od.filter((pl.col('origin PROCOM 2022') == TURIN) & (pl.col('activity_type') == 'ms_06'))
                .sort('probability', descending=True).head(4), fmt={'probability': pct},
                rename={'origin PROCOM 2022': 'origin', 'destination PROCOM 2022': 'destination'})

# buildings in the Turin tract's municipality
bd = pl.read_parquet(PRE / 'buildings.parquet')
shapes['bld'] = shape(bd)
out['bld'] = tab(bd.filter(pl.col('PROCOM 2022') == TURIN).sort('capacity', descending=True).head(4)
                 .select('building_id', 'activity_type', 'ATECOSEZ', 'capacity', 'PROCOM 2022'), rename={'PROCOM 2022': 'procom'})

# shift templates
sc = pl.read_csv(PRE / 'schedules.csv')
shapes['sched'] = shape(sc)
out['sched'] = tab(sc.filter(pl.col('SCHEDULE_TYPE').is_in(['B', 'C', 'G', 'H', 'K']))
                   .select('SCHEDULE_TYPE', 'schedule_1', 'schedule_2', 'schedule_3').fill_null('—'),
                   rename={'SCHEDULE_TYPE': 'type', 'schedule_1': 'shift 1', 'schedule_2': 'shift 2', 'schedule_3': 'shift 3'})

# the synthetic population itself: the Turin tract's agents
pop = pl.read_parquet(SEM.parents[1] / 'Siesta' / 'SiestaWP14' / 'data' / 'pop_parquet' / '001_synth_pop.parquet')
shapes['pop'] = shape(pop)
t = pop.filter(pl.col('SEZ21_ID').str.zfill(13) == TRACT).sort('dwelling_id', 'age', descending=[False, True])
out['pop'] = tab(t.head(7).select('dwelling_id', 'age', 'sex', 'household_type', 'activity_type', 'building_id', 'SCHEDULE_TYPE', 'schedule'),
                 rename={'household_type': 'hh type', 'activity_type': 'activity', 'SCHEDULE_TYPE': 'sched.', 'schedule': 'shift'})
out['pop_tract_agents'] = t.height

# Example A' (slide ExM): the same 25-29 neighbourhood seen by both sources, tract 3037 and its municipality
row = ct.filter(pl.col('census_tract_ID') == TRACT).row(0, named=True)
cls = {5: '20–24', 6: '25–29', 7: '30–34'}
out['exm_d1'] = {'columns': ['tract 3037'] + list(cls.values()),
                 'rows': [[sx] + [str(row[f'{sx}{k:02d}']) for k in cls] for sx in 'MF']}
ages = list(range(25, 30))
turin = ap.filter((pl.col('procom') == TURIN) & pl.col('age').is_between(25, 29))
cnt = {(r['sex'], r['age']): r['count'] for r in turin.iter_rows(named=True)}
out['exm_d2'] = {'columns': ['Turin'] + [str(a) for a in ages],
                 'rows': [[sx] + [f"{cnt[(sx, a)]:,}" for a in ages] for sx in 'MF']}

# Example A' animation. Transform: one row per person on both sides, each with the common key g = (municipality,
# sex, age class). Align: one table, D1 and D2 rows side by side within each group; the group sizes for the caption.
CLS = {'25–29': 6, '20–24': 5}
klass = lambda a: next(k for k, (lo, hi) in {'20–24': (20, 24), '25–29': (25, 29)}.items() if lo <= a <= hi)
d1u = [[f'…{TRACT[-4:]}', sx, c, 'Turin'] for sx in 'MF' for c, k in CLS.items() for _ in range(row[f'{sx}{k:02d}'])]
out['exm_d1u'] = {'columns': ['tract', 'sex', 'age class', 'municipality'], 'rows': d1u[:4] + [['⋮', '', '', '']]}
d2u = [['Turin', sx, str(a), klass(a)] for sx, a in (('M', 25), ('M', 27), ('M', 29), ('F', 26))]
out['exm_d2u'] = {'columns': ['municipality', 'sex', 'age', 'age class'], 'rows': d2u + [['⋮', '', '', '']]}
turin_ct = ct.filter(pl.col('census_tract_ID').str.slice(0, 6) == TURIN)
n1 = {sx: int(turin_ct[f'{sx}06'].sum()) for sx in 'MF'}
n2 = {sx: sum(cnt[(sx, a)] for a in ages) for sx in 'MF'}
out['exm_n'] = {f'{k}{sx}': v[sx] for k, v in (('d1', n1), ('d2', n2)) for sx in 'MF'}
out['exm_n'].update({f'diff{sx}': n2[sx] - n1[sx] for sx in 'MF'})
# the merged table: group by group, D1's rows (tract) beside D2's rows (age), as listed above
grp = lambda r, key: [x for x in r if x[1:3] == key]
out['exm_al'] = {'columns': ['municipality', 'sex', 'age class', 'tract', 'age'],
                 'rows': [['Turin', sx, '25–29', a[0], b[2]] for sx in 'MF'
                          for a, b in zip(grp(d1u, [sx, '25–29']), [x for x in d2u if x[1] == sx])] + [['⋮', '', '', '', '']]}

# the DAG, as drawn in siesta_dag.canvas (editable in Obsidian)
out['dag'] = json.loads((SEM / 'siesta_dag.canvas').read_text())

# numbers derived from the validation
v = json.loads((SEM / 'assets' / 'validation' / 'validation.json').read_text())
st = {r['status']: r for r in v['census']['by_status']}
hostable = sum(r['residents'] for k, r in st.items() if k not in ('no_dwellings', 'fictitious'))
out['n'] = {
    'agents': v['n_agents'], 'agents_m': v['n_agents'] / 1e6,
    'residents': v['census']['residents'], 'hostable': hostable,
    'no_home': st['no_dwellings']['residents'] + st['fictitious']['residents'],
    'no_home_tracts': st['no_dwellings']['tracts'] + st['fictitious']['tracts'],
    'gap_hostable': v['n_agents'] - hostable, 'gap_hostable_rel': v['n_agents'] / hostable - 1,
    'valid_tracts': st['valid']['tracts'], 'valid_exact': st['valid']['exact'],
    'valid_inexact': round(st['valid']['tracts'] * (1 - st['valid']['exact'])),
    'tracts': v['census']['tracts'],
}
out['status'] = {'columns': ['tract status', 'tracts', 'residents (census)', 'agents', 'tracts exact'],
                 'rows': [[r['status'], f"{r['tracts']:,}", f"{r['residents']:,}", f"{r['agents']:,}", f"{r['exact']:.1%}"]
                          for r in v['census']['by_status']]}
out['shapes'] = shapes
print(json.dumps(out, default=str))
