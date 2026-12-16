"""Temporal split (Section 6.4, Figure 6) and the primary family of tests (Table 4).

The 954 projects are ordered by their start date. The models are trained on the oldest 80%
(763 projects) and tested on the newest 20% (191 projects). Tuning uses inner folds of the
training part only. For comparison, the same 191 projects are also scored under the standard
random folds.

The primary family of Table 4 consists of the McNemar tests of the plain mean of the TF-IDF and
bytecode scores against each of its two parts: three splits (standard, grouped, temporal) x two
source variants x two conditions x two comparisons = 24 tests, adjusted together with Holm's
procedure. Each other comparison (gated cascade against TF-IDF, mean against cascade, stacked LR
against TF-IDF and against the mean) is a family of its own with its own adjustment.

Two date definitions are available. By default the projects are ordered by the project start date
recorded in the dataset. With --dates first_transfer they are ordered by the first on-chain transfer
of the token, which is closer to the deployment of the contract; the start date is used for the 44
projects without a first transfer. Several start dates predate the launch of their blockchain,
because they record the start of the project or of an underlying asset rather than of the token.

Outputs in results/: temporal_results[_first_transfer].csv, primary_tests[_first_transfer].csv,
secondary_tests[_first_transfer].csv and data/splits/temporal_split[_first_transfer].csv.
"""
from common import *

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--dates', choices=['start', 'first_transfer'], default='start',
                help="'start': the project start date of the dataset; 'first_transfer': the first on-chain transfer "
                     "of the token, with the start date where the release has no first transfer")
DATES = ap.parse_args().dates; TAG = '' if DATES == 'start' else '_first_transfer'

D = load(); y, f = D['y'], D['fold']; n = len(y)
st = pd.to_datetime(D['start'])
if DATES == 'first_transfer':
    ft = pd.to_datetime(first_transfer_dates(D)); print('first transfer missing for', int(pd.isna(ft).sum()), 'projects; start date used')
    st = pd.DatetimeIndex(np.where(pd.isna(ft), st, ft))
ok = ~pd.isna(st)
order = np.argsort(np.where(ok, st.values.astype('datetime64[ns]').astype(np.int64), np.iinfo(np.int64).min))
nt = int(round(0.2 * n)); test = np.zeros(n, bool); test[order[-nt:]] = True
tf = np.where(test, 1, 0)          # fold 1 = newest projects (test), fold 0 = older projects (training)
print(f'test: newest {nt} projects, {pd.Timestamp(st[test].min()).date()} to {pd.Timestamp(st[test].max()).date()}; '
      f'rug-pull share {y[test].mean():.3f} (training part {y[~test].mean():.3f})')
pd.DataFrame({'number': D['keep'], ('start_date' if DATES == 'start' else 'first_transfer_date'): st, 'temporal_part': np.where(test, 'test', 'train')}).to_csv(
    path('data', 'splits', f'temporal_split{TAG}.csv'), index=False)

rows, tests = [], []
WBt, WBit = bytecode_oof(D, tf, 'temporal' + TAG); WBs, WBis = bytecode_oof(D, f, 'standard')
for split, WB_ in (('temporal', WBt), ('random folds, same projects', WBs)):
    for c in ('clean', 'obfuscated'):
        rows.append(dict(split=split, variant='-', condition=c, model='Bytecode n-gram', **metrics(y, WB_[c], WB_[c] >= .5, test)))
NAMES = {'tuned': 'TF-IDF', 'cascade_forta': 'TF-IDF + Forta/CRPWarner cascade', 'cascade_bytecode': 'TF-IDF + bytecode cascade'}
for var in ('original', 'nocommstr'):
    src = {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}
    P1t, P1ti = oof(tfidf_src, src, y, tf, ('clean', 'obfuscated'))
    Rt = evaluate(P1t, WBt, WBit, D['HITS'][var], D['FLAGS'], y, tf, P1_inner=P1ti)
    P1s, P1si = oof(tfidf_src, src, y, f, ('clean', 'obfuscated'))
    Rs = evaluate(P1s, WBs, WBis, D['HITS'][var], D['FLAGS'], y, f, P1_inner=P1si)
    CBt = combine(P1t, WBt, y, tf, P1_inner=P1ti, W2b_inner=WBit); CBs = combine(P1s, WBs, y, f, P1_inner=P1si, W2b_inner=WBis)
    for split, R, CB, WB_ in (('temporal', Rt, CBt, WBt), ('random folds, same projects', Rs, CBs, WBs)):
        for c in R:
            for m in R[c]:
                rows.append(dict(split=split, variant=var, condition=c, model=NAMES[m], **metrics(y, *R[c][m], test)))
            rows.append(dict(split=split, variant=var, condition=c, model='TF-IDF + bytecode mean', **metrics(y, *CB[c]['mean'], test)))
            rows.append(dict(split=split, variant=var, condition=c, model='TF-IDF + bytecode stacked LR', **metrics(y, *CB[c]['stack'], test)))
            if split == 'temporal':
                for name, a_, b_ in (('cascade_bytecode vs TF-IDF', R[c]['cascade_bytecode'][1], R[c]['tuned'][1]),
                                     ('mean vs TF-IDF', CB[c]['mean'][1], R[c]['tuned'][1]), ('mean vs bytecode', CB[c]['mean'][1], WB_[c] >= .5),
                                     ('mean vs cascade_bytecode', CB[c]['mean'][1], R[c]['cascade_bytecode'][1]),
                                     ('stack vs TF-IDF', CB[c]['stack'][1], R[c]['tuned'][1]), ('stack vs mean', CB[c]['stack'][1], CB[c]['mean'][1])):
                    a, b, p = mcnemar(y, a_, b_, test)
                    d = matthews_corrcoef(y[test], a_[test]) - matthews_corrcoef(y[test], b_[test])
                    tests.append(dict(protocol='temporal', variant=var, condition=c, comparison=name, n_first_only_right=a, n_second_only_right=b, p=p, dMCC=d))
    print(var, 'done', flush=True)
T = pd.DataFrame(rows); T.to_csv(out(f'temporal_results{TAG}.csv'), index=False)

# Primary family (Table 4): the plain mean against each of its two parts, TF-IDF and the bytecode model,
# under the three splits, two source variants and two conditions (24 tests), adjusted together with Holm.
# The comparisons with the gated cascade form a separate family.
C = pd.read_csv(out('cascade_tests.csv'))
cols = ['protocol', 'variant', 'condition', 'comparison', 'n_first_only_right', 'n_second_only_right', 'p', 'dMCC']
ALL = pd.concat([C[cols], pd.DataFrame(tests)[cols]], ignore_index=True)
P = ALL[ALL.comparison.isin(['mean vs TF-IDF', 'mean vs bytecode'])].copy(); P['p_holm'] = holm(P.p); P.to_csv(out(f'primary_tests{TAG}.csv'), index=False)
S = ALL[ALL.comparison.isin(['cascade_bytecode vs TF-IDF', 'mean vs cascade_bytecode', 'stack vs TF-IDF', 'stack vs mean'])].copy()
S['p_holm'] = S.groupby('comparison').p.transform(lambda v: holm(v)); S.to_csv(out(f'secondary_tests{TAG}.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(T.round(3).to_string(index=False)); print(P.round(4).to_string(index=False)); print(S.round(4).to_string(index=False))
