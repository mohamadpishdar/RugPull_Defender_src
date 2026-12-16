"""Main results under the standard and the grouped split (Tables 2, 3 and 4, Figures 2 and 3).

For each split, the script trains the TF-IDF source model and the bytecode model out of fold,
tunes the source-model threshold and both cascades with nested inner folds, combines the two
scores without a gate (plain mean and nested stacked logistic regression), and reports MCC,
balanced accuracy and AUC with 95% bootstrap intervals for the MCC. It also evaluates the
rule-based tools on their own and the shortcut models of Table 3 (comments and strings only,
five file statistics), runs McNemar tests of each cascade against its source model, and writes
the dataset statistics quoted in Section 3.

Outputs in results/: main_results.csv, cascade_tests.csv, predictions_tfidf_bytecode.csv,
dataset_statistics.json.
"""
from sklearn.tree import DecisionTreeClassifier
from common import *
import re

D = load(); y, f = D['y'], D['fold']; n = len(y); FLG = D['FLAGS']
gf, grp = grouped_folds()

# 2,000 bootstrap resamples of the contracts, shared by all intervals.
rng = np.random.RandomState(0); BS = [rng.randint(0, n, n) for _ in range(2000)]


def ci_mcc(p, q=None):
    """95% percentile interval of the MCC of p, or of the MCC difference p - q."""
    v = [matthews_corrcoef(y[b], p[b]) - (0 if q is None else matthews_corrcoef(y[b], q[b])) for b in BS]
    return np.percentile(v, [2.5, 97.5])


rows, tests, preds = [], [], []
# In the McNemar records, n_first_only_right counts the contracts only the first detector of a comparison
# gets right, and n_second_only_right those only the second one gets right.


def rec(proto, var, cond, model, s, p):
    m = metrics(y, s, p); lo, hi = ci_mcc(p)
    rows.append(dict(protocol=proto, variant=var, condition=cond, model=model, **m, MCC_lo=lo, MCC_hi=hi))
    preds.append(pd.DataFrame(dict(number=D['keep'], y=y, protocol=proto, variant=var, condition=cond, model=model, score=s, flagged=p.astype(int))))


NAMES = (('tuned', 'TF-IDF'), ('cascade_forta', 'TF-IDF + Forta/CRPWarner cascade'), ('cascade_bytecode', 'TF-IDF + bytecode cascade'))
for proto, FO in (('standard', f), ('grouped', gf)):
    WB, WBi = bytecode_oof(D, FO, proto)
    for c in WB: rec(proto, '-', c, 'Bytecode n-gram', WB[c], WB[c] >= .5)
    for var in ('original', 'nocommstr'):
        # The source model is trained on unmodified code only; renamed code is seen at test time only.
        P1, P1i = oof(tfidf_src, {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}, y, FO, ('clean', 'obfuscated'))
        R = evaluate(P1, WB, WBi, D['HITS'][var], FLG, y, FO, P1_inner=P1i)
        CB = combine(P1, WB, y, FO, P1_inner=P1i, W2b_inner=WBi)
        for c in R:
            for m, name in NAMES: rec(proto, var, c, name, *R[c][m])
            rec(proto, var, c, 'TF-IDF + bytecode mean', *CB[c]['mean']); rec(proto, var, c, 'TF-IDF + bytecode stacked LR', *CB[c]['stack'])
            # The combination against each of its parts and against the cascade.
            for name, a_, b_ in (('mean vs TF-IDF', CB[c]['mean'][1], R[c]['tuned'][1]), ('mean vs bytecode', CB[c]['mean'][1], WB[c] >= .5),
                                 ('mean vs cascade_bytecode', CB[c]['mean'][1], R[c]['cascade_bytecode'][1]),
                                 ('stack vs TF-IDF', CB[c]['stack'][1], R[c]['tuned'][1]), ('stack vs mean', CB[c]['stack'][1], CB[c]['mean'][1])):
                a, b, pv = mcnemar(y, a_, b_); lo, hi = ci_mcc(a_, b_)
                tests.append(dict(protocol=proto, variant=var, condition=c, comparison=name, n_first_only_right=a, n_second_only_right=b, p=pv,
                                  dMCC=matthews_corrcoef(y, a_) - matthews_corrcoef(y, b_), dMCC_lo=lo, dMCC_hi=hi))
            for casc in ('cascade_bytecode', 'cascade_forta'):
                a, b, pv = mcnemar(y, R[c][casc][1], R[c]['tuned'][1]); lo, hi = ci_mcc(R[c][casc][1], R[c]['tuned'][1])
                tests.append(dict(protocol=proto, variant=var, condition=c, comparison=f'{casc} vs TF-IDF', n_first_only_right=a,
                                  n_second_only_right=b, p=pv, dMCC=matthews_corrcoef(y, R[c][casc][1]) - matthews_corrcoef(y, R[c]['tuned'][1]),
                                  dMCC_lo=lo, dMCC_hi=hi))
    print(proto, 'split done', flush=True)

# Rule-based tools on their own: all eleven Forta-style groups at 0.5, and CRPWarner with any flag.
H = D['HITS']['original']; full = {c: (H[c] * WEIGHTS).sum(1) / WEIGHTS.sum() for c in H}
for c in ('clean', 'obfuscated'):
    rec('standard', 'original', c, 'Forta-style rules (all groups)', full[c], full[c] >= .5)
    any_flag = FLG[c].any(1); rec('standard', '-', c, 'CRPWarner (any flag)', any_flag.astype(float), any_flag)


def text_only(s):
    """Comments and string literals of a file, without any code."""
    return ' '.join(re.findall(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'', s, flags=re.S))


CS = {c: [text_only(s) for s in D['SRC']['original'][c]] for c in ('clean', 'obfuscated')}
same_text = np.mean([a == b for a, b in zip(CS['clean'], CS['obfuscated'])])
for proto, FO in (('standard', f), ('grouped', gf)):
    P, _ = oof(tfidf_src, CS, y, FO, ('clean', 'obfuscated'), inner=False)
    for c in P: rec(proto, 'comments+strings only', c, 'TF-IDF', P[c], P[c] >= .5)


def file_stats(s):
    """Compiler version, file length, number of contracts, license line, flattener marker."""
    v = re.search(r'pragma solidity[^0-9]*0\.(\d+)\.(\d+)', s)
    return [int(v.group(1)) * 100 + int(v.group(2)) if v else -1, len(s), len(re.findall(r'\b(contract|library|interface)\s+\w+', s)),
            int('SPDX-License-Identifier' in s), int('// File:' in s)]


# Trained on the statistics of unmodified files; renamed files are scored with the same trees.
ST = {c: np.array([file_stats(s) for s in D['SRC']['original'][c]]) for c in ('clean', 'obfuscated')}
for proto, FO, conds in (('standard', f, ('clean', 'obfuscated')), ('grouped', gf, ('clean',))):
    ps = {c: np.zeros(n) for c in conds}
    for k in range(5):
        tr, te = FO != k, FO == k
        tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(ST['clean'][tr], y[tr])
        for c in conds: ps[c][te] = tree.predict_proba(ST[c][te])[:, 1]
    for c in conds: rec(proto, 'five file statistics', c, 'Decision tree', ps[c], ps[c] >= .5)

T = pd.DataFrame(rows); T.to_csv(out('main_results.csv'), index=False)
M = pd.DataFrame(tests); M.to_csv(out('cascade_tests.csv'), index=False)
pd.concat(preds).to_csv(out('predictions_tfidf_bytecode.csv'), index=False)

# Dataset statistics quoted in Section 3.
meta = pd.read_excel(path('data', 'TM-RugPull_v1_metadata.xlsx')).iloc[D['keep'] - 1]
gs = pd.Series(grp).value_counts()
ds = dict(projects=n, rug_pulls=int(y.sum()), legitimate=int((y == 0).sum()), chains=meta['Blockchain'].value_counts().to_dict(),
          start_years=pd.to_datetime(meta['project starting date'], errors='coerce').dt.year.value_counts().sort_index().to_dict(),
          with_bytecode=int(sum(o is not None for o in D['OPC']['clean'])), near_duplicate_groups=int(len(gs)),
          groups_with_more_than_one=int((gs > 1).sum()), contracts_in_such_groups=int(gs[gs > 1].sum()), largest_group=int(gs.max()),
          groups_with_both_labels=int(sum(len(set(y[grp == g])) > 1 for g in gs.index)),
          share_comments_strings_identical_after_renaming=float(same_text),
          crpwarner_timeouts={c: int(D['TIMEOUT'][c].sum()) for c in D['TIMEOUT']})
# Further numbers quoted in Sections 3, 6.1 and 6.2.
src = D['SRC']['original']['clean']; stp = D['SRC']['nocommstr']['clean']
ds['share_of_characters_in_comments_and_strings'] = 1 - sum(map(len, stp)) / sum(map(len, src))
for name, pat in (('t.me links', r't\.me/'), ('OpenZeppelin', r'OpenZeppelin'), ('web links', r'https?://')):
    hit = np.array([re.search(pat, s_) is not None for s_ in src])
    ds[f'share with {name} (rug pulls, legitimate)'] = [float(hit[y == 1].mean()), float(hit[y == 0].mean())]
crp = pd.read_csv(path('crpwarner', 'results', 'crpwarner_training_original.csv')).set_index('GroupID').reindex(D['keep'])
ds['crpwarner_any_flag_share'] = float(crp[['HiddenMint', 'LeakingToken', 'LimitingSell']].fillna(0).values.any(1).mean())
hm = crp['HiddenMint'].fillna(0).values > 0
ds['crpwarner_hidden_mint (legitimate, rug pulls)'] = [int(hm[y == 0].sum()), int(hm[y == 1].sum())]
st = pd.to_datetime(meta['project starting date'], errors='coerce').reset_index(drop=True)
ft = pd.to_datetime(pd.Series(first_transfer_dates(D)), errors='coerce')
ds['start_dates_before_2016'] = int((st.dt.year < 2016).sum())
ds['first_transfer_available'] = int(ft.notna().sum())
ds['start_and_first_transfer_more_than_365_days_apart'] = int(((st - ft).abs().dt.days > 365).sum())
json.dump(ds, open(out('dataset_statistics.json'), 'w'), indent=1, default=str)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(T.round(3).to_string(index=False)); print(M.round(4).to_string(index=False))
