"""Does the bytecode model only recognize the compiler release? (Section 6.2, Table 3)

The compiler release of a contract is chosen from its version pragma and so reflects its template and
its period. If the bytecode model learned little more than the release, a model of the release and
the bytecode length alone would do almost as well. Under the grouped split, the script compares:

  * a class-balanced logistic regression on the release (one-hot) and the log bytecode length,
  * the bytecode model on its own, overall and within every release with at least 30 contracts
    and at least 5 of each class,
  * a stacked logistic regression on the bytecode score, the release and the length, fitted on the
    inner out-of-fold bytecode scores of the training folds (nested like the other combinations).

Only the 914 projects whose main contract compiled are used. The release-and-length model is also
reported under the standard split, for unmodified and renamed code (Table 3).
Output in results/: compiler_check.csv, compiler_check_within_release.csv.
"""
from sklearn.preprocessing import OneHotEncoder
from common import *

D = load(); y = D['y']; gf, _ = grouped_folds()
WB, WBi = bytecode_oof(D, gf, 'grouped')
log = pd.read_csv(path('bytecode', 'training_compile_log_original.csv')).set_index('GroupID').reindex(D['keep'])
has = np.array([o is not None for o in D['OPC']['clean']])
release = log.solc.astype(str).str.split().str[0].values
length = np.log(log.bytes.values.astype(float))
idx = np.where(has)[0]; yy, ff = y[idx], gf[idx]
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(release[idx].reshape(-1, 1))


def feats(ix, bytecode_score=None):
    X = np.c_[enc.transform(release[ix].reshape(-1, 1)), (length[ix] - length[idx].mean()) / length[idx].std()]
    return X if bytecode_score is None else np.c_[X, bytecode_score]


rows = []
p_rl = np.zeros(len(idx)); p_st = np.zeros(len(idx))
for k in range(5):
    tr, te = ff != k, ff == k
    lr = LogisticRegression(class_weight='balanced', max_iter=2000).fit(feats(idx[tr]), yy[tr])
    p_rl[te] = lr.predict_proba(feats(idx[te]))[:, 1]
    st = LogisticRegression(class_weight='balanced', max_iter=2000).fit(feats(idx[tr], WBi[k][idx[tr]]), yy[tr])
    p_st[te] = st.predict_proba(feats(idx[te], WB['clean'][idx[te]]))[:, 1]
for name, s in (('release + log length', p_rl), ('bytecode model', WB['clean'][idx]), ('bytecode + release + log length (stacked)', p_st)):
    rows.append(dict(model=name, AUC=roc_auc_score(yy, s), MCC=matthews_corrcoef(yy, s >= .5), n=len(idx)))
# Release and length under the standard split, for unmodified and renamed code (Table 3).
LR_ = pd.read_csv(path('bytecode', 'training_compile_log_renamed.csv')).set_index('GroupID').reindex(D['keep'])
rel_r = LR_.solc.astype(str).str.split().str[0].values; len_r = np.log(LR_.bytes.values.astype(float))
def feats_c(ix, renamed):
    r, l = (rel_r, len_r) if renamed else (release, length)
    return np.c_[enc.transform(r[ix].reshape(-1, 1)), (l[ix] - length[idx].mean()) / length[idx].std()]
sf = D['fold'][idx]; ps = {False: np.zeros(len(idx)), True: np.zeros(len(idx))}
for k in range(5):
    tr, te = sf != k, sf == k
    lr = LogisticRegression(class_weight='balanced', max_iter=2000).fit(feats_c(idx[tr], False), yy[tr])
    for rn in ps: ps[rn][te] = lr.predict_proba(feats_c(idx[te], rn))[:, 1]
for rn, s_ in ps.items():
    rows.append(dict(model='release + log length (standard split, ' + ('renamed' if rn else 'unmodified') + ')', AUC=roc_auc_score(yy, s_), MCC=matthews_corrcoef(yy, s_ >= .5), n=len(idx)))
T = pd.DataFrame(rows); T.to_csv(out('compiler_check.csv'), index=False)

within = []
for r in pd.Series(release[idx]).value_counts().index:
    m = release[idx] == r
    if m.sum() >= 30 and min(yy[m].sum(), (1 - yy[m]).sum()) >= 5:
        within.append(dict(release=r, n=int(m.sum()), rug_share=yy[m].mean(), AUC=roc_auc_score(yy[m], WB['clean'][idx][m])))
W = pd.DataFrame(within); W.to_csv(out('compiler_check_within_release.csv'), index=False)
print(T.round(3).to_string(index=False)); print(W.round(3).to_string(index=False))
