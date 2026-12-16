"""Compiler attack: the bytecode-level counterpart of renaming (Section 6.3, Figure 5).

An attacker who deploys a token also chooses the compiler release and its settings. The script
scores the bytecode compiled under such choices (bytecode/compile_attacks.py) with models that were
trained, in every fold, on the default compilation only, exactly as in the other experiments:

  optimizer       default release, optimizer on
  oldest_release  oldest other release allowed by the version pragmas
  newest_release  newest other release allowed by the version pragmas, with its own default EVM version
  via_ir          default release with the IR-based code generator and the optimizer (0.8.13 and later)

Where a variant does not apply to a contract, or does not compile, the attacker cannot use it and
the default bytecode stands; the share of contracts whose bytecode really changed is reported.
The source side is unchanged (unmodified code) or renamed, and the source variants are the original
and the stripped code. Detectors: the bytecode model, the plain mean, the stacked LR and the gated
cascade, each with the settings it would have had without the attack. CRPWarner was not rerun on the
attacked bytecode, so the cascade keeps the flags of the default compilation.

Output in results/: compiler_attack.csv (all contracts), compiler_attack_changed_only.csv
(only the contracts whose bytecode the variant changed).
"""
from common import *

VARIANTS = ['optimizer', 'oldest_release', 'newest_release', 'via_ir']
D = load(); y, n = D['y'], len(D['y']); FLG = D['FLAGS']
alog = attack_builds()

# Opcode documents per variant and condition; the default bytecode stands where a variant is not usable.
ATT, CHANGED = {}, {}
for v in VARIANTS:
    ATT[v], CHANGED[v] = {}, {}
    for c in ('clean', 'obfuscated'):
        st = alog[(alog.variant == v) & (alog.condition == c)].set_index('number').status.reindex(D['keep'])
        docs, ch = [], []
        for i, num in enumerate(D['keep']):
            p = path('bytecode', 'attacks', v, c, f'{num}.hex')
            if st.iloc[i] == 'compiled' and os.path.exists(p):
                o = opcodes(open(p).read()); docs.append(o); ch.append(o != D['OPC'][c][i])
            else:
                docs.append(D['OPC'][c][i]); ch.append(False)
        ATT[v][c], CHANGED[v][c] = docs, np.array(ch)
    print(v, {c: f"{CHANGED[v][c].sum()} contracts changed, status " + str(alog[(alog.variant == v) & (alog.condition == c)].status.value_counts().to_dict())
              for c in ('clean', 'obfuscated')}, flush=True)

# Check that the pipeline reproduces the released bytecode (executable part; the metadata is stripped).
dl = alog[alog.variant == 'default']
same = sum(opcodes(open(path('bytecode', 'attacks', 'default', r.condition, f'{r.number}.hex')).read()) ==
           D['OPC'][r.condition][list(D['keep']).index(r.number)] for r in dl.itertuples()
           if r.status == 'compiled' and r.number in set(D['keep']))
print('default recompilation identical to the released opcodes:', same, 'of', int((dl.status == 'compiled').sum() - (~dl.number.isin(D['keep'])).sum()))

rows, rows_ch = [], []
for split, FO in (('grouped', grouped_folds()[0]), ('standard', D['fold'])):
    # Bytecode model trained per fold on the default compilation, scoring default and attacked bytecode.
    WB, WBi = bytecode_oof(D, FO, split)
    WA = {v: {c: np.zeros(n) for c in ('clean', 'obfuscated')} for v in VARIANTS}
    for k in np.unique(FO):
        tr, te = np.where(FO != k)[0], np.where(FO == k)[0]
        tests = [[ATT[v][c][i] for i in te] for v in VARIANTS for c in ('clean', 'obfuscated')]
        outs = fit_predict(tfidf_byte, [D['OPC']['clean'][i] for i in tr], y[tr], tests)
        for (v, c), o in zip([(v, c) for v in VARIANTS for c in ('clean', 'obfuscated')], outs): WA[v][c][te] = o
    for var in ('original', 'nocommstr'):
        P1, P1i = oof(tfidf_src, {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}, y, FO, ('clean', 'obfuscated'))
        # Settings of the cascade and of the stacked LR, chosen on the default compilation (inner folds).
        cfg, stk = {}, {}
        for k in np.unique(FO):
            tr = FO != k
            kf = prune_flags(FLG['clean'][tr], y[tr]); FL = FLG['clean'][:, kf].any(1) if kf else np.zeros(n, bool)
            cfg[k] = (tune(P1i[k][tr], WBi[k][tr], FL[tr], y[tr])[1], kf)
            stk[k] = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000).fit(np.c_[P1i[k][tr], WBi[k][tr]], y[tr])
        for v in ['none'] + VARIANTS:
            for c in ('clean', 'obfuscated'):
                W = WB[c] if v == 'none' else WA[v][c]
                casc, stack = np.zeros(n), np.zeros(n)
                casc_p = np.zeros(n, bool)
                for k in np.unique(FO):
                    te = FO == k; g, kf = cfg[k]
                    FL = FLG[c][:, kf].any(1) if kf else np.zeros(n, bool)
                    s, p = EV.cascade(P1[c][te], W[te], FL[te], *g); casc[te] = s; casc_p[te] = p
                    stack[te] = stk[k].predict_proba(np.c_[P1[c][te], W[te]])[:, 1]
                mean = (P1[c] + W) / 2
                dets = {'Bytecode n-gram': (W, W >= .5), 'TF-IDF + bytecode mean': (mean, mean >= .5),
                        'TF-IDF + bytecode stacked LR': (stack, stack >= .5), 'TF-IDF + bytecode cascade': (casc, casc_p)}
                ch = np.zeros(n, bool) if v == 'none' else CHANGED[v][c]
                for name, (s, p) in dets.items():
                    if name == 'Bytecode n-gram' and var != 'original': continue          # does not depend on the source variant
                    rows.append(dict(split=split, variant=var, condition=c, attack=v, model=name, changed=int(ch.sum()), **metrics(y, s, p)))
                    if v != 'none' and ch.sum() >= 20:
                        base = {'Bytecode n-gram': WB[c] >= .5, 'TF-IDF + bytecode mean': (P1[c] + WB[c]) / 2 >= .5}.get(name)
                        r = dict(split=split, variant=var, condition=c, attack=v, model=name, n=int(ch.sum()),
                                 MCC_attacked=matthews_corrcoef(y[ch], p[ch]), AUC_attacked=roc_auc_score(y[ch], s[ch]))
                        if base is not None:
                            r['MCC_default_same_contracts'] = matthews_corrcoef(y[ch], base[ch])
                            a, b, pv = mcnemar(y, base, p, ch); r.update(default_only_right=a, attacked_only_right=b, p=pv)
                        rows_ch.append(r)
        print(split, var, 'done', flush=True)
T = pd.DataFrame(rows); T.to_csv(out('compiler_attack.csv'), index=False)
C = pd.DataFrame(rows_ch); C.to_csv(out('compiler_attack_changed_only.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print(T[T.split == 'grouped'].pivot_table(index=['variant', 'condition', 'model'], columns='attack', values='MCC').round(3).to_string())
print(C[C.split == 'grouped'].round(3).to_string(index=False))
