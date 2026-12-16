"""Does training on several compiler settings remove the effect of the compiler attack? (Section 6.3, Figure 5)

10_compiler_attack.py shows that the optimizer and the IR-based code generator move the bytecode
scores far from those of the default compilation. Here the bytecode model of every outer fold is
trained on the default bytecode of its training contracts together with their optimizer and via-IR
compilations (where they exist), and scored on the default and on the attacked bytecode of the test
fold. Only training contracts are recompiled for training, so no test contract is seen. Grouped split.

Output in results/: compiler_augmentation.csv
"""
from common import *

VARIANTS = ['optimizer', 'oldest_release', 'newest_release', 'via_ir']
D = load(); y, n = D['y'], len(D['y']); FO = grouped_folds()[0]
alog = attack_builds()


def attacked(v, c):
    st = alog[(alog.variant == v) & (alog.condition == c)].set_index('number').status.reindex(D['keep'])
    docs = []
    for i, num in enumerate(D['keep']):
        p = path('bytecode', 'attacks', v, c, f'{num}.hex')
        docs.append(opcodes(open(p).read()) if st.iloc[i] == 'compiled' and os.path.exists(p) else D['OPC'][c][i])
    return docs


ATT = {v: {c: attacked(v, c) for c in ('clean', 'obfuscated')} for v in VARIANTS}
OWN = {v: [ATT[v]['clean'][i] if ATT[v]['clean'][i] != D['OPC']['clean'][i] else None for i in range(n)] for v in ('optimizer', 'via_ir')}

WA = {v: {c: np.zeros(n) for c in ('clean', 'obfuscated')} for v in ['none'] + VARIANTS}
for k in np.unique(FO):
    tr, te = np.where(FO != k)[0], np.where(FO == k)[0]
    docs = [D['OPC']['clean'][i] for i in tr]; yt = list(y[tr])
    for v in ('optimizer', 'via_ir'):                                    # extra training documents, training contracts only
        extra = [(OWN[v][i], y[i]) for i in tr if OWN[v][i] is not None]
        docs += [d for d, _ in extra]; yt += [t for _, t in extra]
    keys = [(v, c) for v in ['none'] + VARIANTS for c in ('clean', 'obfuscated')]
    tests = [[(D['OPC'][c] if v == 'none' else ATT[v][c])[i] for i in te] for v, c in keys]
    outs = fit_predict(tfidf_byte, docs, np.array(yt), tests, base=y[tr].mean())
    for (v, c), o in zip(keys, outs): WA[v][c][te] = o
    print('fold', k, 'training documents', len(docs), flush=True)

rows = []
for var in ('original', 'nocommstr'):
    P1, _ = oof(tfidf_src, {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}, y, FO, ('clean', 'obfuscated'), inner=False)
    for v in ['none'] + VARIANTS:
        for c in ('clean', 'obfuscated'):
            W = WA[v][c]; mean = (P1[c] + W) / 2
            if var == 'original': rows.append(dict(variant='-', condition=c, attack=v, model='Bytecode n-gram (augmented)', **metrics(y, W, W >= .5)))
            rows.append(dict(variant=var, condition=c, attack=v, model='TF-IDF + bytecode mean (augmented)', **metrics(y, mean, mean >= .5)))
T = pd.DataFrame(rows); T.to_csv(out('compiler_augmentation.csv'), index=False)
pd.set_option('display.width', 250)
print(T.pivot_table(index=['variant', 'condition', 'model'], columns='attack', values='MCC').round(3).to_string())
print(T.pivot_table(index=['variant', 'condition', 'model'], columns='attack', values='AUC').round(3).to_string())
