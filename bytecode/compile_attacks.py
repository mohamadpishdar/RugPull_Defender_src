"""Recompile every training contract under compiler settings that an attacker controls.

Renaming leaves the opcodes of a contract almost unchanged by construction. The bytecode-level
counterpart of renaming is a change of the compiler release or of its settings, which the deployer
of a token chooses freely. This script recompiles the main contract of every first-release project,
original and renamed, under four such changes, with the same static solc binaries and the same
main-contract rule as crpwarner/tools/prepare_bytecode.py:

  default         the setting of the released bytecode (used only to check that the pipeline
                  reproduces bytecode/training_runtime_bytecode.zip exactly)
  optimizer       the default release with the optimizer on (200 runs)
  oldest_release  the oldest release that satisfies every version pragma of the file and differs
                  from the default release; optimizer off
  newest_release  the newest release that satisfies every version pragma and differs from the
                  default release, with that release's own default EVM version; optimizer off
  via_ir          the default release with the IR-based code generator and the optimizer on, for
                  releases from 0.8.13 onwards

A variant that does not apply to a file (an exact pragma that allows no other release, a file whose
pragma had to be relaxed, a release without via-IR) is recorded as not applicable, and the default
bytecode stands for it in the evaluation. A variant that applies but does not compile is recorded as
failed. The evaluation in evaluation/10_compiler_attack.py reports both counts.

Output: bytecode/attacks/<variant>/<clean|obfuscated>/<number>.hex and bytecode/attacks/log.csv
Usage:  python3 compile_attacks.py [--jobs 2] [--only 1,2,3]
"""
import argparse, json, os, re, subprocess, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import semantic_version as sv

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'crpwarner', 'tools'))
import prepare_bytecode as PB                       # release list, pragma parsing, main-contract rule

PB.SOLC_DIR = os.environ.get('RPD_SOLC_DIR', os.path.join(HERE, 'solc_bin'))
OUT = os.path.join(HERE, 'attacks')
VARIANTS = ['default', 'optimizer', 'oldest_release', 'newest_release', 'via_ir']


def allowed(source):
    """Every release in the list of prepare_bytecode.py that satisfies all version pragmas, oldest first."""
    ok = list(PB.VERSIONS)
    for spec in re.findall(r'pragma\s+solidity\s+([^;]+);', source):
        try:
            npm = sv.NpmSpec(re.sub(r'\s+', ' ', spec.strip())); ok = [v for v in ok if v in npm]
        except ValueError:
            pass
    return [str(v) for v in sorted(ok)]


def solc(version, path, extra, evm_default):
    """Compile once; {contract: runtime bytecode} or None. The EVM version follows prepare_bytecode.py
    (London from 0.8.7) unless evm_default is set, in which case the release's own default is used."""
    evm = [] if evm_default or sv.Version(version) < sv.Version('0.8.7') else ['--evm-version', 'london']
    try:
        r = subprocess.run([PB.get_solc(version), '--combined-json', 'bin-runtime'] + evm + extra + [path],
                           capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return None
    if r.returncode != 0 or not r.stdout.strip(): return None
    try:
        return {k.split(':')[-1]: v['bin-runtime'] for k, v in json.loads(r.stdout)['contracts'].items()}
    except (KeyError, ValueError):
        return None


def plan(variant, default_release, relaxed, clean_source):
    """(release, extra flags, use release default EVM) for a variant, or None when it does not apply."""
    if variant == 'default': return default_release, [], False
    if variant == 'optimizer': return default_release, ['--optimize', '--optimize-runs', '200'], False
    if variant == 'via_ir':
        if sv.Version(default_release) < sv.Version('0.8.13'): return None
        return default_release, ['--via-ir', '--optimize'], False
    if relaxed: return None
    others = [v for v in allowed(clean_source) if v != default_release]
    if not others: return None
    return (others[0], [], False) if variant == 'oldest_release' else (others[-1], [], True)


def job(args):
    cond, gid, source, clean_source, release, relaxed, main = args
    tmp = f'/tmp/rpd_{cond}_{gid}.sol'          # same path as prepare_bytecode.py, so the metadata hash matches too
    src = re.sub(r'pragma\s+solidity[^;]*;', '', source) if relaxed else source
    with open(tmp, 'w') as fh: fh.write(src)
    rows = []
    for variant in VARIANTS:
        p = plan(variant, release, relaxed, clean_source)
        rec = dict(number=gid, condition=cond, variant=variant, release=None, status='not applicable', bytes=None)
        if p:
            version, extra, evm_default = p; rec['release'] = version
            bins = solc(version, tmp, extra, evm_default)
            code = None
            if bins:
                if main and bins.get(main): code = bins[main]
                else:
                    leaves, concrete = PB.leaf_contracts(source)
                    cands = [(n, bins[n]) for n in leaves if bins.get(n)] or [(n, b) for n, b in bins.items() if b and n in concrete]
                    if cands: code = max(cands, key=lambda t: len(t[1]))[1]
            if code:
                os.makedirs(os.path.join(OUT, variant, cond), exist_ok=True)
                with open(os.path.join(OUT, variant, cond, f'{gid}.hex'), 'w') as fh: fh.write(code)
                rec.update(status='compiled', bytes=len(code) // 2)
            else:
                rec['status'] = 'failed'
        rows.append(rec)
    os.remove(tmp)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', type=int, default=os.cpu_count()); ap.add_argument('--only', default='')
    a = ap.parse_args()
    src = {c: PB.read_zip(os.path.join(ROOT, 'data', 'sources', z)) for c, z in
           (('clean', 'flatten_source_code_noheader.zip'), ('obfuscated', 'obfuscated_contracts_noheader.zip'))}
    logs = {c: pd.read_csv(os.path.join(HERE, f'training_compile_log_{f}.csv')).set_index('GroupID')
            for c, f in (('clean', 'original'), ('obfuscated', 'renamed'))}
    only = {int(x) for x in a.only.split(',') if x}
    jobs = []
    for c in ('clean', 'obfuscated'):
        for gid, r in logs[c].iterrows():
            if pd.isna(r.solc) or (only and gid not in only): continue
            jobs.append((c, int(gid), src[c][gid], src['clean'][gid], str(r.solc).split()[0], 'relaxed' in str(r.solc), r.main))
    # Download each needed release once, before the parallel part.
    need = set()
    for c, gid, s, cs, rel, relaxed, _ in jobs:
        for v in VARIANTS:
            p = plan(v, rel, relaxed, cs)
            if p: need.add(p[0])
    for v in sorted(need, key=sv.Version): PB.get_solc(v)
    print(len(jobs), 'compilations of', len(VARIANTS), 'variants;', len(need), 'releases', flush=True)
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            rows += r
            if i % 100 == 0: print(i, flush=True)
    log = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); log.to_csv(os.path.join(OUT, 'log.csv'), index=False)
    print(log.groupby(['condition', 'variant']).status.value_counts().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main()
