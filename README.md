# Rug-Pull Defender

Code, data and predictions for the paper *Rug-Pull Defender: Combining Source Code and Bytecode for Renaming-Robust Rug-Pull Detection* (Mohammad Pishdar, Fatemeh Shoaei, Bahar Kaviani and Bert Lagaisse).

Rug-Pull Defender scores a token contract with two models and takes the mean of their two probabilities. The first is a TF-IDF model of the verified source code. The second is an opcode n-gram model of the compiled runtime bytecode, which identifiers, comments and string literals never reach, so it is almost unaffected when an attacker renames the contract or removes its comments. The combination has no tuned parameter: a contract is flagged when the mean is 0.5 or more. A gated cascade that also uses CRPWarner flags, our first design, is kept as a baseline together with a stacked logistic regression. No renamed contract is used for training or tuning.

The repository contains everything needed to reproduce the numbers, tables and figures of the paper on a CPU, together with the scripts and notebooks that produced the GPU and CRPWarner inputs.

## What the study finds

* A TF-IDF model of the source performs as well as a fine-tuned CodeBERT on unmodified code (AUC 0.900 against 0.892), and a model that sees only comments and string literals reaches 0.883.
* Template duplication inflates every learned model. Under a split that keeps near-duplicate contracts in the same fold, the AUC of every model drops by 0.02 to 0.04.
* Renaming identifiers hurts the source models, CodeBERT far more than TF-IDF, and removing comments and strings hurts them further.
* Under the grouped split, the mean of the two models raises the MCC on renamed code from 0.470 to 0.583, and from 0.409 to 0.589 once comments and strings are also removed (Holm-adjusted p < 0.001 in both settings). On unmodified code it matches or exceeds the source model (0.592 against 0.548). It is at least as good as the gated cascade in seven of the eight standard and grouped settings, and a stacked logistic regression adds nothing over it.
* The bytecode model does not merely recognize the compiler release. Release and bytecode length alone give an AUC of 0.59, the bytecode model reaches 0.75 to 0.92 within single releases, and stacking release and length on it changes nothing (0.866 against 0.865).
* Recompiling the test contracts with the optimizer or the IR-based code generator lowers the MCC of the bytecode model from 0.54 to 0.11 and 0.19 when it was trained on default builds only. Training on optimizer and via-IR builds of the training contracts removes this effect (MCC 0.52 to 0.55 under every compiler setting tested).
* A cascade built on Forta-style rules and CRPWarner gives no gain that holds across five CodeBERT training runs.
* The external set is a seeded random sample of small CoinGecko tokens. Of the 39 that two reviewers judged clean, about two in five are still flagged. The method is meant for ranking contracts for review, not for automatic verdicts.

## Repository layout

| Folder | Content |
|---|---|
| [`data/`](data/README.md) | TM-RugPull v2: labels and metadata, flattened sources (original and renamed), the 62 external projects, and all splits |
| [`bytecode/`](bytecode/README.md) | Runtime bytecode of every main contract, compiler settings, and the scripts that rebuild the external bytecode |
| [`crpwarner/`](crpwarner/README.md) | CRPWarner flags and timeouts for all contracts, the compile and analysis tools, and the notebooks that ran them |
| [`rules/`](rules/README.md) | The eleven Forta-style rule groups used by the comparison cascade |
| [`codebert/`](codebert/README.md) | CodeBERT training scripts and notebooks, and its out-of-fold and external predictions for five seeds |
| [`preprocessing/`](preprocessing/README.md) | Fetching and flattening of the sources, removal of the label-leaking header, identifier renaming, removal of comments and strings, and collection of the external projects |
| `evaluation/` | The shared module and one script per experiment (see below) |
| `results/` | Outputs of the evaluation scripts, including all predictions of the TF-IDF and bytecode models |
| `docs/` | The pre-specified script of the bytecode experiment, kept as it was written |

## Reproducing the paper

The evaluation runs on a CPU in about 40 minutes and needs Python 3.12 or later. Scripts 10 and 11 read the bytecode recompiled with other compiler settings from `bytecode/attacks_runtime_bytecode.zip`; `bytecode/compile_attacks.py` rebuilds it in about an hour (see [`bytecode/README.md`](bytecode/README.md)).

```bash
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` runs the scripts in `evaluation/` in order and writes every output to `results/`. Each script starts with a short description of what it computes.

| Script | Paper | Main outputs |
|---|---|---|
| `01_grouped_split.py` | Section 3.4, Section 5 | `data/splits/grouped_split.csv` |
| `02_main_results.py` | Tables 2 and 3, Figures 2 and 3, Section 3 statistics | `main_results.csv`, `cascade_tests.csv`, `predictions_tfidf_bytecode.csv`, `dataset_statistics.json` |
| `03_codebert_seeds.py` | CodeBERT results of Section 6.1 and Table 3, Figure 4 | `codebert_per_seed.csv`, `codebert_tests.csv` |
| `04_temporal_split.py` | Section 6.4, Table 4, Figure 6, primary tests | `temporal_results.csv`, `primary_tests.csv`, `secondary_tests.csv`, `data/splits/temporal_split.csv`; with `--dates first_transfer` the same files with the suffix `_first_transfer` |
| `05_operating_points.py` | Section 6.5, Figure 7 | `operating_points.csv` |
| `06_crpwarner_timeouts.py` | Appendix A | `crpwarner_timeouts.csv` |
| `07_external_projects.py` | Section 6.4, Table 5 | `external_flag_rates.csv` |
| `08_figures.py` | Figures 2 to 7 | `results/figures/*.pdf` |
| `09_compiler_check.py` | Section 6.2, Table 3 | `compiler_check.csv`, `compiler_check_within_release.csv` |
| `10_compiler_attack.py` | Section 6.3, Figure 5 | `compiler_attack.csv`, `compiler_attack_changed_only.csv` |
| `11_compiler_augmentation.py` | Section 6.3, Figure 5 | `compiler_augmentation.csv` |

The first script that loads the data parses all inputs and keeps a cache in `.cache/`. Delete that folder to force a fresh parse.

## Evaluation protocol in brief

* **Training data.** All detectors are trained on unmodified code. Renamed code is seen only at test time.
* **Splits.** The standard split is the stratified five-fold assignment of the first release. The grouped split, which is the main protocol, places every near-duplicate group in a single fold. The temporal split trains on the 763 oldest projects and tests on the 191 newest. It is run twice, once ordered by the project start date of the metadata and once by the date of the first on-chain transfer of the token. The metadata sometimes gives the date of the project or of an underlying asset rather than of the token: nine start dates fall before 2016 (the earliest in 2002), and for 202 projects the start date and the first transfer lie more than a year apart. The first transfer is missing for 44 projects, which keep their start date.
* **Nested tuning.** The mean has nothing to tune. For the baselines, the threshold of the source model, the five cascade settings and the stacked logistic regression are fitted on inner out-of-fold scores of the training folds only. The labels of a test fold never reach the models or the search that score it. CodeBERT is the one exception (see below).
* **Seeds.** TF-IDF, the bytecode model, the mean and the cascade search contain no random step and are reported from a single run. CodeBERT is reported over seeds 42, 1, 2, 3 and 4.
* **Statistics.** MCC is the main metric, with balanced accuracy and AUC. Intervals are 95% percentile intervals from 2,000 bootstrap resamples. Paired comparisons use McNemar's exact test. The comparisons of the mean with each of its two models under the three splits, two source variants and two conditions (24 tests) form the primary family. The comparisons with the cascade and the stacked logistic regression, and those with CodeBERT, form further families. Each family is adjusted with Holm's procedure.

## Reproducibility notes

* **Deterministic part.** Everything in `evaluation/` is deterministic. Running `run_all.sh` again gives the same files.
* **CodeBERT runs.** CodeBERT was trained on NVIDIA T4 and L4 GPUs in Google Colab with deterministic kernels and pinned model weights. A different GPU model or library version can change the fine-tuned weights slightly, which is why the paper reports five seeds. The manifests in `codebert/predictions/` record the environment of every session.
* **CodeBERT tuning.** Retraining CodeBERT inside every outer fold was too expensive. Its threshold, cascades and stacked combiner are therefore tuned on the out-of-fold scores of the other outer folds, which come from models that saw the labels of the test fold. The CodeBERT comparisons may be slightly optimistic. The TF-IDF and bytecode results are fully nested.
* **CodeBERT training set.** The CodeBERT runs use the five folds of the first release over all 1,000 projects. The 46 projects that TM-RugPull v2 excludes were therefore part of the CodeBERT training folds, although they are never scored. The TF-IDF and bytecode models are trained on the 954 v2 projects only.
* **Colab notebooks.** The notebooks were run with an earlier folder layout, in which the scripts lived in `/content/rpd/scripts` and `/content/rpd/crpwarner_tools`. Point these paths to `codebert/`, `preprocessing/`, `evaluation/` and `crpwarner/tools/` before running a notebook again.
* **CRPWarner and hardware.** A CRPWarner analysis that reaches its time limit keeps the flags it found so far, so the flags depend on the speed of the machine. Our runs used Google Colab CPU runtimes with high memory, one analysis per core and 300 seconds per contract: 12 cores for the training contracts and 8 cores for the external contracts. Appendix A of the paper and `06_crpwarner_timeouts.py` show that treating timeouts as missing changes no conclusion.

## Limitations

The renaming tool changes identifiers only and leaves control flow and layout intact, so it represents a weak attacker. Stronger source obfuscation such as BiAn was not evaluated. At the bytecode level, compiler releases, the optimizer and the IR-based code generator were tested, but an attacker could also use settings outside this set, such as other optimizer runs or hand-written assembly. The legitimate training projects were selected from security-rating platforms and are mostly established tokens, while most rug pulls are small template tokens, so part of what any model learns is the difference in origin. Forty training projects and sixteen external projects have no bytecode. Ninety-five percent of the projects come from Ethereum and BNB Smart Chain.

## Data use

The source files are verified contract code published on public block explorers. The label-leaking header that the first release placed at the top of every file has been removed from all files in this repository. The external projects carry a review outcome, not a verdict about the people behind them, and should not be used to accuse any project of fraud.

## License

The code is released under the MIT License (`LICENSE`). The dataset in `data/` is released under the Creative Commons Attribution 4.0 International license.

## Citation

If you use the dataset, please cite:

> M. Pishdar, B. Lagaisse, F. Shoaei, M. Bag-Mohammadi, M. Karami. TM-RugPull: A Temporally Sound Multimodal Dataset for Early Rug-Pull Detection. 11th IEEE European Symposium on Security and Privacy (EuroS&P 2026), Lisbon, Portugal, 2026.

The citation of the Rug-Pull Defender paper will be added once it is published.
