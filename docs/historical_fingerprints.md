# Historical submission fingerprint investigation

**The saved 0.7025 submission passed its integrity checks. Replaying the
workflow is blocked.** On December 30, 2026, the ZIP and metadata both matched
the [recorded fusion checksums](../runs/mind_large_ensemble_two_mixed_loss_w075_final_75_25_v1/workflow/fusion.json).
The [Large Test score](experiment_registry.md) came from the competition platform.
The checksums verify the identity of the saved files.

## Where the check stops

Run the read-only preflight from the repository root with the local artifacts available.

```powershell
.\.venv\Scripts\python.exe -B -u scripts/run_pairwise_weight_075_final_fit.py --check
```

The [0.75 final-fit runner](../scripts/run_pairwise_weight_075_final_fit.py)
checks the temporal comparison, which in turn verifies the earlier 0.25
ensemble that selected the 75/25 weights. In this checkout,
[`_prepare`](../src/mindrec/pipeline/two_model_ensemble.py) stops with
`Inputs or inference code changed; use a new ensemble run_name.`

Only the `implementation` field differed from the [saved 0.25 ensemble context](../runs/mind_large_ensemble_two_mixed_loss_v1/ensemble/context.json).
The model records, data, scoring settings, recency adjustment and weights
matched. Six of the eleven source files differed at the byte level.

| Source under `src/mindrec/` | What reproduced the saved fingerprint |
| --- | --- |
| `pipeline/two_model_ensemble.py` | Git's LF version |
| `pipeline/ensemble.py` | Git's LF version |
| `pipeline/pairwise_ensemble.py` | Git's LF version |
| `pipeline/ranker_scoring.py` | LF on lines 9–28 and CRLF elsewhere |
| `utils.py` | LF on lines 4–5, 11–31 and 132–140 and CRLF elsewhere |
| `pipeline/evaluate.py` | Unresolved. Neither uniform line ending nor the mixed layouts checked matched. |

## Checks beyond the first failure

The following counts come from comparing each manifest independently with
local files. The preflight stops before it reaches all of these stages.
Rows share inputs, so the counts cannot be added across stages.

| Saved record | Entries checked | Exact matches | Line endings explain | Known code revision | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.25 ensemble source files](../runs/mind_large_ensemble_two_mixed_loss_v1/ensemble/context.json) | 11 | 5 | 5 | 0 | 1 |
| [0.5 temporal inputs](../runs/mind_large_pairwise_w050_comparison_v1/context.json) | 60 | 44 | 12 | 1 | 3 |
| [0.75 temporal inputs](../runs/mind_large_pairwise_w075_comparison_v1/context.json) | 68 | 53 | 12 | 0 | 3 |
| [0.75 final-fit inputs](../runs/mind_large_ensemble_two_mixed_loss_w075_final_75_25_v1/workflow/context.json) | 28 | 24 | 4 | 0 | 0 |

The two temporal manifests have the same three unresolved files under
`src/mindrec/pipeline/` — `evaluate.py`, `preprocess.py` and `ranker_train.py`.
Their Git contents are identical at commits `0ebe601` and `f1ac5f2`. The
repository contains no matching working copies, so the recorded checksums
alone cannot establish whether their source text differed.

The 0.5 manifest also records the earlier `two_model_final_fit.py` from
`0ebe601` with CRLF endings. The [0.5 evidence verifier](../src/mindrec/pipeline/two_model_final_fit.py)
explicitly exempts this later extension because temporal training and scoring
did not use it. In the 0.75 final-fit manifest, the four differences were the
runner and its three YAML configs. All four matched Git's LF versions.

## How the comparison was made

At `f1ac5f2`, `git config --get core.autocrlf` returned `true` and
`git ls-files --eol` showed LF in the index and CRLF in the working tree for
the affected files. The workflow hashes raw file bytes. Git can therefore
report a clean source tree while the workflow rejects its fingerprints.

The audit compared the recorded SHA-256 values with the files on disk, Git blob
bytes and line-ending variants generated in memory around the edits in
`0ebe601`. The other two verified mixed files were `data/datasets.py`
(LF on lines 43, 57–61 and 89–92) and `pipeline/hard_negative_sampling.py`
(LF on lines 99–100, 230–232 and 253–254). All ranges are one-based and inclusive.
No source file, completion marker or saved fingerprint was rewritten.

## Implications for replay

Keep the historical checks intact. Changing the checkout to LF alone cannot
reproduce the mixed endings. An exact replay needs the original source snapshot
or other evidence that accounts for the three remaining fingerprints.
For future runs, save a source snapshot alongside the raw checksums and record
a separate LF-normalized digest for text files. Continue to compare data,
checkpoints and submission archives byte for byte.

The [strictly earlier clicks experiment](experiment_registry.md#mpnet-with-strictly-earlier-clicks)
checks its retained MPNet inputs directly. Its read-only preflight passed
independently of the historical ensemble replay.
