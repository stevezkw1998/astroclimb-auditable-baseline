# AstroCLIMB auditable baseline and offline evaluator

Score **astronomy citation linking** predictions for scientific figure and caption pairs.
Compare your own four-class predictions, pool six judgments with explicit fallback,
or run a small count-based baseline. Python standard library only. No credentials,
downloads or model calls are needed for the examples.

Companion to [**Auditable Multi-View Hosted Multimodal Judging for AstroCLIMB**](https://aclanthology.org/2026.wasp-1.5/)
by **Kewen Zhu and Junyuan Tan**, WASP 2026.
[Paper PDF](https://aclanthology.org/2026.wasp-1.5.pdf) · [DOI](https://doi.org/10.18653/2026.wasp-1.5) · [Citation metadata](CITATION.cff)

## Run offline

From the repository root, use Python 3.9 or newer. The reference version in
[.python-version](.python-version) is CPython 3.12.13. There is no install step
after obtaining the source. No third-party dependencies are required.

```sh
python3 evaluate.py score examples/gold.jsonl examples/predictions.jsonl
python3 evaluate.py views examples/synthetic.jsonl
python3 baseline.py examples/train.csv
python3 evaluate.py table
```

| Command | Expected result | What it checks |
| --- | --- | --- |
| `score` | 6 pairs, macro-F1 ≈ 0.708333 | Joins invented predictions in reverse order to the correct reference IDs |
| `views` | 5 complete pairs, 1 fallback, fused macro-F1 ≈ 0.708333 | Recomputes the same synthetic decisions from six slots per pair |
| `baseline.py` | 12 text pairs, 11 components, 0 shared endpoints between partitions | Exercises the CSV reader, split and count baseline |
| `table` | 2,000 pairs, fusion macro-F1 ≈ 0.671898 | Recalculates one published aggregate from Table 2 |

The first three commands use **invented data**. Their scores have no benchmark
meaning. The fourth uses only public counts. None regenerates hosted predictions.

Verify the release files and run the offline tests with

```sh
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest discover -v
```

On systems with GNU coreutils, `sha256sum -c SHA256SUMS` also works.
The manifest covers every tracked file except itself. Record the Git commit,
Python version, command and input digests alongside each local result.

## Score your own predictions

Supply two UTF-8 JSON Lines files with one object per line and exactly the keys
shown below. Use unique nonempty string IDs in both files. File order can differ.
Missing, extra or repeated IDs cause an error. Use only authorized references
for a held-out validation set.

```json
{"id":"toy-1","target":"same_figure"}
```

```json
{"id":"toy-1","prediction":"same_figure"}
```

The fixed class order for labels, probability vectors, confusion matrices and
argmax ties is

| Position | Label | Meaning |
| --- | --- | --- |
| 1 · SF | `same_figure` | A figure and its own caption |
| 2 · SP | `same_paper` | Distinct items from the same paper |
| 3 · RP | `related_papers` | Different papers connected by a citation |
| 4 · UP | `unrelated_papers` | Different papers without that link |

The [shared-task overview](https://aclanthology.org/2026.wasp-1.2/) describes
the benchmark. Semantic similarity alone does not establish a citation edge.

The JSON report gives input SHA-256 digests, sample counts, true and predicted
class totals, a confusion matrix (gold rows, predicted columns), per-class F1
and macro-F1. Class F1 is twice the number of true positives divided by the
sum of gold and predicted counts. A zero denominator contributes zero.
All four classes always count equally. There is no per-example output.

## Audit six-view aggregation

Use the [six-row fixture](examples/synthetic.jsonl) as a schema. Each object
has exactly these fields, including the reference label used only for scoring.

```json
{"id":"toy-5","target":"related_papers","pair_type":"II","m7":[0.41,0.17,0.35,0.07],"views":[[20,50,20,10],[10,55,30,5],null,[10,70,15,5],[0,62,32,6],[0,50,40,10]]}
```

- `pair_type` is `II` for two images, `TT` for two captions, or `IT` for one of each in either order. An SF reference is valid only for IT.
- `m7` holds four supplied baseline probabilities in [0, 1], summing to one within 1e-8. The fixture uses invented numbers in this field.
- `views` has six slots. Use direct, counterfactual and boundary judgments, each in A/B then B/A order. A valid slot has four integer percentages in [0, 100] summing to 100. Use `null` for a failed call. The scorer requires six slots even if calls failed.

Following [Section 3 and Equation 1](https://aclanthology.org/2026.wasp-1.5.pdf#page=2),
the scorer floors each percentage at 1e-9 before dividing by 100, takes a
geometric mean across all six views for each class, then normalizes. For II and
TT, it removes SF mass from each source and renormalizes each separately.
A baseline with no remaining mass is an error. The fused vector is the equal
average of the two masked vectors. Exact ties select the earliest class.

Any null or malformed slot discards all six judgments for that pair. Fusion
then uses the masked baseline. `coverage` is the fraction of pairs with all six
valid views. If any pair falls back, `scores.luna` is `null` because the
judge alone has no full-set score. `m7_raw`, `m7_masked` and `fused` always
use all rows. Structural errors, including an incorrect slot count, stop scoring.

## Run the small baseline on authorized training pairs

Obtain a labeled training CSV through the [AstroCLIMB competition](https://www.kaggle.com/competitions/astroclimb/data)
if permitted by the [competition rules](https://www.kaggle.com/competitions/astroclimb/rules).
Keep it outside the checkout. The [ADS dataset card](https://huggingface.co/datasets/adsabs/AstroCLIMB)
describes figure records, a different input from the labeled pairs below.

```sh
python3 baseline.py /path/to/train.csv
```

Use this exact UTF-8 CSV header and the layout in [examples/train.csv](examples/train.csv).

```csv
id,same_figure,same_paper,related_papers,unrelated_papers,obj_1,obj_2
```

Use unique IDs, four one-hot 0/1 fields and two nonempty endpoints. Each endpoint
is plain text or standard base64 PNG starting with `iVBORw0KGgo`. The parser
checks PNG header dimensions only. It never decodes pixels. Each CSV field is
limited to 33,554,432 characters. Duplicate unordered pairs and SF labels on
same-modality pairs are rejected. Never use test, sample or solution files.

1. Group pairs transitively by shared exact endpoints using SHA-256 of UTF-8
   text or decoded PNG bytes. Hash the fixed seed and smallest endpoint digest
   in each connected component to assign roughly one fifth of components to
   validation. An empty partition is repaired deterministically. At least two
   components are required. The split is independent of input order and labels.
2. For text pairs, bin the Jaccard similarity of lowercase ASCII alphanumeric
   token sets. For image pairs, bin the mean of the smaller-to-larger area and
   aspect-ratio ratios. Each uses five equal-width bins. Mixed pairs share one bin.
3. Predict the most frequent feasible training label in the modality and bin.
   Exclude SF for II and TT. Ties, including unseen bins, use class order.

This new count baseline uses a different split and features from the paper's
M7 logistic regression. Exact endpoint separation cannot guarantee paper-level
separation. The CSV path is tested with synthetic inputs only.

## Historical results and limits

[Zhu and Tan, Table 1](https://aclanthology.org/2026.wasp-1.5.pdf#page=2)
report the following **local validation** results on one frozen split with
8,000 training pairs and 2,000 validation pairs.

| System in the paper | Reported macro-F1 |
| --- | ---: |
| M7 lexical and image-statistics baseline | 0.40 |
| Fixed equal-weight fusion | 0.67 |
| Luna alone | 0.68 |

Fusion scored below Luna alone. The published run had 12,000 successful calls.
These local results do not establish performance on unseen papers or a hosted
judge leaderboard score. The `table` command uses totals and true positives
derived from [Table 2](https://aclanthology.org/2026.wasp-1.5.pdf#page=3).
It cannot recover the underlying predictions, the other systems' scores or
the paired uncertainty interval. Full independent reruns require authorized
inputs, the historical split and model artifacts or new inference. Hosted
responses may change. This repository includes no hosted client or original M7
training pipeline.

## Citation and rights

Kewen Zhu and Junyuan Tan. 2026. [Auditable Multi-View Hosted Multimodal Judging for AstroCLIMB](https://aclanthology.org/2026.wasp-1.5/).
In *Proceedings of the 4th Workshop on Artificial Intelligence for Scientific Publications*,
pp. 34–37, Hengqin, Zhuhai, China. Association for Computational Linguistics.
[DOI 10.18653/2026.wasp-1.5](https://doi.org/10.18653/2026.wasp-1.5).
[Download BibTeX](https://aclanthology.org/2026.wasp-1.5.bib).

This is an independent implementation of the published scoring procedure.
The [MIT license](LICENSE) covers the new code, documentation and invented
fixtures. External papers, datasets and services retain their own terms.
No competition records, original images or captions, split assignments,
private predictions, model responses or weights are distributed. This is an
unofficial research tool.
