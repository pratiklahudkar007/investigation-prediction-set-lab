# Investigation Prediction Set Lab

**Independent AI-assisted synthetic demonstration** · model risk / forensic triage / statistical uncertainty

A multiclass case-routing model can have acceptable *aggregate* accuracy while frequently excluding rare complex referrals. This workbench compares the predictions of one frozen logistic model using three decision policies: forced top-1, marginal split-conformal, and class-conditional split-conformal. It is not a fraud classifier and never authorizes case closure. Every singleton is a routing suggestion only; an empty or ambiguous set enters human review.

## Start locally

Python 3.12. Install the dependencies in a virtual environment (installation requires access to package distributions; execution uses no remote APIs or services).

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python prediction_sets.py > benchmark.json
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The workbench serves plain responsive HTML/CSS/JS with no external assets. Replay a seed, choose alpha and a population, compare class and region coverage, filter ambiguous or empty sets, inspect each fictional case and download the full evidence CSV. Changing the method does not retrain the model. The alpha slider applies on Run; exported CSV corresponds to the last executed replay, not unapplied inputs.

## Analytical design

- Four fabricated case categories: routine exception, documentation gap, control mismatch, complex referral. Four continuous fictional evidence features. Baseline priors 65%, 24%, 9%, 2%.
- Per seed: independent 3,000 training, 1,600 calibration and 2,200 held-out observations. Train only on the baseline, using standardized logistic regression. Calibration uses the baseline only. The same probability model scores all methods.
- Score for a given candidate label is 1 minus its predicted probability. On the calibration sample calculate scores for the known labels. For a nominal error alpha, select the order statistic at rank ceil((n+1)(1-alpha)), counting from 1. If rank is n+1 or a class has no sample, use cutoff 1 (always include that candidate). Include at equality. Marginal uses all scores; class conditional computes the rank on each true class separately. This is the simple threshold-score form, not APS/RAPS or calibrated probability estimation.
- Under exchangeability of calibration and future examples conditional on a frozen predictor, marginal split-conformal coverage is at least 1-alpha in probability over calibration and new examples, with conservative treatment of ties. The per-class analogue requires within-class exchangeability; it is not a guarantee for an individual region, case or fixed realized calibration set. It does not guarantee precision, singleton correctness or a particular review capacity. Rare calibration classes can produce broad/always-included sets.
- Test three paired scenarios: baseline; prior shift to 38/26/19/17% with unchanged within-class generation; region B evidence deterioration (complex referrals moved toward routine evidence; control mismatch signal weakened). A nominal coverage target is not a promise under distribution shift. Class conditional is designed for label-specific coverage, not arbitrary evidence shift.
- Report label set coverage, mean set size, singleton fraction and correctness among singletons, empty set fraction, per-class / region and referral-region results. Distinguish empirical coverage from the nominal target; never interpret 90% as 90% confidence in any individual class.
- Seeds 610–633 fixed in advance. Benchmark is 24 paired repeats per scenario. Percentages are unweighted means of run-level rates; numbers below rounded. All seeds use new draws, not re-tuning with holdout data.

## Reproducible measurement (alpha = 0.10)

| Scenario | Policy | Overall coverage | Referral coverage | Referral B coverage | Mean set size | Singleton fraction |
|---|---|---:|---:|---:|---:|---:|
| Stable | Top-1 | 83.70% | 46.67% | 45.42% | 1.000 | 100.00% |
| Stable | Marginal | 89.93% | 55.75% | 55.07% | 1.162 | 83.87% |
| Stable | Class conditional | 90.30% | 90.35% | 89.14% | 1.380 | 68.20% |
| Prior shift | Top-1 | 73.43% | 46.23% | 46.37% | 1.000 | 100.00% |
| Prior shift | Marginal | 81.07% | 55.22% | 55.03% | 1.208 | 79.26% |
| Prior shift | Class conditional | 90.27% | 89.80% | 90.03% | 1.511 | 57.75% |
| Evidence shift | Top-1 | 82.02% | 24.95% | 1.42% | 1.000 | 100.00% |
| Evidence shift | Marginal | 88.05% | 29.48% | 1.83% | 1.163 | 83.75% |
| Evidence shift | Class conditional | 88.66% | 56.73% | 20.92% | 1.381 | 68.28% |

**Interpretation:** marginal stable coverage is close to 90%, yet the synthetic complex referral class only gets ~56%. Label-specific calibration improves referral coverage to ~90% at the cost of more multi-label reviews: 31.8% vs approximately 16.1% non-singletons overall. Under prior shift the class-conditional mean retains near-target aggregate coverage; the marginal method does not. Under evidence shift class-conditional referral coverage in B collapses to ~21%, despite ~89% overall. Even in stable simulation 10/24 class-conditional overall holdouts fell below 90%; nominal finite-sample coverage is not a per-run guarantee. Use this as a reviewer capacity and evidence integrity discussion, not a production approval.

## API and architecture

```text
SeedSequence -> train -> scaler + logistic regression -> frozen model
             -> independent baseline calibration -> marginal + label cutoffs
             -> held-out scenarios -> candidate sets -> metrics / review evidence
FastAPI -> responsive replay UI / paginated queue / CSV
```

```bash
curl 'http://127.0.0.1:8000/api/evaluation?seed=610&scenario=evidence_shift&alpha=0.10&method=class_conditional&only_review=true&limit=10'
curl 'http://127.0.0.1:8000/api/export?seed=610&scenario=stable&alpha=0.10&method=marginal'
curl 'http://127.0.0.1:8000/api/benchmark'
```

- `prediction_sets.py`: original seeded generator, training, finite-sample rank, metrics, benchmark, case evidence and CSV.
- `app.py`: typed query validation, bounded page sizes, static assets, evidence export.
- `index.html`, `style.css`, `ui.js`: local interface; user applies scenario/alpha, selects method, filters and inspects evidence.
- `test_lab.py`: 22 automated math, API, static-asset, CSV and reproducibility tests; JavaScript syntax checked. No interactive browser QA or real customer data validation claimed.
- `benchmark.json`: full numeric output, including singleton accuracy and counts of holdouts below target. Regenerate using the listed dependency versions.

## Production boundaries and provenance

Inputs are generated in memory, no file uploads, external endpoint, real personal data, employment or client artifacts. The fictional labels are not calibrated definitions of wrongdoing. This is not a production classifier: add human approval, model/version evidence, label quality, capacity planning, independent drift monitoring, operational validation including relevant intersections, audit logging, security and confidence intervals for deployment evidence. No empirical guarantee outside the modeled setup. Dependencies are separately licensed by their maintainers. This public demo has no root license or commercial reuse grant; public visibility does not grant permission to redistribute original code.
