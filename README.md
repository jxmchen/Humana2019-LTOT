# Predicting long-term opioid therapy on the day of the fill

When a health plan member fills an opioid prescription after at least 90 days without one on hand, who is most likely to still be on opioids six months later? This project ranks members by that risk on the day of the fill, using pharmacy claims alone. It uses data from the 2019 Humana/Mays Healthcare Analytics Case Competition.

> **This repository holds code and reports only.** The challenge data was shared under a non-disclosure agreement, so no data, trained model, member-level output or challenge document is included, and `.gitignore` blocks them. The reports contain only aggregate results. Check the agreement before making them public.

## Executive summary

- **Risk can be ranked on the day of the fill.** On 2,747 members kept out of model building, the model scores an AUC of 0.918: given one member who went on to long-term use and one who did not, it ranks them correctly 91.8% of the time.
- **It could make outreach better targeted.** In a real-world population of members starting opioids after such a gap, contacting the riskiest 5% would reach an estimated 52% to 68% of future long-term users, against 29% to 35% when ranking by prescription length. About 1 in 10 people contacted would be a future case.
- **Pharmacy claims are nearly enough.** Medical claims add only about 0.002 AUC, so the model can score a member as soon as the prescription is paid.
- **Next step: a randomised pilot.** The model finds people at risk. Whether contacting them helps, or does harm, is untested.

| 2,747 test members | AUC (95% interval) | Real-world estimate: long-term users reached by contacting the riskiest 5% |
| --- | --- | --- |
| **This model** | **0.918 (0.908 to 0.927)** | **52% to 68%** |
| Prescription length alone | 0.864 (0.851 to 0.877) | 29% to 35% |

The outreach ranges cover two readings of how the challenge file was sampled, which is not documented. With statistical uncertainty, the model's range is about 44% to 73%. These figures are before the clinical exclusions recommended below.

The full argument is in the [report](docs/report.md). Detailed tables and charts are in the [results](docs/results.md), and intended uses are in the [model card](docs/model_card.md).

## Key findings

"LTOT" is long-term opioid therapy: an opioid on hand for at least 162 of the 180 days after the day-0 fill. Day 0, or the "first fill" below, is a member's first opioid fill from 2016 on that follows 90 days with no opioid on hand. The challenge file deliberately over-represents LTOT (37% of members, against about 1% in reality), so use the rates in this section for comparison only.

### 1. Longer first prescriptions go with more long-term use

![LTOT rate by days' supply of the first fill, split by earlier opioid use](docs/figures/supply.png)

LTOT follows fewer than 10% of fills of up to 5 days, and more than 60% of fills of 30 days or more. Part of this is arithmetic, since a 90-day fill covers over half of the 162 days by itself, and part is probably the prescriber's intent. It is **not evidence that shortening a prescription would prevent long-term use**.

### 2. "Opioid-naive" often does not mean new to opioids

The challenge calls a member opioid-naive after 90 days with no opioid on hand. Yet 59% of members had an earlier opioid fill on record, and 48% of those reached LTOT, against 20% of the rest.

### 3. The first fill and opioid history contribute most to the score

![Average contribution of each input to the score](docs/figures/importance.png)

The largest contributions come from the fill's length, prescriber type and units per day, then the longest past run on opioids. These are associations, not causes.

### 4. Simpler data and simpler models were enough

![Cross-validated AUC of the eleven models compared](docs/figures/models.png)

Boosted decision trees (CatBoost) beat a neural network that reads the raw event sequence (GRU), 0.920 to 0.894, and averaging the two did not help. The chosen pharmacy-only model is in orange. These are cross-validation scores, so they differ slightly from the test scores above.

## Methods

| Step | What was done |
| --- | --- |
| **Data** | Four years of claims and calls (2015 to 2018) for 20,000 Medicare Advantage members. Outcomes were released for 14,000, and 13,731 of those can be determined. |
| **Outcome** | LTOT rebuilt from claims using the challenge's definition, then checked by an independent rebuild from the raw files. |
| **Inputs** | Only events up to the day of the fill, so the model cannot see the future. Tests check this. |
| **Models** | Eleven set-ups compared: days' supply alone, logistic regression, CatBoost on different inputs, a GRU, and a blend. |
| **Selection** | Five-fold cross-validation on 80% of members. |
| **Final test** | The other 20%, scored once and then again after review found bugs in some inputs (AUC 0.917, then 0.918). The test was not used to choose anything. |
| **Real-world estimates** | Test results reweighted to the true LTOT rate under two readings of the sampling. |

External language models were ruled out, because sending member records to an outside service would conflict with the data agreement.

## Recommendations

1. **Pilot supportive outreach to the riskiest 5%**, by a pharmacist or care manager, at the time of the fill.
2. **Check who is on the list first.** Exclude or separately route people with active cancer, palliative or hospice care, sickle cell disease, or treatment for opioid use disorder. The model cannot see these conditions.
3. **Randomise against usual care and measure harm**, with ethics review. Track overdose, emergency visits, uncontrolled pain and abrupt stops. Judging a program on LTOT alone would reward unsafe tapering.
4. **Review short prescriptions with high scores separately.** A rule based on prescription length would miss them.
5. **Look back further than 90 days** for past long-term use.

## Limits

- **Never use the score to deny, delay, shorten or taper a prescription.** Stopping opioids abruptly can cause serious harm.
- **Not ready for clinical use.** The data ends in 2018, so retrain on current claims first.
- **Fairness is unchecked.** The files have no age, sex, race or region, and drug cost is an input that may stand in for income.
- **Accuracy varies.** AUC is lower for pain specialists' patients (0.756), first fills of 30 days or more (0.771) and emergency prescriptions (0.811).
- **Scores rank people; they are not probabilities.** Real-world figures depend on how the file was sampled.
- **The population is narrow:** Medicare Advantage members with four years of continuous coverage.
- **The score on the challenge's own holdout is unknown,** because those outcomes were not released.

[How far to trust this](docs/report.md#how-far-to-trust-this) has the details.

## Run it

You need [uv](https://docs.astral.sh/uv/) and your own copy of the two challenge CSV files, which are not provided here. `make setup` and `make check` work without them.

```bash
make setup
export LTOT_RAW_DIR="/path/to/folder/with/the/csv/files"
make data          # about 1 minute
make experiments   # about 7 minutes on 10 cores: all models and ablations
make evaluate      # locked test, final model, holdout submission
make report        # rebuilds docs/results.md
make check         # format, lint, types and tests; needs no challenge data
```

Outputs go to `artifacts/`, including `submission.csv` in the challenge's format.

## Score a member

`make serve` starts the API, and `Dockerfile` packages it. Send one member's events with day 0 as the opioid-naive fill:

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{"events": [{
  "event_descr": "RX Claim - Paid", "days": 0, "event_attr1": "OPIOID AGONISTS",
  "event_attr8": "TRAMADOL HCL TAB 50 MG", "event_attr10": "65100095",
  "pay_day_supply_cnt": 30, "payable_qty": 90, "mme": 15, "drug_type": "IR",
  "specialty": "Family Practice"}]}'
```

The reply has a ranking `score` and a `percentile` among opioid-naive members. Neither is a probability, and the percentile depends on an unconfirmed sampling assumption ([details](docs/report.md#how-far-to-trust-this)), so set outreach cutoffs from your own population's scores. The API rejects members who are not opioid-naive or have no paid opioid fill on day 0. That affects 45 of the 20,000 challenge members; batch scoring still ranks them, because the challenge requires a rank for everyone. The API has no authentication, so put it behind your own gateway.

## How it fits together

```
raw CSVs -> data/events.py      typed events with meaningful column names
         -> data/cohort.py      opioid-naive episodes and LTOT labels
         -> features/history.py only events up to the anchor day (the leakage guard)
         -> features/           tabular features and event sequences
         -> models/             one small interface, five model families, blends
         -> evaluation/         splits, metrics, drift, report
         -> scorer.py           the saved artifact, shared by batch and API scoring
```

- Every analytical choice is in [configs/default.yaml](configs/default.yaml).
- To add a feature, extend a query in `features/tabular.py`. Its prefix (`idx_`, `opi_`, `rx_`, `med_`, `call_`) assigns it to a group.
- To add a model, implement `fit` and `predict`, then register it in `models/registry.py`.
