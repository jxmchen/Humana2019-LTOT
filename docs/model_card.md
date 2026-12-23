# Model card

| | |
| --- | --- |
| **Predicts** | An opioid on hand for at least 162 of the 180 days after an opioid-naive fill |
| **When** | The day the fill is paid |
| **Inputs** | Pharmacy claims up to and including that day |
| **Output** | A ranking score and a percentile among opioid-naive members. Not a probability. The percentile assumes members were oversampled on the day-0 outcome; if they were oversampled on ever reaching LTOT, 95 or more covers about 2.5% of members, not 5%. Set cutoffs from your own population's scores |
| **Model** | CatBoost, with settings in `configs/default.yaml` |
| **Trained on** | 13,731 Medicare Advantage members with continuous 2015 to 2018 coverage, oversampled for LTOT |
| **Performance** | AUC 0.918 on 2,747 test members, using a model trained on the other 80%. The shipped model is refitted on everyone, so it has no separate test score |
| **Weaker for** | Pain specialists' patients (0.756), first fills of 30 days or more (0.771), emergency prescriptions (0.811) |

## Use it to

Prioritise supportive outreach, such as a medication review or a pharmacist's call, after clinical exclusions.

## Do not use it to

- **Deny, delay, shorten or taper a prescription.** Long-term therapy can be appropriate, and stopping opioids abruptly can cause serious harm.
- **Flag treatment for opioid use disorder.** Buprenorphine and methadone count as opioids here. Exclude these members first.
- **Label someone as misusing opioids.** LTOT measures duration, not addiction or misuse.
- **Rate prescribers.** Scores reflect who they treat.
- **Predict the effect of changing a prescription.** The associations are not causal.

## Before going live

1. Exclude or separately route members with active cancer, palliative or hospice care, sickle cell disease or opioid use disorder treatment.
2. Test performance by age, sex, race, disability, region, low-income subsidy and dual eligibility. None of these were in the data, and drug cost may stand in for income.
3. Validate on a current, unsampled population, including new enrollees with short histories.
4. Get clinical and ethics review of the threshold, script and harm monitoring.
5. Run it in the background first, comparing scores with outcomes.

## Monitor

- Score distribution, and the share of fills with no recorded supply (1.7% of competition members)
- AUC once six-month outcomes are known, overall and by group
- Mix of drugs, days' supply and prescriber types against training
- Harms among contacted members
