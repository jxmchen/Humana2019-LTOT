"""Interpretable tabular features, built with one SQL query per feature group.

Column prefixes name the group, which lets ablations and reports select by prefix:

* ``idx_``  the anchor fill itself
* ``opi_``  opioid history before the anchor
* ``rx_``   other pharmacy activity
* ``med_``  medical claims
* ``call_`` calls to the plan
"""

from collections.abc import Sequence

import duckdb
import pandas as pd

FEATURE_GROUPS = {
    "idx_": "Anchor fill",
    "opi_": "Opioid history",
    "rx_": "Other pharmacy",
    "med_": "Medical claims",
    "call_": "Calls",
}
# Look-back windows in days. Column names contain them, so they are part of the feature
# definitions. Nearly every member has a full year of history, so counts are comparable.
WINDOWS = (30, 90, 365)
CATEGORICAL = ("idx_specialty", "idx_ingredient", "idx_drug", "idx_specialty_detail")

INGREDIENTS = (
    "TRAMADOL",
    "HYDROCODONE",
    "OXYCODONE",
    "CODEINE",
    "MORPHINE",
    "FENTANYL",
    "METHADONE",
    "HYDROMORPHONE",
    "TAPENTADOL",
    "BUPRENORPHINE",
)

SPECIALTIES = {
    "dental": "DENTIST|ORAL AND MAX|ENDODON|PERIODON",
    "pain": "PAIN",
    "emergency": "EMERGENCY",
    "rheumatology": "RHEUMATOLOGY",
    "oncology": "ONCOLOGY",
    "surgery": r"SURGERY|SURGEON|\bUROLOGY|OTOLARYNG|PODIATR|OBSTETRIC|OPHTHALM",
    "rehab_neuro": "PHYSICAL MEDICINE|NEUROLOGY|ANESTHESIOLOGY",
    "advanced_practice": "NURSE PRACTITIONER|PHYSICIAN ASSISTANT",
    "hospitalist": "HOSPITALIST",
    "primary_care": "FAMILY PRACTICE|INTERNAL MEDICINE|GENERAL PRACTICE|GERIATRIC",
}

DIAGNOSES = {
    "spine_pain": (
        "LOW BACK|LUMBAGO|DORSALGIA|BACKACHE|LUMBAR|SCIATICA|SPONDYL|INTERVERTEBRAL|SPINAL STEN|"
        "CERVICALGIA|CERVICAL (DISC|RADIC)"
    ),
    "arthritis": "OSTEOARTH|ARTHROPATHY|ARTHRITIS",
    "joint_pain": "PAIN IN (JOINT|LEFT|RIGHT|LIMB|UNSPECIFIED)|SHOULDER|KNEE",
    "neuropathy": "NEUROPATH|NEURALGIA|NEURITIS|RADICULOPATHY",
    "fibromyalgia": "FIBROMYALGIA|MYALGIA",
    "chronic_pain": "CHRONIC PAIN|PAIN SYNDROME",
    "long_term_drug": "LONG.TERM.*(DRUG|MEDICATION|OPIATE)|ENCOUNTER FOR THERAPEUTIC DRUG",
    "opioid_disorder": "OPIOID (DEPEND|ABUSE|USE)",
    "other_substance": "ALCOHOL|TOBACCO|NICOTINE|CANNABIS|COCAINE",
    "cancer": "MALIGNANT NEOPLASM OF|SECONDARY MALIG|METASTA|LYMPHOMA|MYELOMA",
    "fracture_injury": "FRACTURE|SPRAIN|DISLOCATION|CONTUSION|FALL ",
    "surgical_aftercare": "AFTERCARE|POSTPROCEDURAL|PRESENCE OF (LEFT|RIGHT|ARTIF)|POSTOPERATIVE",
    "kidney_stone": "CALCULUS OF (KIDNEY|URETER)|RENAL COLIC",
    "depression": "DEPRESS",
    "anxiety": "ANXIETY|PANIC",
    "sleep_apnea": "SLEEP APNEA",
    "copd": "CHRONIC OBSTRUCTIVE|EMPHYSEMA|CHRONIC BRONCHITIS",
    "kidney_disease": "CHRONIC KIDNEY|END STAGE RENAL",
    "heart_failure": "HEART FAILURE",
    "diabetes": "DIABETES",
}

DRUG_CLASSES = {
    "benzodiazepine": "BENZODIAZEPINE",
    "muscle_relaxant": "MUSCLE RELAX",
    "nsaid": "NONSTEROIDAL ANTI",
    "gabapentinoid": "ANTICONVULSANTS - MISC",
    "antidepressant": (
        "SSRI|SNRI|SEROTONIN (REUPTAKE|MODULATOR)|SEROTONIN-NOREPI|TRICYCLIC|ANTIDEPRESS"
    ),
    "hypnotic": "HYPNOTIC",
    "steroid": "GLUCOCORTICOSTEROID",
    "local_anesthetic": "LOCAL ANESTHETIC",
    "antibiotic": "CEPHALOSPORIN|FLUOROQUINOLONE|PENICILLIN|AZITHROMYCIN|MACROLIDE",
    "laxative": "LAXATIVE",
    "opioid_antagonist": "OPIOID (RECEPTOR )?ANTAGONIST",
}


def _first_match(column: str, patterns: dict[str, str], default: str) -> str:
    cases = " ".join(
        f"when regexp_matches(upper({column}), '{pattern}') then '{name}'"
        for name, pattern in patterns.items()
    )
    return f"case when {column} is null then 'unknown' {cases} else '{default}' end"


def _anchor_fill_query() -> str:
    ingredient = _first_match("drug_name", {i.lower(): i for i in INGREDIENTS}, "other")
    specialty = _first_match("specialty", SPECIALTIES, "other")
    # Ties are broken by name so that results do not depend on thread scheduling.
    largest = "supply desc nulls last, mme desc nulls last, drug_name, specialty"
    return f"""
        select episode_id,
          max(supply) as idx_supply,
          round(sum(quantity), 4) as idx_quantity,
          round(sum(quantity) / nullif(max(supply), 0), 6) as idx_units_per_day,
          round(sum(mme), 4) as idx_mme_per_day,
          round(sum(mme * supply), 4) as idx_total_mme,
          count(*) as idx_fills,
          max((drug_type = 'ER')::int) as idx_extended_release,
          round(sum(charge), 2) as idx_cost,
          round(sum(member_cost), 2) as idx_member_cost,
          first({ingredient} order by {largest}) as idx_ingredient,
          first({specialty} order by {largest}) as idx_specialty,
          first(drug_name order by {largest}) as idx_drug,
          first(specialty order by {largest}) as idx_specialty_detail
        from history where is_opioid_fill and rel = 0 group by episode_id"""


def _opioid_history_query() -> str:
    # Naivety only rules out supply in the last 90 days, so most members have older fills.
    # Rates are per year observed because history length differs between members.
    return """
        with span as (
          select episode_id, greatest(-min(rel), 1) / 365.0 as years from history group by 1
        ), fills as (
          -- The latest end so far, not the previous fill's end: a short fill can sit inside a
          -- long one.
          select *, max(rel + coalesce(supply, 0)) over (
              partition by episode_id order by rel, supply, drug_name
              rows between unbounded preceding and 1 preceding) as previous_end
          from history where is_opioid_fill and rel < 0
        ), runs as (
          -- A run is a stretch of opioid use with no gap longer than a week.
          select episode_id, max(run_days) as opi_longest_run_days, count(*) as opi_runs
          from (
            select episode_id, run, max(rel + coalesce(supply, 0)) - min(rel) as run_days
            from (
              select *, sum((previous_end is null or rel - previous_end > 7)::int) over (
                  partition by episode_id order by rel, supply, drug_name
                  rows unbounded preceding) as run
              from fills
            ) group by episode_id, run
          ) group by episode_id
        ), repeats as (
          select episode_id, max((p.gpi = a.gpi)::int) as opi_anchor_drug_used_before
          from (select episode_id, gpi from history where is_opioid_fill and rel = 0) a
          join fills p using (episode_id) group by 1
        ), rejects as (
          select episode_id,
            count(*) filter (where is_opioid_reject and rel = 0) as opi_rejects_today,
            count(*) filter (where is_opioid_reject and rel >= -30) as opi_rejects_30d,
            count(*) filter (where is_opioid_reject and rel >= -365) as opi_rejects_365d
          from history group by 1
        ), prior as (
          select episode_id,
            -max(rel + coalesce(supply, 0)) as opi_days_since_supply_end,
            count(*) / any_value(years) as opi_fills_per_year,
            sum(supply) / any_value(years) as opi_supply_per_year,
            coalesce(sum(supply) filter (where rel >= -365), 0) as opi_supply_365d,
            max(supply) as opi_longest_fill,
            first(supply order by rel desc, supply desc nulls last) as opi_last_supply,
            max(mme) as opi_max_mme,
            count(distinct drug_name) as opi_distinct_drugs,
            count(distinct specialty) as opi_distinct_specialties,
            avg((rel - previous_end <= 7)::int) as opi_share_refilled_promptly,
            max((drug_type = 'ER')::int) as opi_any_extended_release
          from fills join span using (episode_id) group by 1
        )
        select episode_id,
          (prior.episode_id is not null)::int as opi_any_prior,
          prior.* exclude (episode_id),
          runs.* exclude (episode_id),
          repeats.* exclude (episode_id),
          rejects.* exclude (episode_id)
        from span
        left join prior using (episode_id)
        left join runs using (episode_id)
        left join repeats using (episode_id)
        left join rejects using (episode_id)"""


def _pharmacy_query() -> str:
    fill = "is_paid_rx and not is_opioid_fill"
    columns = [f"count(*) filter (where {fill} and rel = 0) as rx_fills_today"]
    for days in WINDOWS:
        recent = f"rel >= -{days}"
        columns += [
            f"count(*) filter (where {fill} and {recent}) as rx_fills_{days}d",
            f"count(*) filter (where is_rejected_rx and {recent}) as rx_rejects_{days}d",
            f"count(*) filter (where is_new_rx and {recent}) as rx_new_drugs_{days}d",
        ]
    year = "rel >= -365"
    columns += [
        f"count(distinct drug_name) filter (where {fill} and {year}) as rx_distinct_drugs_365d",
        f"round(sum(charge) filter (where {fill} and {year}), 2) as rx_cost_365d",
        f"round(sum(member_cost) filter (where {fill} and {year}), 2) as rx_member_cost_365d",
        "count(*) filter (where event = 'RX Claim - First Time Mail Order' and "
        f"{year}) as rx_mail_order_365d",
    ]
    for name, pattern in DRUG_CLASSES.items():
        match = f"is_paid_rx and regexp_matches(upper(drug_class), '{pattern}')"
        columns += [
            f"count(*) filter (where {match} and {year}) as rx_{name}_365d",
            f"count(*) filter (where {match} and rel >= -30) as rx_{name}_30d",
        ]
    return f"select episode_id, {', '.join(columns)} from history group by episode_id"


def _medical_query() -> str:
    places = {"er": "EMERGENCY ROOM", "inpatient": "INPATIENT", "surgery_center": "SURGICAL CENTER"}
    # Patterns are matched once per distinct diagnosis, and claims are collapsed to one row per
    # day, because these features count days: one visit often produces many claim lines.
    diagnosis_flags = ", ".join(
        f"not is_ruled_out and regexp_matches(affirmed, '{pattern}') as is_{name}"
        for name, pattern in DIAGNOSES.items()
    )
    daily_flags = ", ".join(
        [f"bool_or(is_medical and is_{name}) as had_{name}" for name in DIAGNOSES]
        + [f"bool_or(is_medical and place like '%{p}%') as at_{n}" for n, p in places.items()]
    )
    columns = []
    for days in WINDOWS:
        recent = f"filter (where rel >= -{days})"
        columns += [
            f"coalesce(sum(claims) {recent}, 0) as med_claims_{days}d",
            f"coalesce(sum(surgeries) {recent}, 0) as med_surgeries_{days}d",
            f"coalesce(sum(new_providers) {recent}, 0) as med_new_providers_{days}d",
            f"round(sum(charges) {recent}, 2) as med_charges_{days}d",
        ]
        columns += [
            f"count(*) filter (where at_{name} and rel >= -{days}) as med_{name}_days_{days}d"
            for name in places
        ]
    for name in DIAGNOSES:
        columns += [
            f"count(*) filter (where had_{name} and rel >= -{days}) as med_{name}_days_{days}d"
            for days in (30, 365)
        ]
    return f"""
        with diagnoses as (
          select diagnosis, {diagnosis_flags}
          from (
            select distinct diagnosis,
              regexp_replace(upper(diagnosis), '(WITHOUT|W/O) .*', '') as affirmed,
              regexp_matches(upper(diagnosis), 'SCREENING|FAMILY HISTORY') as is_ruled_out
            from history where diagnosis is not null
          )
        ), daily as (
          select episode_id, rel,
            count(*) filter (where event = 'Fully Paid Claim') as claims,
            count(*) filter (where event = 'Surgery') as surgeries,
            count(*) filter (where event = 'New provider') as new_providers,
            sum(charge) filter (where is_medical) as charges,
            {daily_flags}
          from history left join diagnoses using (diagnosis) group by episode_id, rel
        )
        select episode_id, {", ".join(columns)} from daily group by episode_id"""


def _call_query() -> str:
    columns = []
    for days in WINDOWS:
        recent = f"rel >= -{days}"
        columns += [
            f"count(*) filter (where event = 'Inbound Call by Mbr' and {recent})"
            f" as call_member_{days}d",
            f"count(*) filter (where event = 'Inbound Call by Prov' and {recent})"
            f" as call_provider_{days}d",
        ]
    columns += [
        "count(*) filter (where is_call and rel >= -365 and "
        "regexp_matches(upper(call_reason), 'REFILL')) as call_refill_365d",
        "count(*) filter (where is_call and rel >= -365 and "
        "regexp_matches(upper(call_reason), 'PRIOR AUTH')) as call_prior_auth_365d",
    ]
    return f"select episode_id, {', '.join(columns)} from history group by episode_id"


def build_tabular(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return one row of features per episode, indexed by ``episode_id``."""
    table = con.execute("select episode_id from episodes order by episode_id").df()
    queries = (
        _anchor_fill_query(),
        _opioid_history_query(),
        _pharmacy_query(),
        _medical_query(),
        _call_query(),
    )
    for query in queries:
        table = table.merge(con.execute(query).df(), on="episode_id", how="left")
    table = table.set_index("episode_id")
    for column in CATEGORICAL:
        table[column] = table[column].fillna("unknown").astype(str)
    numeric = table.columns.difference(list(CATEGORICAL))
    table[numeric] = table[numeric].astype(float)
    return table


def columns_in_groups(table: pd.DataFrame, prefixes: Sequence[str]) -> list[str]:
    """List the columns whose name starts with any of ``prefixes``."""
    return [c for c in table.columns if c.startswith(tuple(prefixes))]
