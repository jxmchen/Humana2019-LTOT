"""Load raw challenge files into one typed event table.

The generic ``event_attr1..10`` columns mean different things for each event type, so they
are renamed here, once, following the "Event Attributes" sheet of the data dictionary.
"""

from pathlib import Path

import duckdb

RAW_FILES = {"competition": "HMAHCC_COMP.csv", "holdout": "HMAHCC_HOLDOUT.csv"}

EVENT_TYPES = (
    "RX Claim - Paid",
    "RX Claim - Rejected",
    "RX Claim - New Drug",
    "RX Claim - First Time Mail Order",
    "Fully Paid Claim",
    "Surgery",
    "New provider",
    "Inbound Call by Mbr",
    "Inbound Call by Prov",
    "Inbound Call by Other",
    "New diagnosis - Top 5",
    "New diagnosis - CAD",
    "New diagnosis - CHF",
    "New diagnosis - CPD",
    "New diagnosis - Diabetes",
    "New diagnosis - Hypertension",
)

RAW_COLUMNS = (
    "id",
    "event_descr",
    *(f"event_attr{i}" for i in range(1, 11)),
    "days",
    "pay_day_supply_cnt",
    "payable_qty",
    "mme",
    "drug_type",
    "specialty",
)

# GPI therapeutic class 65 is opioid analgesics; antagonists such as naloxone are class 93.
# Rejected claims carry no GPI, so opioids are recognised by name. Cough and cold products are
# left out because their paid claims are class 43, not 65.
_COUGH_NAME = "GUAIFENESIN|HOMATROPINE|PROMETHAZINE|CHLORPHEN|PSEUDOEPH|BROMPHEN|PHENYLEPH"
_OPIOID_NAME = (
    r"TRAMADOL|HYDROCODONE|OXYCODONE|CODEINE|\bMORPHINE|FENTANYL|METHADONE|HYDROMORPHONE|"
    "OXYMORPHONE|TAPENTADOL|BUPRENORPHINE|MEPERIDINE|PENTAZOCINE|BUTORPHANOL|LEVORPHANOL"
)

_TYPED_EVENTS = f"""
create or replace table events as
with cleaned as (
  select distinct
    {{split}} as split,
    id,
    try_cast(days as integer) as day,
    event_descr as event,
    {", ".join(f"nullif(event_attr{i}, 'NULL') as a{i}" for i in range(1, 11))},
    try_cast(pay_day_supply_cnt as double) as supply,
    try_cast(payable_qty as double) as quantity,
    try_cast(mme as double) as mme,
    nullif(drug_type, 'NULL') as drug_type,
    nullif(specialty, 'NULL') as specialty
  from raw_events
), typed as (
  select *,
    event = 'RX Claim - Paid' as is_paid_rx,
    event = 'RX Claim - Rejected' as is_rejected_rx,
    event in ('RX Claim - New Drug', 'RX Claim - First Time Mail Order') as is_new_rx,
    event like 'Inbound Call%' as is_call,
    event in ('Fully Paid Claim', 'Surgery') or event like 'New diagnosis%' as is_medical
  from cleaned
)
select
  split, id, day, event, is_paid_rx, is_rejected_rx, is_new_rx, is_call, is_medical,
  case when is_paid_rx then a1 when is_new_rx then a2 end as drug_class,
  case when is_paid_rx then a6 when is_new_rx then a5 end as drug_group,
  case when is_rejected_rx then a6 when is_paid_rx or is_new_rx then a8 end as drug_name,
  case when is_paid_rx or is_new_rx then a10 end as gpi,
  case when is_rejected_rx then a1 end as reject_status,
  case when is_medical then a1 end as diagnosis,
  case when is_medical then a2 end as place,
  try_cast(case when is_paid_rx or is_medical then a3 end as double) as charge,
  try_cast(case
    when is_medical then a5
    when is_paid_rx or is_rejected_rx or is_new_rx then a9 end as double) as member_cost,
  case when is_call then a1 end as call_category,
  case when is_call then a2 end as call_reason,
  supply, quantity, mme, drug_type, specialty,
  coalesce(is_paid_rx and left(a10, 2) = '65', false) as is_opioid_fill,
  coalesce(is_rejected_rx and regexp_matches(a6, '{_OPIOID_NAME}')
    and not regexp_matches(a6, '{_COUGH_NAME}'), false) as is_opioid_reject
from typed
"""


def create_events(con: duckdb.DuckDBPyConnection, split_expression: str = "split") -> None:
    """Build the typed ``events`` table from a ``raw_events`` relation on ``con``."""
    con.execute(_TYPED_EVENTS.format(split=split_expression))


def load_raw_files(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> None:
    """Register both challenge files as ``raw_events`` and build ``events``."""
    selects = []
    for split, filename in RAW_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; set LTOT_RAW_DIR or paths.raw_dir")
        source = str(path).replace("'", "''")
        # Column order and casing differ between the files, so select by name.
        selects.append(
            f"select '{split}' as split, {', '.join(RAW_COLUMNS)} "
            f"from read_csv('{source}', header = true, all_varchar = true, quote = '\"')"
        )
    con.execute(f"create or replace temp view raw_events as {' union all '.join(selects)}")
    create_events(con)
