"""Event histories as time-ordered codes, for the bag-of-codes and recurrent models."""

import duckdb
import pandas as pd

_CODE = """
    case
      when is_opioid_fill then 'opioid:' || drug_name || ':' || case
          when supply is null then 'unknown' when supply <= 7 then 'week'
          when supply <= 29 then 'weeks' else 'month' end
      when is_opioid_reject then 'opioid_reject:' || coalesce(reject_status, '')
      when is_paid_rx then 'rx:' || drug_class
      when is_rejected_rx then 'reject:' || reject_status
      when is_new_rx then 'new_rx:' || drug_class
      when is_medical then 'dx:' || diagnosis
      when is_call then 'call:' || call_category || ':' || coalesce(call_reason, '')
      else event
    end
"""


def build_sequences(con: duckdb.DuckDBPyConnection, max_events: int) -> pd.DataFrame:
    """Return the latest ``max_events`` codes and their ages in days, oldest first."""
    return (
        con.execute(
            f"""
            with coded as (
              select episode_id, rel, {_CODE} as code from history
            ), daily as (
              select distinct * from coded where code is not null
            ), ranked as (
              select *, row_number() over (
                partition by episode_id order by rel desc, code) as recency
              from daily
            ), lists as (
              select episode_id,
                list(code order by recency desc) as codes,
                list(-rel order by recency desc) as ages
              from ranked where recency <= {int(max_events)} group by 1
            )
            select episode_id, coalesce(codes, []) as codes, coalesce(ages, []) as ages
            from episodes left join lists using (episode_id) order by episode_id"""
        )
        .df()
        .set_index("episode_id")
    )
