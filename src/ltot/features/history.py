"""The leakage guard: the only relation that feature code may read.

``history`` holds each episode's events up to and including its anchor day, with ``rel``
counting days relative to the anchor (0 or negative). Nothing after the prediction point can
reach a feature, because no later row exists in this relation.
"""

import duckdb


def create_history(con: duckdb.DuckDBPyConnection) -> None:
    """Join ``episodes`` to ``events`` and keep only what is known at prediction time."""
    con.execute("""
        create or replace temp table history as
        select e.episode_id, v.* exclude (id, split, day), v.day - e.anchor_day as rel
        from episodes e
        join events v on v.id = e.id and v.day <= e.anchor_day
    """)
