"""Validate the curated Gartner Hype Cycle dataset and write it as Parquet."""

import json
import re
from pathlib import Path

import pandas as pd

from hyperxiv.storage import write_parquet

PHASES: dict[str, tuple[str, int]] = {
    "IT": ("Innovation Trigger", 1),
    "PK": ("Peak of Inflated Expectations", 2),
    "TR": ("Trough of Disillusionment", 3),
    "SL": ("Slope of Enlightenment", 4),
    "PL": ("Plateau of Productivity", 5),
}

TIME_TO_PLATEAU_VALUES: frozenset[str] = frozenset({"<2y", "2-5y", "5-10y", ">10y", "obsolete"})

MONTHS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_AS_OF_RE = re.compile(r"^(?:as\s+of\s+)?([A-Za-z]+)\s+(\d{4})$", re.IGNORECASE)


def parse_as_of_month(as_of: str) -> int:
    """Extract the 1-based calendar month from a Gartner 'As of <Month> <Year>' string."""
    match = _AS_OF_RE.match(as_of.strip())
    if not match:
        raise ValueError(f"Invalid as_of date format: {as_of!r}")
    month_name = match.group(1).lower()
    if month_name not in MONTHS:
        raise ValueError(f"Unknown month name in as_of: {as_of!r}")
    return MONTHS[month_name]


def load_aliases(source: Path) -> dict[str, str]:
    """Load and validate the Gartner technology alias mapping."""
    payload = json.loads(source.read_text(encoding="utf-8"))
    raw_aliases = payload["aliases"]
    if not isinstance(raw_aliases, dict):
        raise ValueError(f"Expected 'aliases' object in {source}")

    aliases: dict[str, str] = {}
    for raw_key, raw_target in raw_aliases.items():
        key = " ".join(str(raw_key).split())
        target = " ".join(str(raw_target).split())
        if not key or not target:
            raise ValueError(f"Empty alias key or target in {source}: {raw_key!r} -> {raw_target!r}")
        if key == target:
            raise ValueError(f"Self-referential alias in {source}: {key!r}")
        aliases[key] = target

    for key, target in aliases.items():
        if target in aliases:
            raise ValueError(f"Chained alias in {source}: {key!r} -> {target!r} -> {aliases[target]!r}")

    return aliases


def _validate_cycle(entry: dict, seen_cycles: set[tuple[str, int]], aliases: dict[str, str]) -> list[dict]:
    cycle = entry["cycle"]
    cycle_group = entry["cycle_group"]
    cycle_title = entry["cycle_title"]
    year = int(entry["year"])
    as_of = entry["as_of"]
    source_file = entry["source_file"]
    source_url = entry["source_url"]

    if not cycle or not cycle_title:
        raise ValueError(f"Missing cycle identifier or title in entry for year {year}")
    if (cycle, year) in seen_cycles:
        raise ValueError(f"Duplicate (cycle, year) entry: ({cycle!r}, {year})")
    seen_cycles.add((cycle, year))

    as_of_month = parse_as_of_month(as_of)
    technologies = entry["technologies"]
    if not technologies:
        raise ValueError(f"Empty technology list for ({cycle!r}, {year})")

    seen_tech: set[str] = set()
    seen_canonical: set[str] = set()
    rows: list[dict] = []
    for rank, item in enumerate(technologies, start=1):
        raw_tech = item["technology"]
        if not isinstance(raw_tech, str):
            raise ValueError(f"Invalid technology label {raw_tech!r} in ({cycle!r}, {year}) at rank {rank}")
        tech = " ".join(raw_tech.split())
        if not tech:
            raise ValueError(f"Empty technology label in ({cycle!r}, {year}) at rank {rank}")
        tech_key = tech.lower()
        if tech_key in seen_tech:
            raise ValueError(f"Duplicate technology {tech!r} in ({cycle!r}, {year})")
        seen_tech.add(tech_key)

        canonical = aliases.get(tech, tech)
        canonical_key = canonical.lower()
        if canonical_key in seen_canonical:
            raise ValueError(
                f"Alias collision for canonical technology {canonical!r} (from {tech!r}) in ({cycle!r}, {year})"
            )
        seen_canonical.add(canonical_key)

        phase_code = item["phase_code"]
        if phase_code not in PHASES:
            raise ValueError(f"Invalid phase_code {phase_code!r} for {tech!r} in ({cycle!r}, {year})")
        phase_name, phase_order = PHASES[phase_code]

        ttp = item["time_to_plateau"]
        if ttp not in TIME_TO_PLATEAU_VALUES:
            raise ValueError(f"Invalid time_to_plateau {ttp!r} for {tech!r} in ({cycle!r}, {year})")

        rows.append(
            {
                "cycle": cycle,
                "cycle_group": cycle_group,
                "cycle_title": cycle_title,
                "year": year,
                "as_of_month": as_of_month,
                "as_of": as_of,
                "position_rank": rank,
                "technology": tech,
                "canonical_technology": canonical,
                "phase_code": phase_code,
                "phase": phase_name,
                "phase_order": phase_order,
                "time_to_plateau": ttp,
                "source_file": source_file,
                "source_url": source_url,
            }
        )
    return rows


def load_hype_cycles(source: Path, aliases: Path) -> pd.DataFrame:
    """Load and validate the curated Gartner Hype Cycle JSON into a tidy DataFrame.

    Returns one row per (cycle, year, technology), sorted stably by cycle, year,
    curve position_rank, and technology name, with canonical_technology resolved
    from the explicit alias mapping.
    """
    alias_map = load_aliases(aliases)
    payload = json.loads(source.read_text(encoding="utf-8"))
    cycles = payload["cycles"]
    if not cycles:
        raise ValueError(f"No cycles found in {source}")

    seen_cycles: set[tuple[str, int]] = set()
    rows: list[dict] = []
    for entry in cycles:
        rows.extend(_validate_cycle(entry, seen_cycles, alias_map))

    raw_technologies = {row["technology"] for row in rows}
    missing_keys = sorted(set(alias_map) - raw_technologies)
    if missing_keys:
        raise ValueError(f"Alias keys not present in {source}: {missing_keys}")
    missing_targets = sorted(set(alias_map.values()) - raw_technologies)
    if missing_targets:
        raise ValueError(f"Alias targets not present in {source}: {missing_targets}")

    df = pd.DataFrame(rows)
    return df.sort_values(["cycle", "year", "position_rank", "technology"], ignore_index=True)


def save_hype_cycles(source: Path, aliases: Path, out: Path) -> int:
    """Validate the Gartner Hype Cycle JSON and aliases, write Parquet, and return the row count."""
    df = load_hype_cycles(source, aliases)
    write_parquet(df, out)
    return len(df)
