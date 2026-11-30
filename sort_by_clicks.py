"""Sort the search-query CSV by clicks, most clicks first.

Usage:
    python sort_by_clicks.py [input.csv] [output.csv]

Defaults to data/search_queries.csv/query-2026-11-09.csv and writes
data/query_sorted_by_clicks.csv.
"""

import csv
import sys
from pathlib import Path

DEFAULT_INPUT = Path("data/search_queries.csv/query-2026-11-09.csv")
DEFAULT_OUTPUT = Path("data/query_sorted_by_clicks.csv")


def to_number(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0  # treat blank or invalid click counts as 0


def main() -> None:
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_INPUT
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT

    # utf-8-sig strips the byte-order mark at the start of the file
    with input_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    rows.sort(key=lambda row: to_number(row["clicks"]), reverse=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Sorted {len(rows)} rows by clicks -> {output_path}")


if __name__ == "__main__":
    main()
