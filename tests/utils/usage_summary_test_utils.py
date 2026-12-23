import re
from typing import Dict, List, Tuple


def logged_estimates(caplog) -> List[str]:
    return [record.getMessage() for record in caplog.records if "would take" in record.getMessage()]


def summary_table_rows(table: str) -> Dict[str, Tuple[str, str]]:
    rows = {}
    for line in table.splitlines()[1:]:
        label, value, *note = re.split(r"\s{2,}", line.strip(), maxsplit=2)
        rows[label] = (value, note[0] if note else "")
    return rows
