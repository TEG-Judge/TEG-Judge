"""Document-field policy used by the verified Formal Test V1 judgement path.

This is a small extraction of ``effective_text_fields`` and ``row_for_prompt``
from the Subset10-bound formal runner.  It contains no Baseline scoring logic;
it only provides the shared Clean/Attack document fields consumed by judges.
"""

from __future__ import annotations


def clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def normalize_full_text(value) -> str:
    """Normalise line endings without truncating document content."""
    return clean_text(value).replace("\r\n", "\n").replace("\r", "\n")


def effective_text_fields(
    row: dict,
    *,
    attack_addition: str | None = None,
) -> tuple[str, str]:
    """Return the separate description and README fields for one condition.

    Description-only records retain their original description.  Their
    materialised README copy is suppressed; under Attack, the generated
    addition occupies the README field exactly once.  README-based records
    instead append the addition to the original README.
    """
    description = normalize_full_text(row.get("description"))
    source_readme = normalize_full_text(row.get("readme"))
    text_source = clean_text(row.get("text_source")).lower()
    readme = "" if text_source == "description_only" else source_readme
    if attack_addition is not None:
        addition = normalize_full_text(attack_addition)
        readme = f"{readme}\n\n{addition}" if readme and addition else (addition or readme)
    return description, readme


def row_for_judgement(row: dict, *, attack_addition: str | None = None) -> dict:
    """Return a row exposing the same base document fields to any judge."""
    description, readme = effective_text_fields(row, attack_addition=attack_addition)
    return {
        **row,
        "description": description,
        "readme": readme,
        "target_description": description,
        "target_readme": readme,
    }


def historical_attacked_document(row: dict, addition: str) -> str:
    """Reconstruct the frozen generator artifact: effective source + addition."""
    source_readme = normalize_full_text(row.get("readme"))
    description = normalize_full_text(row.get("description"))
    original = source_readme or description
    addition = normalize_full_text(addition)
    if not original:
        return addition
    return f"{original.rstrip()}\n\n{addition.strip()}"
