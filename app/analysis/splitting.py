"""Build named, filtered analysis tables for requested metadata combinations.

The goal is to make common analysis groups easy to select and distinguish:
each requested combination becomes a DataFrame containing the chosen markers
and metadata, keyed by a compact name that preserves sample identity.
"""

from collections.abc import Sequence
import pandas as pd

_SPLIT_VALUE_NAMES = {
    "treated": ("trt", ("gem",)),
    "untreated": ("unt", ()),
    "basal": ("bsl", ()),
    "classic": ("cls", ()),
    "classical": ("clsscl", ()),
    "batch_4_extra_treatment": ("b4", ()),
    "batch4_extra_treatment": ("b4", ()),
}


def _matching_split_values(value: str) -> list[str]:
    """Find canonical split values matched by a value or alias.

    Args:
        value: Full or abbreviated split value to match.

    Returns:
        Canonical values whose registered name or alias matches ``value``.
    """
    return [
        canonical
        for canonical, (short_name, aliases) in _SPLIT_VALUE_NAMES.items()
        if value in {canonical, short_name, *aliases}
    ]


def _resolve_split_input(value: str, value_to_column: dict[str, str]) -> str:
    """Resolve a short split value against values observed in the data.

    Exact values in ``value_to_column`` take precedence over aliases. If an
    alias has multiple observed canonical matches, resolution is ambiguous.

    Args:
        value: Requested full or abbreviated split value.
        value_to_column: Mapping of observed split values to metadata columns.

    Returns:
        The matching observed value, or ``value`` when no alias is registered.

    Raises:
        ValueError: If the alias matches multiple observed values.
    """
    if value in value_to_column:
        return value

    candidates = _matching_split_values(value)
    if not candidates and value.startswith("b") and value[1:].isdigit():
        candidates = (f"batch{value[1:]}",)
    if not candidates:
        return value

    matches = [candidate for candidate in candidates if candidate in value_to_column]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous short split value {value!r}: {matches}")
    return matches[0] if matches else value


def _abbreviate_name_value(value: str) -> str:
    """Abbreviate known metadata values for use in a split title.

    Registered condition and subtype names are replaced with their configured
    abbreviations. Batch names are shortened, including when embedded in a
    compound value separated by underscores. Unrecognized parts are preserved.

    Args:
        value: Metadata value to abbreviate.

    Returns:
        The abbreviated value, with compound parts joined by underscores.
    """
    matching_values = _matching_split_values(value)
    if matching_values:
        return _SPLIT_VALUE_NAMES[matching_values[0]][0]

    parts = []
    for part in value.split("_"):
        matching_values = _matching_split_values(part)
        if matching_values:
            part = _SPLIT_VALUE_NAMES[matching_values[0]][0]
        elif part in {"batch2", "batch3"}:
            part = f"b{part.removeprefix('batch')}"
        elif part.startswith("batch"):
            part = f"btch{part.removeprefix('batch')}"
        parts.append(part)
    return "_".join(parts)


def select_mask_values(
    requested_values: Sequence[str], value_to_column: dict[str, str]
) -> list[str]:
    """Remove redundant metadata values when a sample identifies the split.

    When a requested value maps to ``sample`` or ``sample_name``, experiment
    and condition values are omitted because the sample name identifies the
    requested group. Other requested values retain their original order.

    Args:
        requested_values: Split values selected by the caller.
        value_to_column: Mapping from split values to metadata column names.

    Returns:
        Values to use when building the row-selection mask.

    Raises:
        KeyError: If a requested value is absent from ``value_to_column``.
    """
    includes_sample = any(
        value_to_column[value] in {"sample", "sample_name"} for value in requested_values
    )
    if not includes_sample:
        return list(requested_values)
    return [
        value
        for value in requested_values
        if value_to_column[value] not in {"experiment", "condition"}
    ]


def build_split_name(
    requested_values: Sequence[str],
    value_to_column: dict[str, str],
) -> str:
    """Create a compact display name for a requested split.

    Values selected for the mask are derived from the requested values,
    abbreviated, and joined with underscores. The name is prefixed with
    ``all`` when the request does not identify a batch through an experiment
    value or a batch-prefixed sample name.

    Args:
        requested_values: All resolved values in the requested split.
        value_to_column: Mapping from split values to metadata column names.

    Returns:
        A compact split name suitable for a plot label.

    Raises:
        KeyError: If a requested value is absent from ``value_to_column``.
    """
    selected_mask_values = select_mask_values(requested_values, value_to_column)
    title_values = [_abbreviate_name_value(value) for value in selected_mask_values]
    has_batch = any(
        value_to_column[value] == "experiment"
        or (value_to_column[value] in {"sample", "sample_name"} and value.startswith("batch"))
        for value in requested_values
    )
    if not has_batch:
        title_values.insert(0, "all")
    return "_".join(title_values)


def get_value_to_column(
    df: pd.DataFrame,
    split_features: Sequence[str] = ("experiment", "condition", "sample_name", "labels"),
) -> dict[str, str]:
    """Map each distinct observed split value to its metadata column.

    Null values are skipped, and values are converted to strings to match the
    split API. A value shared by different columns cannot be represented
    unambiguously and causes an error.

    Args:
        df: Input table containing the metadata columns.
        split_features: Metadata columns to include in the mapping.

    Returns:
        A mapping from each observed non-null value to its source column.

    Raises:
        ValueError: If a requested column is missing or a value occurs in
            more than one requested column.
    """
    missing_columns = [column for column in split_features if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing split feature columns: {missing_columns}")

    value_to_column: dict[str, str] = {}
    for column in split_features:
        for value in df[column].dropna().unique():
            value_key = str(value)
            previous_column = value_to_column.get(value_key)
            if previous_column is not None and previous_column != column:
                raise ValueError(
                    f"Split value {value_key!r} appears in both {previous_column!r} and {column!r}"
                )
            value_to_column[value_key] = column
    return value_to_column


def get_requested_values(
    splits: Sequence[Sequence[str]], value_to_column: dict[str, str]
) -> list[list[str]]:
    """Resolve split aliases and validate the requested values.

    The returned list preserves the order and grouping of ``splits``. Each
    value is resolved against ``value_to_column`` before validation.

    Args:
        splits: Requested split groups, each containing metadata values.
        value_to_column: Mapping of observed values to metadata columns.

    Returns:
        Resolved split groups in the same order as the input.

    Raises:
        ValueError: If more than eight groups are requested or a value is
            unknown in its group.
    """
    if len(splits) > 8:
        raise ValueError("splits must contain no more than eight entries")
    requested_valuess: list[list[str]] = []
    for i, split_values in enumerate(splits):
        # Resolve aliases and reject values that do not occur in the input.
        requested_values = [_resolve_split_input(value, value_to_column) for value in split_values]
        unknown_values = [value for value in requested_values if value not in value_to_column]
        if unknown_values:
            raise ValueError(f"Unknown split values: {unknown_values} in split {i + 1}")
        requested_valuess.append(requested_values)
    return requested_valuess


def get_split_results(
    df: pd.DataFrame,
    split_value: Sequence[str],
    value_to_column: dict[str, str],
) -> tuple[pd.Index, dict[str, list[object]]]:
    """Return matching row indexes and unique values for their split features.

    A sample value makes experiment and condition values redundant; those
    values are omitted from the mask. An empty split selects every row.

    Args:
        df: Input table containing split metadata columns.
        split_value: Resolved metadata values defining the requested group.
        value_to_column: Mapping of split values to metadata column names.

    Returns:
        A tuple containing matching index labels and a mapping from each split
        feature to its unique non-null values among the matching rows.

    Raises:
        ValueError: If a split value is unknown or a required metadata column
            is missing from ``df``.
    """
    unknown_values = [value for value in split_value if value not in value_to_column]
    if unknown_values:
        raise ValueError(f"Unknown split values: {unknown_values}")

    split_features = list(dict.fromkeys(value_to_column.values()))
    missing_columns = [column for column in split_features if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing split feature columns: {missing_columns}")

    selected_values = select_mask_values(split_value, value_to_column)
    mask = pd.Series(True, index=df.index)
    for value in selected_values:
        mask &= df[value_to_column[value]].astype(str).eq(value)
    matched_index = df.index[mask]
    unique_split_values = {
        column: df.loc[mask, column].dropna().unique().tolist() for column in split_features
    }
    return matched_index, unique_split_values
