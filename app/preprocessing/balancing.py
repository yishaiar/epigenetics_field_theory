"""GFP-high balancing workflow copied from main1.ipynb cell 31."""

import pandas as pd


# def subsample_gfp_high(
#     data: pd.DataFrame,
#     use_labels: bool = False,
# ) -> tuple[pd.DataFrame, pd.DataFrame]:
#     """Balance GFP-high sample counts and summarize before/after counts.

#     1. Group samples by experiment, condition, and optionally subtype.
#     2. Sample each group to the smallest group size within its experiment.
#     3. Return selected rows and a summary with sample and aggregate counts.

#     Args:
#         data: Z-scored dataframe that already contains only GFP-high cells.
#         use_labels: Whether subtype labels are included in balancing groups.

#     Returns:
#         Selected dataframe and a count summary. Aggregate rows have no
#         ``sample_name`` and sum over samples in each group.
#     """

#     selected_groups = []
#     for _, experiment_data in data.groupby("experiment", sort=True):
#         sample_groups = experiment_data.groupby(group_columns[1:], sort=True, dropna=False)
#         target_size = int(sample_groups.size().min())
#         selected_groups.extend(
#             group.sample(n=target_size, replace=False, random_state=42)
#             for index, (_, group) in enumerate(sample_groups)
#         )
#     selected_data = pd.concat(selected_groups, ignore_index=True)

#     summary: pd.DataFrame = data.groupby(group_columns, dropna=False, sort=True).size().to_frame()
#     summary.columns = ["n_before"]
#     selected_summary = (
#         selected_data.groupby(group_columns, dropna=False, sort=True).size().to_frame()
#     )
#     selected_summary.columns = ["n_selected"]
#     summary = summary.join(selected_summary).fillna({"n_selected": 0}).reset_index()
#     summary["n_selected"] = summary["n_selected"].astype(int)
#     aggregate_summary = (
#         summary.groupby(group_columns[:-1], dropna=False, sort=True)[["n_before", "n_selected"]]
#         .sum()
#         .reset_index()
#     )
#     aggregate_summary["sample_name"] = pd.NA
#     summary = pd.concat([aggregate_summary, summary], ignore_index=True)
#     sort_columns = ["experiment", *(["labels"] if use_labels else []), "condition", "sample_name"]
#     summary["_sample_sort"] = summary["sample_name"].notna()
#     summary = (
#         summary.set_index([*sort_columns[:-1], "_sample_sort", "sample_name"])
#         .sort_index()
#         .reset_index()
#         .drop(columns="_sample_sort")
#     )
#     summary = summary.loc[:, ["n_before", "n_selected", *group_columns]]
#     return selected_data, summary


def subsample_gfp_high(
    data: pd.DataFrame,
    use_labels: bool = False,
    group_columns: tuple[str, str, str] = ("experiment", "condition", "sample_name"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Balance GFP-high sample counts and summarize before/after counts.

    1. Group samples by experiment, condition, and optionally subtype.
    2. Sample each group to the smallest group size within its experiment.
    3. Return selected rows and a summary with sample and aggregate counts.

    Args:
        data: Z-scored dataframe that already contains only GFP-high cells.
        use_labels: Whether subtype labels are included in balancing groups.
        group_columns: Experiment, condition, and sample column names.

    Returns:
        Selected dataframe and a count summary. Aggregate rows have no
        sample name and sum over samples in each group.
    """
    experiment_column, condition_column, sample_column = group_columns
    grouping_columns = [
        experiment_column,
        condition_column,
        *(["labels"] if use_labels else []),
        sample_column,
    ]

    selected_groups = []
    for _, experiment_data in data.groupby(experiment_column, sort=True):
        sample_groups = experiment_data.groupby(grouping_columns[1:], sort=True, dropna=False)
        target_size = int(sample_groups.size().min())
        selected_groups.extend(
            group.sample(n=target_size, replace=False, random_state=42)
            for index, (_, group) in enumerate(sample_groups)
        )
    selected_data = pd.concat(selected_groups, ignore_index=True)

    summary: pd.DataFrame = (
        data.groupby(grouping_columns, dropna=False, sort=True).size().to_frame()
    )
    summary.columns = ["n_before"]
    selected_summary = (
        selected_data.groupby(grouping_columns, dropna=False, sort=True).size().to_frame()
    )
    selected_summary.columns = ["n_selected"]
    summary = summary.join(selected_summary).fillna({"n_selected": 0}).reset_index()
    summary["n_selected"] = summary["n_selected"].astype(int)
    aggregate_summary = (
        summary.groupby(grouping_columns[:-1], dropna=False, sort=True)[["n_before", "n_selected"]]
        .sum()
        .reset_index()
    )
    aggregate_summary[sample_column] = pd.NA
    summary = pd.concat([aggregate_summary, summary], ignore_index=True)
    sort_columns = [
        experiment_column,
        *(["labels"] if use_labels else []),
        condition_column,
        sample_column,
    ]
    summary["_sample_sort"] = summary[sample_column].notna()
    summary = (
        summary.set_index([*sort_columns[:-1], "_sample_sort", sample_column])
        .sort_index()
        .reset_index()
        .drop(columns="_sample_sort")
    )
    summary = summary.loc[:, ["n_before", "n_selected", *grouping_columns]]
    return selected_data, summary
