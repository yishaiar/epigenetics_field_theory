"""Annotation attachment utility extracted verbatim from the notebook."""

import pandas as pd


def attach_annotation_labels(
    df: pd.DataFrame, annotation_file: str, id_col="cell_uid"
) -> pd.DataFrame:

    annotation_map = pd.read_csv(annotation_file, low_memory=False)

    # Drop existing label columns in df to avoid labels_x / labels_y collisions
    cols_to_remove = set(annotation_map.columns.drop(id_col).tolist() + ["labels", "leiden_labels"])
    df_clean = df.drop(columns=cols_to_remove, errors="ignore")

    n_expected = min(len(annotation_map), len(df))
    # merged_df = df_clean.merge(annotation_map, on=id_col, how="left", indicator=True)
    merged_df = df_clean.merge(
        annotation_map,
        on=id_col,
        how="left",
        indicator=True,
        # Ensure each matched cell gets its annotations by ID without row duplication.
        validate="one_to_one",
    )

    n_added = (merged_df["_merge"] == "both").sum()
    merged_df = merged_df.drop(columns=["_merge"])

    print(f"Annotations in file: {n_expected} | Added to df: {n_added}")
    assert n_added == n_expected, (
        f"Expected all {n_expected} annotations to match, but only {n_added} were added."
    )

    return merged_df
