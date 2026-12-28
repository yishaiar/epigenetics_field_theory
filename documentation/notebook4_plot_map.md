All KDE figures use `BASAL_CLASSICAL_SEPARATING_MARKERS`, a 13-entry list marker panel.


**Treated and untreated subtype overlay by batch/ all batches together**
Output: `KDE_OUT/all_experiments/treated_vs_untreated_subtypes_batch_{i}.png`
six curves in one figure for each batch:

- Treated batch_{i}
- Untreated batch_{i}
- Treated basal batch_{i}
- Untreated basal batch_{i}
- Treated classic batch_{i}
- Untreated classic batch_{i}


**Treated and untreated overlay by batch**
Output: `KDE_OUT/all_experiments/treated_vs_untreated_by_batch.png`
six curves in one figure for each batch:

- Treated batch_2
- Untreated batch_2
- Treated batch_3
- Untreated batch_3
- Treated batch_4
- Untreated batch_4

- Treated all
- Untreated all


**Temporal (/by batch) treated subtype overlay**
Output: `KDE_OUT/all_experiments/temporal_(/batches)_treated_subtype.png`
six curves in one figure for each batch:

- Treated basal batch_2
- Treated classic batch_2
- Treated basal batch_3
- Treated classic batch_3
- Treated basal batch_4
- Treated classic batch_4

- Treated basal all
- Treated classic all

**Temporal (/by batch) utreated subtype overlay**
Output: `KDE_OUT/all_experiments/temporal_(/batches)_treated_subtype.png`
six curves in one figure for each batch:

- Untreated basal batch_2
- Untreated classic batch_2
- Untreated basal batch_3
- Untreated classic batch_3
- Untreated basal batch_4
- Untreated classic batch_4

- Untreated basal all
- Untreated classic all




**Basal and Classic subtype overlay by batch**
Output: `KDE_OUT/all_experiments/subtypes_by_batch.png`
six curves in one figure for each batch:

- Basal batch_2
- Classic batch_2
- Basal batch_3
- Classic batch_3
- Basal batch_4
- Classic batch_4

- Basal all
- Classic all

**Basal subtype treated and untreated overlay by batch**
Output: `KDE_OUT/all_experiments/treated_vs_untreated_basal_by_batch.png`
six curves in one figure for each batch:

- Basal treated batch_2
- Basal untreated batch_2
- Basal treated batch_3
- Basal untreated batch_3
- Basal treated batch_4
- Basal untreated batch_4

- Basal treated all
- Basal untreated all

**Classic subtype treated and untreated overlay by batch**
Output: `KDE_OUT/all_experiments/treated_vs_untreated_classic_by_batch.png`
six curves in one figure for each batch:

- Classic treated batch_2
- Classic untreated batch_2
- Classic treated batch_3
- Classic untreated batch_3
- Classic treated batch_4
- Classic untreated batch_4

- Classic treated all
- Classic untreated all






## future:


| Scope | Inputs | Output directory |
| --- | --- | --- |
| Treated/untreated sample pairs | Every treated sample paired with every untreated sample within its experiment | `KDE_OUT/mouse_pairs/<experiment>/<treated_sample>_vs_<untreated_sample>/` |
