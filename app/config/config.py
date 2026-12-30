"""Shared marker selections and experiment-specific analysis parameters."""

# Exclude metadata from marker operations; measured marker columns are not listed here.
# fmt: off
METADATA_COLUMNS = [
    'cell_id', #	Persistent per-cell join key. Preserve it in derived files.
    'Sample', #	Exact sample identifier from the table above.
    'Group', #	Untreated, treated or washout category.

    'Timepoint_h', #	Time point annotation. Read alongside treatment and washout columns.
    'GEM_exposure_h', #	Cumulative gemcitabine exposure. This stays at 96 h during washout.
    'Washout_h', #	Time since gemcitabine removal.
    'Total_elapsed_h', #	Elapsed time from the initial baseline.
    'GEM_present', #	Whether gemcitabine was present at collection.


    'Batch', # Ingestion batch metadata; repeated exports are not biological replicates.
    'Experiment', #	Experiment identifier supplied at ingestion.
    'Source_file', #	Input file provenance.
]



# Marker controls used to calculate each sample's normalization factor.
CONTROL_MARKERS = ["H3.3", "H3","H2A",]



# # CD45 ArcSinh cutoffs used to select cells in each experiment.
# CD45_CUTOFFS_ASINH = {
#     "batch2": TBD,

# }

# # GFP ArcSinh cutoffs used to split cells in each experiment.
# GFP_CUTOFFS_ASINH = {"batch2": TBD,}

# Features used to fit Notebook 3's cell identity UMAP.
CELL_IDENTITY_MARKERS = [
    # "CD109",
    # "CD133",
    "CD24",
    "CD44",
    # "CXCR4",
    "E-cadherin",
    "EPCAM",
    "GAL4",
    "GATA6",
    "Ki67",
    "KRT17",
    "KRT5",
    "MHC-II",
    # "S100A4",
    # "SLC44A4",
    "TSPAN8",
    "Vimentin",
    "phospho-rb",
    "SOX4",
    "Pan-KRT",
]
# EXCLUDED_FROM_UMAP = ["GFP",  "CD45"]
EXCLUDED_FROM_UMAP = []

# Markers used for Notebook 3 heatmaps and Notebook 4 basal/classical comparisons.
# krt5+, krt17+, cd44+ - basal
# gal4+, tspan+ , gata6+ - classic

BASAL_CLASSICAL_SEPARATING_MARKERS = [

    "KRT17",
    "KRT5",
    "CD44",

    "TSPAN8",
    "GATA6",
    "GAL4",



    # "Vimentin",
    # "EPCAM",
    # "CD24",
    # "E-cadherin",
    # "Ki67",
    # "phospho-rb",

    # "CD109",

]


CORE_HISTONES = [
    "H2A",
    "H3",
    "H3.3",
    "H4",
]

EPIGENETIC_MARKERS = [
    # histone modifications
    "H2AK119Ub",
    "H2BK5ac",
    "H3K27ac",
    "H3K27me2",
    "H3K27me3",
    "H3K36me2",
    "H3K36me3",
    "H3K4me1",
    "H3K4me2",
    "H3K4me3",
    "H3K9ac",
    "H3K9me2",
    "H3K9me3",
    "H3S28p",
    "H4K16ac",
    "H4K20me3",
    "pH2AX",
    # chromatin / epigenetic modifiers
    "EZH2",
    "Anti-biotin (MBD)",
    # "ACSS2",
    "H3K18ac",
    "H4K20me1"
]


OTHER_MARKERS = [
    "DNA",
    "p-ERK"
]
