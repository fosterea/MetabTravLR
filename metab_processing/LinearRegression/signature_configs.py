"""Single source of truth for the signature-analysis datasets: gene-set lists, per-cell
settings, data paths, and the SLURM partition hint. Shared by the compute script
(`signature_run.py` / `signature_batch.py`), the dispatch notebook, and the viewer
notebooks so compute and plotting never drift."""
from dataclasses import dataclass, field

from metab_processing.metab_travlr_config import DATA_DIR

DBVER = '2024.1.Hs'
CATEGORIES = ('h.all', 'c2.cp.kegg_legacy', 'c2.cp.reactome', 'c2.cp.wikipathways', 'c5.go.bp')
CACHE_ROOT = f'{DATA_DIR}/signature_cache'

# --- T-cell program signatures we PREDICT (pseudo-gene targets) ---
TCELL_TARGETS = [
    'HALLMARK_IL2_STAT5_SIGNALING',
    'KEGG_T_CELL_RECEPTOR_SIGNALING_PATHWAY',
    'GOBP_T_CELL_MEDIATED_CYTOTOXICITY',
    'KEGG_NATURAL_KILLER_CELL_MEDIATED_CYTOTOXICITY',
    'HALLMARK_TNFA_SIGNALING_VIA_NFKB',
    'HALLMARK_INTERFERON_GAMMA_RESPONSE',
    'HALLMARK_INTERFERON_ALPHA_RESPONSE',
    'GOBP_CELL_KILLING',
    'GOBP_GRANZYME_MEDIATED_PROGRAMMED_CELL_DEATH_SIGNALING_PATHWAY',
    'GOBP_LYMPHOCYTE_MEDIATED_IMMUNITY',
]
NEG_CONTROL = ['HALLMARK_PANCREAS_BETA_CELLS', 'HALLMARK_SPERMATOGENESIS']

# Metabolic program signatures also PREDICTED as targets (the melanoma metabolic block),
# added to the cancer datasets alongside the T-cell targets. (The colon list already has
# these.) NOTE: hypoxia/glycolysis/oxphos are also cancer FACTORS -- a gene set can be both a
# predicted target (the cell's own program) and a neighborhood factor (a neighbor's program).
METABOLIC_TARGETS = [
    'HALLMARK_HYPOXIA', 'HALLMARK_GLYCOLYSIS', 'HALLMARK_OXIDATIVE_PHOSPHORYLATION',
    'HALLMARK_FATTY_ACID_METABOLISM', 'HALLMARK_MTORC1_SIGNALING',
]

# Manual (non-MSigDB) negative-control gene sets: {name: [literal gene list]}. Resolved from
# the list directly (not the MSigDB library). Cancers only. The islet/neuroendocrine set below
# complements HALLMARK_PANCREAS_BETA_CELLS but with less overlap with T-cell-expressed genes.
MANUAL_NEG_CONTROLS = {
    'MANUAL_ISLET_NEG_CONTROL': [
        'ABCC8', 'CHGA', 'DCX', 'G6PC2', 'PCSK1', 'PCSK2', 'PKLR', 'SCGN', 'SLC2A2', 'SYT13',
    ],
}

# --- Cancer-associated signatures ADDED AS FACTORS (spatial-neighborhood predictors) ---
CANCER_FACTORS = [
    'HALLMARK_G2M_CHECKPOINT', 'HALLMARK_E2F_TARGETS', 'HALLMARK_ANGIOGENESIS',
    'HALLMARK_P53_PATHWAY', 'HALLMARK_KRAS_SIGNALING_UP', 'HALLMARK_KRAS_SIGNALING_DN',
    'HALLMARK_MYC_TARGETS_V1',
    'HALLMARK_GLYCOLYSIS', 'HALLMARK_HYPOXIA', 'HALLMARK_OXIDATIVE_PHOSPHORYLATION',
    'HALLMARK_CHOLESTEROL_HOMEOSTASIS', 'HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY',
    'KEGG_GLYCOLYSIS_GLUCONEOGENESIS', 'KEGG_PENTOSE_PHOSPHATE_PATHWAY',
    'KEGG_CITRATE_CYCLE_TCA_CYCLE', 'KEGG_ONE_CARBON_POOL_BY_FOLATE', 'KEGG_PURINE_METABOLISM',
]
BREAST_FACTORS = ['HALLMARK_ESTROGEN_RESPONSE_EARLY', 'HALLMARK_ESTROGEN_RESPONSE_LATE',
                  'WP_BREAST_CANCER_PATHWAY']
VESSEL = {'VESSEL_PECAM1': ['PECAM1']}      # CD31 == PECAM1, a 1-gene vessel-marker factor

# Penalty grid for the "penalty sweep over subsamples" feature (least_squares.
# sweep_subsample_betas / signature_batch.compute_sweep_dataset), keyed by fit method --
# l1 and ridge need very different scales. Shared by all three dataset configs below.
SWEEP_PENALTIES = {
    'l1': [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
    'ridge': [50, 100, 200, 400, 800, 1600, 3200],
}

COLON_SIGNATURES = [
    'GOBP_INTESTINAL_EPITHELIAL_CELL_DIFFERENTIATION',
    'HALLMARK_TNFA_SIGNALING_VIA_NFKB', 'HALLMARK_INFLAMMATORY_RESPONSE',
    'HALLMARK_OXIDATIVE_PHOSPHORYLATION', 'HALLMARK_GLYCOLYSIS', 'HALLMARK_HYPOXIA',
    'HALLMARK_FATTY_ACID_METABOLISM', 'HALLMARK_MTORC1_SIGNALING',
    'HALLMARK_APICAL_JUNCTION', 'HALLMARK_APICAL_SURFACE', 'HALLMARK_BILE_ACID_METABOLISM',
    'HALLMARK_XENOBIOTIC_METABOLISM', 'GOBP_BICARBONATE_TRANSPORT', 'GOBP_SODIUM_ION_TRANSPORT',
    'GOBP_DEFENSE_RESPONSE_TO_BACTERIUM', 'GOBP_ANTIMICROBIAL_HUMORAL_RESPONSE',
]


# SLC transporter genes (SLC#A#, and SLCO#X# e.g. SLCO1B1); the `$` excludes pseudogenes
# like SLC2A1P.
SLC_REGEX = r'^SLC([0-9]+A[0-9]+|O[0-9]+[A-Z][0-9]+)$'


@dataclass
class DatasetConfig:
    name: str                       # short key, also the cache subdir
    kind: str                       # 'cancer' | 'colon'
    adata_path: str
    cell_type_col: str              # obs column of cell-type annotation
    target_signatures: list         # predicted (pseudo-gene targets)
    neg_controls: list = field(default_factory=list)
    # cancer-only
    t_cell_types: list = field(default_factory=list)   # cell types the regression FITS on
    # (name is historical -- for `breast_allcells` this is EVERY cell type, not just T cells)
    cancer_factors: list = field(default_factory=list)
    vessel: dict = field(default_factory=dict)
    manual_sets: dict = field(default_factory=dict)   # {name: [literal gene list]} targets
    # penalty-sweep settings (least_squares.sweep_subsample_betas / signature_batch.
    # compute_sweep_dataset)
    sweep_penalties: dict = field(default_factory=dict)   # {method: [penalty, ...]}
    sweep_k: int = 4                                      # n_subsamples for the sweep
    sweep_cell_types: list = field(default_factory=list)  # cell types to POOL for the
    # sweep; empty -> default resolved at compute time (signature_batch._sweep_cell_types)
    # colon-only
    annot_col: str = None
    cell_type: str = None
    condition_col: str = None
    patient_col: str = None
    sample_col: str = None
    single_gene: str = None
    # regression settings
    method: str = 'l1'
    penalty: float = 0.005
    # method: str = 'ridge'
    # penalty: float = 800
    l1_ratio: float = 0.5
    standardize: bool = True
    factor_group: str = 'nbhd'      # 'nbhd' (cancer neighborhood) | 'slc' (SLC genes) | 'both'
    slc_pattern: str = SLC_REGEX    # var_names regex selecting the SLC factors
    # Target-y transform + extra covariates (both cache-keyed via `cache_dir`, so a variant
    # NEVER overwrites the default run). `y_transform`: 'normalized' (the default -- the
    # pseudo-gene score summed on the log1p(raw) `normalized_count` layer, i.e. unchanged) |
    # 'cpm' (score summed on log1p(CPM); X factors stay on `normalized_count`). `covariates`:
    # subset of ('n_total_genes', 'n_total_transcripts') added as cell-autonomous custom
    # predictors (like a TF), included by `custom='all'`.
    y_transform: str = 'normalized'
    covariates: tuple = ()
    # Factor groups (subset of 'tf','lr','ltf') dropped from the x_factor_map design (see
    # least_squares.get_gene_factors/fit_gene_betas `exclude_groups`); cache-keyed below.
    exclude_factor_groups: tuple = ()
    n_sub: int = 200
    lower: int = 15
    upper: int = 85
    dbver: str = DBVER
    categories: tuple = CATEGORIES
    cache_root: str = CACHE_ROOT
    slurm_hint: str = ''            # human note for the dispatch notebook

    @property
    def cache_dir(self):
        # Backward-compatible nesting: the DEFAULT (nbhd, normalized y, no covariates)
        # resolves to the historical `{cache_root}/{name}` path byte-for-byte. Each non-default
        # knob appends its own subdir so a new variant is cached SEPARATELY (never overwrites):
        #   factor_group != 'nbhd' -> /fg_{factor_group}
        #   y_transform  != 'normalized' -> /y_{y_transform}
        #   covariates non-empty         -> /cov_{a+b+...}  (sorted, '+'-joined)
        #   exclude_factor_groups non-empty -> /excl_{a+b+...}  (sorted, '+'-joined)
        base = f'{self.cache_root}/{self.name}'
        if self.factor_group != 'nbhd':
            base = f'{base}/fg_{self.factor_group}'
        parts = []
        if self.y_transform != 'normalized':
            parts.append(f'y_{self.y_transform}')
        if self.covariates:
            # sorted+deduped: the fit is set-like in the covariates (add_count_covariates
            # dedupes by name), so ('a','b'), ('b','a') and ('a','a') must share one dir.
            parts.append('cov_' + '+'.join(sorted(set(self.covariates))))
        if self.exclude_factor_groups:
            parts.append('excl_' + '+'.join(sorted(set(self.exclude_factor_groups))))
        return base if not parts else base + '/' + '__'.join(parts)


CONFIGS = {
    'cervical': DatasetConfig(
        name='cervical', kind='cancer',
        adata_path=f'{DATA_DIR}/Atera/FFPE_Human_Cervical_Cancer/LinearRegression/hvgall_x_adata.h5ad',
        cell_type_col='cell_type',
        t_cell_types=['Naive & Memory T Cells', 'Regulatory T Cells',
                      'Cytotoxic T Cells', 'Exhausted T Cells'],
        target_signatures=TCELL_TARGETS + METABOLIC_TARGETS, neg_controls=NEG_CONTROL,
        cancer_factors=CANCER_FACTORS, vessel=VESSEL, manual_sets=MANUAL_NEG_CONTROLS,
        sweep_penalties=SWEEP_PENALTIES,
        slurm_hint='savio3 bigmem (large whole-transcriptome dataset)'),

    'breast': DatasetConfig(
        name='breast', kind='cancer',
        adata_path=f'{DATA_DIR}/Atera/FFPE_Human_Breast_Cancer/LinearRegression/hvgall_x_adata.h5ad',
        cell_type_col='cell_type',
        t_cell_types=['T Lymphocytes'],       # single T type -> one run per signature
        target_signatures=TCELL_TARGETS + METABOLIC_TARGETS, neg_controls=NEG_CONTROL,
        cancer_factors=BREAST_FACTORS + CANCER_FACTORS, vessel=VESSEL,
        manual_sets=MANUAL_NEG_CONTROLS, sweep_penalties=SWEEP_PENALTIES,
        slurm_hint='savio3 htc'),

    # Breast, but the regression runs on EVERY cell type (not just T cells) for the single
    # HALLMARK_HYPOXIA target. Same data/factors as `breast`; the dispatch passes the usual
    # --factor-group both --y-transform cpm --covariates n_total_genes, so it caches under
    # breast_allcells/fg_both/y_cpm__cov_n_total_genes. runspecs -> all_pooled +
    # all_pooled_cov_cell_type + one {ct}_only per cell type below.
    'breast_allcells': DatasetConfig(
        name='breast_allcells', kind='cancer',
        adata_path=f'{DATA_DIR}/Atera/FFPE_Human_Breast_Cancer/LinearRegression/hvgall_x_adata.h5ad',
        cell_type_col='cell_type',
        t_cell_types=[                          # every breast cell type -> one {ct}_only run each
            '11q13 High Grade DCIS Cells', 'CAFs, Low Grade DCIS Associated',
            'Luminal-like Amorphous DCIS Cells', 'Basal-like Structured DCIS Cells',
            'Endothelial Cells', 'Myoepithelial Cells', 'Pericytes', 'T Lymphocytes',
            'CXCL14+ Fibroblasts', 'Dendritic Cells', 'CAFs, High Grade DCIS Associated',
            'Macrophages', 'Plasma & Mast Cell Mixture', '11q13 High Grade DCIS Cells (Mitotic)',
            '11q13 High Grade DCIS Tumor Cells (G1/S)', 'Plasma Cells', 'Myeloid Cells',
            'Apocrine Cells', 'Mast Cells',
        ],
        target_signatures=['HALLMARK_HYPOXIA'], neg_controls=[],
        cancer_factors=BREAST_FACTORS + CANCER_FACTORS, vessel=VESSEL,
        sweep_penalties=SWEEP_PENALTIES,
        slurm_hint='savio3 htc'),

    'colon': DatasetConfig(
        name='colon', kind='colon',
        adata_path=f'{DATA_DIR}/Alexi_UC_Full_Data/processed_adata.h5ad',
        cell_type_col='25_06_11_ICI_5K_Coarse_annotations',
        annot_col='25_06_11_ICI_5K_Coarse_annotations', cell_type='IEC',
        condition_col='240927_Condition', patient_col='25_06_11_Patient_ID_HS', sample_col='slice',
        single_gene='DUOX2',
        target_signatures=COLON_SIGNATURES, neg_controls=NEG_CONTROL,
        sweep_penalties=SWEEP_PENALTIES,
        slurm_hint='savio3 htc'),
}
