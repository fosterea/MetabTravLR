"""Tests for `metab_processing/LinearRegression/signature_batch.py` -- the shared compute
surface for the signature-analysis cache + SLURM dispatch. Synthetic data only (no network,
no `load_msigdb`); `compute_dataset` is NOT tested end-to-end here since it calls the
network `load_msigdb` -- see the module docstring / task spec."""
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from unittest import mock

warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import anndata as ad

from metab_processing.LinearRegression import signature_batch as sb
from metab_processing.LinearRegression.signature_configs import DatasetConfig

N = 80
SIG_GENES = ["A", "B", "C", "D"]
OTHER = ["TF1", "TF2", "LIG", "REC"]
GENES = SIG_GENES + OTHER


def _make_store_adata(seed=0):
    """Same fixture shape as `tests/test_signature_helpers.py::_make_store_adata`: a tiny
    adata with a hand-built factor store + spatial + a cell_type with two T subtypes and an
    'other' type, so pooled / covariate / per-type run specs all have cells to fit on."""
    rng = np.random.default_rng(seed)
    X = (rng.random((N, len(GENES))).astype(np.float32) + 0.1)
    a = ad.AnnData(X=X.copy())
    a.var_names = GENES
    a.obs_names = [f"c{i}" for i in range(N)]
    a.layers["normalized_count"] = X.copy()
    a.obsm["spatial"] = rng.uniform(0, 300, size=(N, 2))
    cts = np.array(["T1", "T2", "other"])[rng.integers(0, 3, size=N)]
    a.obs["cell_type"] = pd.Categorical(cts)

    cols = ["TF1", "TF2", "B"]
    a.obsm["x_factors"] = X[:, [GENES.index("TF1"), GENES.index("TF2"), GENES.index("B")]].copy()
    a.uns["x_factors_cols"] = cols
    a.uns["x_factor_map"] = {"A": ["TF1", "B"], "B": ["TF1"], "C": ["TF2"], "D": ["TF2"]}
    a.uns["x_genes"] = ["A", "B", "C", "D"]
    return a


def _minimal_cfg(**overrides):
    kwargs = dict(
        name="test", kind="cancer", adata_path="", cell_type_col="cell_type",
        target_signatures=["TARGET"], neg_controls=[],
        t_cell_types=["T1", "T2"], cancer_factors=[], vessel={},
        method="OLS", penalty=1.0, standardize=False, n_sub=4, lower=15, upper=85,
    )
    kwargs.update(overrides)
    return DatasetConfig(**kwargs)


class RunspecsCancerTests(unittest.TestCase):
    def test_two_t_cell_types_has_pooled_and_cov_and_per_type(self):
        cfg = _minimal_cfg(t_cell_types=["T1", "T2"])
        specs = sb.runspecs(cfg)
        labels = [s["label"] for s in specs]
        self.assertIn("all_pooled", labels)
        self.assertIn("all_pooled_cov_cell_type", labels)
        self.assertIn("T1_only", labels)
        self.assertIn("T2_only", labels)
        self.assertEqual(len(specs), 4)

        pooled = next(s for s in specs if s["label"] == "all_pooled")
        self.assertEqual(pooled["annot_col"], "_tcell_group")
        self.assertEqual(pooled["annot_value"], "GROUP")
        self.assertIsNone(pooled["onehot_col"])
        self.assertIsNone(pooled["subset"])

        cov = next(s for s in specs if s["label"] == "all_pooled_cov_cell_type")
        self.assertEqual(cov["annot_col"], "_tcell_group")
        self.assertEqual(cov["onehot_col"], "cell_type")

        t1 = next(s for s in specs if s["label"] == "T1_only")
        self.assertEqual(t1["annot_col"], "cell_type")
        self.assertEqual(t1["annot_value"], "T1")
        self.assertIsNone(t1["onehot_col"])

    def test_single_t_cell_type_has_only_per_type_run(self):
        cfg = _minimal_cfg(t_cell_types=["T1"])
        specs = sb.runspecs(cfg)
        labels = [s["label"] for s in specs]
        self.assertEqual(labels, ["T1_only"])
        self.assertNotIn("all_pooled", labels)


class RunspecsColonTests(unittest.TestCase):
    def _colon_cfg(self):
        return _minimal_cfg(
            kind="colon", t_cell_types=[], target_signatures=["TARGET"], neg_controls=[],
            annot_col="cell_type", cell_type="T1",
            condition_col="condition", patient_col="patient", sample_col="sample",
            single_gene="A",
        )

    def test_colon_grid_labels_and_subsets(self):
        cfg = self._colon_cfg()
        specs = sb.runspecs(cfg)
        # 4 "all" covariate runs + 3 conditions x 3 covariates = 13
        self.assertEqual(len(specs), 13)
        labels = [s["label"] for s in specs]
        for expected in ("all__cov_none", "all__cov_condition", "all__cov_patient",
                         "all__cov_sample"):
            self.assertIn(expected, labels)
        for cond in ("UC", "HC", "ICI"):
            for expected in (f"{cond}__cov_none", f"{cond}__cov_patient",
                             f"{cond}__cov_sample"):
                self.assertIn(expected, labels)

        all_none = next(s for s in specs if s["label"] == "all__cov_none")
        self.assertEqual(all_none["annot_col"], "cell_type")
        self.assertEqual(all_none["annot_value"], "T1")
        self.assertIsNone(all_none["onehot_col"])
        self.assertIsNone(all_none["subset"])

        all_cond = next(s for s in specs if s["label"] == "all__cov_condition")
        self.assertEqual(all_cond["onehot_col"], "condition")
        self.assertIsNone(all_cond["subset"])

        uc_patient = next(s for s in specs if s["label"] == "UC__cov_patient")
        self.assertEqual(uc_patient["onehot_col"], "patient")
        self.assertEqual(uc_patient["subset"], ("condition", "UC"))


class SlugAndCachePathTests(unittest.TestCase):
    def test_slug_strips_specials_and_edges(self):
        self.assertEqual(sb._slug("HALLMARK_IL2 STAT5!!"), "HALLMARK_IL2_STAT5")
        self.assertEqual(sb._slug("  weird//name--here  "), "weird_name_here")
        self.assertEqual(sb._slug("T1_only"), "T1_only")

    def test_cache_path_puts_file_under_params_subdir(self):
        cfg = _minimal_cfg(method="l1", penalty=0.005, standardize=True)
        p = sb.cache_path(cfg, "HALLMARK_FOO", "T1_only")
        self.assertEqual(p.parent.parent.as_posix(), cfg.cache_dir)
        self.assertEqual(p.parent.name, sb.params_slug("l1", 0.005, cfg.l1_ratio, True))
        self.assertEqual(p.name, "HALLMARK_FOO__T1_only.parquet")


class NumAndParamsSlugTests(unittest.TestCase):
    def test_num_matches_regardless_of_literal_form(self):
        self.assertEqual(sb._num(0.005), sb._num(5e-3))
        self.assertEqual(sb._num(0.005), "0p005")

    def test_num_handles_scientific_and_negative(self):
        self.assertEqual(sb._num(1e-05), "1em05")
        self.assertEqual(sb._num(-0.5), "m0p5")

    def test_params_slug_basic_l1(self):
        self.assertEqual(sb.params_slug("l1", 0.005, 0.5, True), "l1_p0p005")

    def test_params_slug_elastic_adds_l1_ratio(self):
        slug = sb.params_slug("elastic", 1.0, 0.3, True)
        self.assertEqual(slug, "elastic_p1_l0p3")

    def test_params_slug_l1_ratio_ignored_for_non_elastic(self):
        # l1_ratio must not affect the slug for a non-elastic method.
        a = sb.params_slug("l1", 0.5, 0.1, True)
        b = sb.params_slug("l1", 0.5, 0.9, True)
        self.assertEqual(a, b)

    def test_params_slug_nostd_suffix(self):
        self.assertEqual(sb.params_slug("l1", 0.005, 0.5, False), "l1_p0p005_nostd")
        self.assertEqual(sb.params_slug("l1", 0.005, 0.5, True), "l1_p0p005")

    def test_params_slug_is_deterministic_for_equal_values(self):
        self.assertEqual(sb.params_slug("l1", 0.005, 0.5, True),
                         sb.params_slug("l1", 5e-3, 0.5, True))


class BetasPathAndSkipMarkerTests(unittest.TestCase):
    def test_betas_path_shape(self):
        cfg = _minimal_cfg(method="l1", penalty=0.005)
        res_p = sb.cache_path(cfg, "TARGET", "T1_only")
        betas_p = sb.betas_path(cfg, "TARGET", "T1_only")
        self.assertEqual(betas_p.parent, res_p.parent)
        self.assertEqual(betas_p.name, "TARGET__T1_only.betas.parquet")

    def test_skip_marker_shares_params_subdir_with_cache_path(self):
        cfg = _minimal_cfg(method="l1", penalty=0.005)
        res_p = sb.cache_path(cfg, "TARGET", "T1_only")
        skip_p = sb._skip_marker(cfg, "TARGET", "T1_only")
        self.assertEqual(skip_p.parent, res_p.parent)
        self.assertEqual(skip_p.suffix, ".skip")

    def test_overrides_resolve_to_a_different_subdir(self):
        cfg = _minimal_cfg(method="l1", penalty=0.005)
        default_p = sb.cache_path(cfg, "TARGET", "T1_only")
        override_p = sb.cache_path(cfg, "TARGET", "T1_only", method="ridge", penalty=1.0)
        self.assertNotEqual(default_p.parent, override_p.parent)


class LoadResTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cfg = _minimal_cfg(cache_root=self.tmp)

    def test_missing_file_returns_none(self):
        self.assertIsNone(sb.load_res(self.cfg, "NOPE", "T1_only"))

    def test_round_trips_a_written_parquet(self):
        df = pd.DataFrame({"factor": ["TF1", "TF2"], "beta": [0.5, -1.5]})
        p = sb.cache_path(self.cfg, "TARGET", "T1_only")
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p)
        out = sb.load_res(self.cfg, "TARGET", "T1_only")
        pd.testing.assert_frame_equal(out, df)

    def test_load_betas_missing_returns_none(self):
        self.assertIsNone(sb.load_betas(self.cfg, "NOPE", "T1_only"))

    def test_load_betas_round_trips(self):
        df = pd.DataFrame({"TF1": [0.1, 0.2], "TF2": [-0.3, -0.4]})
        p = sb.betas_path(self.cfg, "TARGET", "T1_only")
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p)
        out = sb.load_betas(self.cfg, "TARGET", "T1_only")
        pd.testing.assert_frame_equal(out, df)


class ComputeRunTests(unittest.TestCase):
    def setUp(self):
        self.adata = _make_store_adata(5)
        self.cfg = _minimal_cfg(method="OLS", n_sub=3)

    def test_returns_expected_columns(self):
        spec = {"annot_col": "cell_type", "annot_value": "T1", "onehot_col": None,
                "subset": None, "label": "t"}
        res, betas = sb.compute_run(self.adata, "TARGET", ["A", "B"], spec, self.cfg, raw=False)
        self.assertFalse(res.empty)
        for col in ("gene", "factor", "beta", "r", "r2", "model_r2", "n_cells",
                    "min_subsample_beta", "max_subsample_beta", "avg_subsample_beta",
                    "meansq_subsample_beta", "msd_subsample_beta"):
            self.assertIn(col, res.columns)

    def test_returns_tuple_with_raw_betas_shape(self):
        """`betas` is the raw `n_sub x n_selected_factors` subsample-beta frame (the `sub`
        `subsample_gene_betas(..., return_r=True)` builds), distinct from the ranked/
        percentiled `res` table."""
        spec = {"annot_col": "cell_type", "annot_value": "T1", "onehot_col": None,
                "subset": None, "label": "t"}
        res, betas = sb.compute_run(self.adata, "TARGET", ["A", "B"], spec, self.cfg, raw=False)
        self.assertIsInstance(betas, pd.DataFrame)
        self.assertEqual(betas.shape[0], self.cfg.n_sub)
        self.assertEqual(betas.shape[1], len(res))     # one column per selected factor
        self.assertEqual(set(betas.columns), set(res["factor"]))

    def test_subset_spec_selects_fewer_cells(self):
        t1_idx = np.where(self.adata.obs["cell_type"] == "T1")[0]
        self.assertGreater(len(t1_idx), 4, "fixture must have >4 T1 cells for this test")
        half = len(t1_idx) // 2
        batch = np.array(["y"] * N, dtype=object)
        batch[t1_idx[:half]] = "x"
        self.adata.obs["batch"] = batch

        spec_full = {"annot_col": "cell_type", "annot_value": "T1", "onehot_col": None,
                     "subset": None, "label": "full"}
        spec_sub = {"annot_col": "cell_type", "annot_value": "T1", "onehot_col": None,
                    "subset": ("batch", "x"), "label": "sub"}

        res_full, _ = sb.compute_run(self.adata, "TARGET", ["A", "B"], spec_full, self.cfg)
        res_sub, _ = sb.compute_run(self.adata, "TARGET", ["A", "B"], spec_sub, self.cfg)

        self.assertEqual(int(res_full["n_cells"].iloc[0]), len(t1_idx))
        self.assertEqual(int(res_sub["n_cells"].iloc[0]), half)
        self.assertLess(res_sub["n_cells"].iloc[0], res_full["n_cells"].iloc[0])

    def test_raw_true_fits_the_raw_gene(self):
        spec = {"annot_col": "cell_type", "annot_value": "T1", "onehot_col": None,
                "subset": None, "label": "t"}
        res, betas = sb.compute_run(self.adata, "B", [], spec, self.cfg, raw=True)
        self.assertFalse(res.empty)
        self.assertEqual(set(res["gene"]), {"B"})
        self.assertFalse(betas.empty)


class ComputeDatasetShortCircuitTests(unittest.TestCase):
    """The resume contract: a dataset with a permanently-missing set (or a failing combo)
    must still SHORT-CIRCUIT on the second call -- i.e. not reload the adata / re-diffuse."""

    def test_short_circuits_despite_missing_set(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(7)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)

        cfg = _minimal_cfg(name="sc", kind="cancer", adata_path=adata_path, cache_root=tmp,
                           t_cell_types=["T1"],                 # single T type -> one spec
                           target_signatures=["PRESENT", "MISSING"], neg_controls=[],
                           cancer_factors=[], vessel={}, method="OLS", n_sub=3)
        library = {"PRESENT": ["A", "B", "C"]}                  # MISSING absent from MSigDB

        reads = {"n": 0}
        real_read = sb.sc.read_h5ad

        def counting_read(path, *a, **k):
            reads["n"] += 1
            return real_read(path, *a, **k)

        with mock.patch.object(sb.sh, "load_msigdb", return_value=library), \
             mock.patch.object(sb.sc, "read_h5ad", side_effect=counting_read):
            sb.compute_dataset(cfg)
            self.assertEqual(reads["n"], 1)                      # loaded once
            self.assertIsNotNone(sb.load_res(cfg, "PRESENT", "T1_only"))
            self.assertTrue(sb._skip_marker(cfg, "MISSING", "T1_only").exists())

            # Both the result parquet AND its raw-betas sidecar were written, under the
            # same settings subdir; load_betas round-trips what compute_run returned.
            res_path = sb.cache_path(cfg, "PRESENT", "T1_only")
            betas_path = sb.betas_path(cfg, "PRESENT", "T1_only")
            self.assertTrue(res_path.exists())
            self.assertTrue(betas_path.exists())
            self.assertEqual(betas_path.parent, res_path.parent)
            betas_df = sb.load_betas(cfg, "PRESENT", "T1_only")
            self.assertIsNotNone(betas_df)
            res_df = sb.load_res(cfg, "PRESENT", "T1_only")
            self.assertEqual(set(betas_df.columns), set(res_df["factor"]))
            self.assertEqual(len(betas_df), cfg.n_sub)

            sb.compute_dataset(cfg)                              # second call
            self.assertEqual(reads["n"], 1)                      # short-circuited: no reload

    def test_overwrite_then_fail_clears_stale_cache(self):
        """overwrite=True on a now-FAILING combo must remove the prior success's res+betas
        (not leave them next to a .skip marker, or a later run serves stale data)."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(11)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        cfg = _minimal_cfg(name="sf", kind="cancer", adata_path=adata_path, cache_root=tmp,
                           t_cell_types=["T1"], target_signatures=["PRESENT"], neg_controls=[],
                           cancer_factors=[], vessel={}, method="OLS", n_sub=3)
        lib = {"PRESENT": ["A", "B", "C"]}

        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg)
        self.assertIsNotNone(sb.load_res(cfg, "PRESENT", "T1_only"))
        self.assertIsNotNone(sb.load_betas(cfg, "PRESENT", "T1_only"))

        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib), \
             mock.patch.object(sb, "compute_run", side_effect=RuntimeError("boom")):
            sb.compute_dataset(cfg, overwrite=True)
        # stale res + betas gone; only the skip marker remains
        self.assertIsNone(sb.load_res(cfg, "PRESENT", "T1_only"))
        self.assertIsNone(sb.load_betas(cfg, "PRESENT", "T1_only"))
        self.assertTrue(sb._skip_marker(cfg, "PRESENT", "T1_only").exists())

        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg)                              # plain rerun short-circuits
        self.assertIsNone(sb.load_res(cfg, "PRESENT", "T1_only"))   # NOT resurrected


class ComputeDatasetTargetsSubsetTests(unittest.TestCase):
    """`compute_dataset(cfg, targets=...)` restricts the compute loop to a subset of
    `all_targets(cfg)` -- the mechanism behind fanning one dataset across concurrent jobs.
    Disjoint slices must (a) each compute only their own targets and (b) together reproduce
    exactly the full-run cache."""

    def _setup(self, seed):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(seed)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        cfg = _minimal_cfg(name="sub", kind="cancer", adata_path=adata_path, cache_root=tmp,
                           t_cell_types=["T1"],                    # single T type -> one spec
                           target_signatures=["S1", "S2", "S3"], neg_controls=[],
                           cancer_factors=[], vessel={}, method="OLS", n_sub=3)
        library = {"S1": ["A", "B", "C"], "S2": ["A", "B", "D"], "S3": ["B", "C", "D"]}
        return cfg, library

    def test_targets_restricts_compute_to_the_subset(self):
        cfg, library = self._setup(21)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_dataset(cfg, targets=["S2"])
        # Only S2 computed; S1/S3 left entirely uncomputed (no res, no skip marker).
        self.assertIsNotNone(sb.load_res(cfg, "S2", "T1_only"))
        for other in ("S1", "S3"):
            self.assertIsNone(sb.load_res(cfg, other, "T1_only"))
            self.assertFalse(sb._skip_marker(cfg, other, "T1_only").exists())
        # Membership is still written in FULL (every job needs the complete sidecar).
        import json
        membership = json.load(open(os.path.join(cfg.cache_dir, "_membership.json")))
        self.assertEqual({"S1", "S2", "S3"}, set(membership))

    def test_unknown_target_raises(self):
        cfg, library = self._setup(22)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            with self.assertRaises(ValueError):
                sb.compute_dataset(cfg, targets=["S2", "NOPE"])

    def test_duplicate_and_unordered_targets_dedupe(self):
        cfg, library = self._setup(24)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            # reversed order + a duplicate -> deduped, both computed, no error
            sb.compute_dataset(cfg, targets=["S2", "S1", "S2"])
        self.assertIsNotNone(sb.load_res(cfg, "S1", "T1_only"))
        self.assertIsNotNone(sb.load_res(cfg, "S2", "T1_only"))
        self.assertIsNone(sb.load_res(cfg, "S3", "T1_only"))

    def test_neg_control_target_in_slice(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(25)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        cfg = _minimal_cfg(name="nc", kind="cancer", adata_path=adata_path, cache_root=tmp,
                           t_cell_types=["T1"], target_signatures=["S1"],
                           neg_controls=["NC"], cancer_factors=[], vessel={},
                           method="OLS", n_sub=3)
        library = {"S1": ["A", "B", "C"], "NC": ["B", "C", "D"]}
        # A neg_control is a valid target name (via all_targets) and must be selectable.
        self.assertIn("NC", sb.all_targets(cfg))
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_dataset(cfg, targets=["NC"])
        self.assertIsNotNone(sb.load_res(cfg, "NC", "T1_only"))
        self.assertIsNone(sb.load_res(cfg, "S1", "T1_only"))

    def test_empty_targets_is_a_noop_without_loading_adata(self):
        cfg, library = self._setup(26)
        reads = {"n": 0}
        real_read = sb.sc.read_h5ad

        def counting_read(path, *a, **k):
            reads["n"] += 1
            return real_read(path, *a, **k)

        with mock.patch.object(sb.sh, "load_msigdb", return_value=library), \
             mock.patch.object(sb.sc, "read_h5ad", side_effect=counting_read):
            sb.compute_dataset(cfg, targets=[])          # empty selection
        self.assertEqual(reads["n"], 0)                   # returned before any adata load
        for name in ("S1", "S2", "S3"):
            self.assertIsNone(sb.load_res(cfg, name, "T1_only"))
        self.assertFalse(os.path.exists(os.path.join(cfg.cache_dir, "_membership.json")))

    def test_collision_guard_runs_over_full_list_not_just_slice(self):
        # Two target names that _slug to the SAME cache filename but sit in DIFFERENT slices.
        # The guard must still raise, or two fan-out jobs would overwrite each other's file.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(27)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        cfg = _minimal_cfg(name="col", kind="cancer", adata_path=adata_path, cache_root=tmp,
                           t_cell_types=["T1"], target_signatures=["A-B", "A_B"],  # both -> 'A_B'
                           neg_controls=[], cancer_factors=[], vessel={},
                           method="OLS", n_sub=3)
        # Select only ONE of the colliding pair; the guard over the full list still fires.
        with self.assertRaises(ValueError):
            sb.compute_dataset(cfg, targets=["A-B"])

    def test_disjoint_slices_reproduce_full_run(self):
        # Full run into one cache dir.
        cfg_full, library = self._setup(23)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_dataset(cfg_full)

        # Two disjoint slices into a SEPARATE cache dir (same adata/library/seed).
        cfg_a, lib_a = self._setup(23)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib_a):
            sb.compute_dataset(cfg_a, targets=["S1"])
            sb.compute_dataset(cfg_a, targets=["S2", "S3"])

        # Same set of result files, and each (target) result is numerically identical.
        for name in ("S1", "S2", "S3"):
            full = sb.load_res(cfg_full, name, "T1_only")
            split = sb.load_res(cfg_a, name, "T1_only")
            self.assertIsNotNone(split, f"{name} missing from the split run")
            pd.testing.assert_frame_equal(full, split)


class ComputeDatasetLabelsSubsetTests(unittest.TestCase):
    """`compute_dataset(cfg, labels=...)` restricts the compute loop to a subset of the
    run-spec labels -- the mechanism behind fanning a single-target / many-cell-type dataset
    across concurrent jobs by cell type. Disjoint label slices must each compute only their own
    specs and together reproduce exactly the full-run cache."""

    def _setup(self, seed):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(seed)                  # cell types T1, T2, other
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        cfg = _minimal_cfg(name="lab", kind="cancer", adata_path=adata_path, cache_root=tmp,
                           t_cell_types=["T1", "T2"],    # -> all_pooled, all_pooled_cov, T1_only, T2_only
                           target_signatures=["S1"], neg_controls=[],
                           cancer_factors=[], vessel={}, method="OLS", n_sub=3)
        library = {"S1": ["A", "B", "C"]}
        return cfg, library

    def test_labels_restricts_compute_to_the_subset(self):
        cfg, library = self._setup(31)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_dataset(cfg, labels=["T1_only"])
        self.assertIsNotNone(sb.load_res(cfg, "S1", "T1_only"))
        for other in ("T2_only", "all_pooled", "all_pooled_cov_cell_type"):
            self.assertIsNone(sb.load_res(cfg, "S1", other))
            self.assertFalse(sb._skip_marker(cfg, "S1", other).exists())
        # Membership is still written in full (every job needs the complete sidecar).
        import json
        self.assertTrue(os.path.exists(os.path.join(cfg.cache_dir, "_membership.json")))

    def test_unknown_label_raises(self):
        cfg, library = self._setup(32)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            with self.assertRaises(ValueError):
                sb.compute_dataset(cfg, labels=["T1_only", "NOPE_only"])

    def test_duplicate_and_unordered_labels_dedupe(self):
        cfg, library = self._setup(33)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_dataset(cfg, labels=["T2_only", "T1_only", "T2_only"])
        self.assertIsNotNone(sb.load_res(cfg, "S1", "T1_only"))
        self.assertIsNotNone(sb.load_res(cfg, "S1", "T2_only"))
        self.assertIsNone(sb.load_res(cfg, "S1", "all_pooled"))

    def test_empty_labels_is_a_noop_without_loading_adata(self):
        cfg, library = self._setup(34)
        reads = {"n": 0}
        real_read = sb.sc.read_h5ad

        def counting_read(path, *a, **k):
            reads["n"] += 1
            return real_read(path, *a, **k)

        with mock.patch.object(sb.sh, "load_msigdb", return_value=library), \
             mock.patch.object(sb.sc, "read_h5ad", side_effect=counting_read):
            sb.compute_dataset(cfg, labels=[])
        self.assertEqual(reads["n"], 0)
        self.assertFalse(os.path.exists(os.path.join(cfg.cache_dir, "_membership.json")))

    def test_disjoint_label_slices_reproduce_full_run(self):
        cfg_full, library = self._setup(35)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_dataset(cfg_full)

        cfg_s, lib_s = self._setup(35)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib_s):
            sb.compute_dataset(cfg_s, labels=["all_pooled", "all_pooled_cov_cell_type"])
            sb.compute_dataset(cfg_s, labels=["T1_only", "T2_only"])

        for label in ("all_pooled", "all_pooled_cov_cell_type", "T1_only", "T2_only"):
            full = sb.load_res(cfg_full, "S1", label)
            split = sb.load_res(cfg_s, "S1", label)
            self.assertIsNotNone(split, f"{label} missing from the split run")
            pd.testing.assert_frame_equal(full, split)


class ManualSetTests(unittest.TestCase):
    """A manual (non-MSigDB) target set is resolved from its literal gene list, computed
    (not treated as missing), and appears in membership with the factor-split report."""

    def test_manual_set_is_a_target_and_computed(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(9)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)

        cfg = _minimal_cfg(name="man", kind="cancer", adata_path=adata_path, cache_root=tmp,
                           t_cell_types=["T1"], target_signatures=["PRESENT"], neg_controls=[],
                           cancer_factors=[], vessel={}, method="OLS", n_sub=3,
                           manual_sets={"MAN_NEG": ["A", "B"]})   # literal genes, in var
        self.assertIn("MAN_NEG", sb.all_targets(cfg))

        with mock.patch.object(sb.sh, "load_msigdb", return_value={"PRESENT": ["A", "B", "C"]}):
            sb.compute_dataset(cfg)

        import json
        membership = json.load(open(os.path.join(cfg.cache_dir, "_membership.json")))
        self.assertIn("MAN_NEG", membership)
        self.assertEqual(set(membership["MAN_NEG"]["present"]), {"A", "B"})
        self.assertIn("factor_removed", membership["MAN_NEG"])     # treated as a target
        # computed (not skipped as "missing from MSigDB")
        self.assertIsNotNone(sb.load_res(cfg, "MAN_NEG", "T1_only"))
        self.assertFalse(sb._skip_marker(cfg, "MAN_NEG", "T1_only").exists())


class SweepMethodSlugAndPathTests(unittest.TestCase):
    def test_sweep_method_slug_basic(self):
        self.assertEqual(sb.sweep_method_slug("l1", 0.5, True), "l1")
        self.assertEqual(sb.sweep_method_slug("ridge", 0.5, True), "ridge")

    def test_sweep_method_slug_elastic_adds_l1_ratio(self):
        self.assertEqual(sb.sweep_method_slug("elastic", 0.3, True), "elastic_l0p3")

    def test_sweep_method_slug_nostd_suffix(self):
        self.assertEqual(sb.sweep_method_slug("l1", 0.5, False), "l1_nostd")

    def test_sweep_method_slug_has_no_penalty_component(self):
        # Unlike params_slug, the penalty never appears in a sweep slug (penalties live
        # inside the cached file, not the path).
        self.assertNotIn("p", sb.sweep_method_slug("l1", 0.5, True))

    def test_sweep_path_under_sweep_method_subdir(self):
        cfg = _minimal_cfg(method="l1")
        p = sb.sweep_path(cfg, "HALLMARK_FOO")
        self.assertEqual(p.parent.parent.name, "sweep")
        self.assertEqual(p.parent.name, sb.sweep_method_slug("l1", cfg.l1_ratio, cfg.standardize))
        self.assertEqual(p.name, "HALLMARK_FOO.parquet")

    def test_sweep_path_method_override(self):
        cfg = _minimal_cfg(method="l1", standardize=True)
        p_l1 = sb.sweep_path(cfg, "T", method="l1")
        p_ridge = sb.sweep_path(cfg, "T", method="ridge")
        self.assertNotEqual(p_l1.parent, p_ridge.parent)
        self.assertEqual(p_ridge.parent.name, "ridge")


class LoadSweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cfg = _minimal_cfg(cache_root=self.tmp)

    def test_missing_returns_none(self):
        self.assertIsNone(sb.load_sweep(self.cfg, "NOPE"))

    def test_round_trips_a_written_parquet(self):
        # subsample mixes the string 'full' with int ids -- pyarrow can't write that
        # column as-is (see `_encode_sweep_subsample`), so cache writes go through the
        # encode helper; `load_sweep` must hand back the original mixed-type contract.
        df = pd.DataFrame({"subsample": ["full", 0], "penalty": [0.1, 0.1],
                           "factor": ["TF1", "TF1"], "beta": [0.5, 0.4], "n_cells": [10, 10]})
        p = sb.sweep_path(self.cfg, "TARGET", method=self.cfg.method)
        sb._atomic_write(p, df=sb._encode_sweep_subsample(df))
        out = sb.load_sweep(self.cfg, "TARGET", method=self.cfg.method)
        pd.testing.assert_frame_equal(out, df)


class SweepCellTypesTests(unittest.TestCase):
    def test_defaults_to_t_cell_types_for_cancer(self):
        cfg = _minimal_cfg(t_cell_types=["T1", "T2"], sweep_cell_types=[])
        self.assertEqual(sb._sweep_cell_types(cfg), ["T1", "T2"])

    def test_explicit_sweep_cell_types_override(self):
        cfg = _minimal_cfg(t_cell_types=["T1", "T2"], sweep_cell_types=["T1"])
        self.assertEqual(sb._sweep_cell_types(cfg), ["T1"])

    def test_defaults_to_cell_type_for_colon(self):
        cfg = _minimal_cfg(kind="colon", t_cell_types=[], sweep_cell_types=[],
                           annot_col="cell_type", cell_type="T1", target_signatures=["T"])
        self.assertEqual(sb._sweep_cell_types(cfg), ["T1"])


class ComputeSweepDatasetIncrementalTests(unittest.TestCase):
    """The incremental-cache contract: re-running with MORE penalties in the config must
    only compute the NEW ones and leave a UNION of old+new penalties cached -- never
    re-pay (or drop) what was already there."""

    def _cfg(self, tmp, adata_path, penalties):
        return _minimal_cfg(
            name="sweep_test", kind="cancer", adata_path=adata_path, cache_root=tmp,
            t_cell_types=["T1"], target_signatures=["PRESENT"], neg_controls=[],
            cancer_factors=[], vessel={}, method="l1", standardize=True,
            sweep_penalties={"l1": penalties}, sweep_k=2,
        )

    def test_extending_penalties_only_computes_the_new_one(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(13)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        library = {"PRESENT": ["A", "B", "C"]}

        cfg_ab = self._cfg(tmp, adata_path, [0.1, 0.5])
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_sweep_dataset(cfg_ab, "l1")

        cached = sb.load_sweep(cfg_ab, "PRESENT", method="l1")
        self.assertIsNotNone(cached)
        self.assertEqual(set(cached["penalty"].unique()), {0.1, 0.5})
        self.assertEqual(set(cached["subsample"].unique()), {"full", 0, 1})

        # Extend the config to add a third penalty and re-run: only 0.9 should be new,
        # and the resulting cache must hold the UNION {0.1, 0.5, 0.9}.
        cfg_abc = self._cfg(tmp, adata_path, [0.1, 0.5, 0.9])
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library), \
             mock.patch.object(sb.ls, "sweep_subsample_betas",
                               side_effect=sb.ls.sweep_subsample_betas) as spy:
            sb.compute_sweep_dataset(cfg_abc, "l1")
            # exactly one call, asked for exactly the missing penalty.
            self.assertEqual(spy.call_count, 1)
            _, kwargs_or_args = spy.call_args, None
            called_penalties = spy.call_args[0][2]
            self.assertEqual(list(called_penalties), [0.9])

        merged = sb.load_sweep(cfg_abc, "PRESENT", method="l1")
        self.assertEqual(set(merged["penalty"].unique()), {0.1, 0.5, 0.9})
        self.assertEqual(set(merged["subsample"].unique()), {"full", 0, 1})
        # old rows preserved byte-for-byte (not recomputed): same number of (subsample,
        # factor) rows at penalty 0.1 before and after.
        old_01 = cached[cached["penalty"] == 0.1].reset_index(drop=True)
        new_01 = merged[merged["penalty"] == 0.1].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            old_01.sort_values(["subsample", "factor"]).reset_index(drop=True),
            new_01.sort_values(["subsample", "factor"]).reset_index(drop=True))

    def test_second_call_same_penalties_computes_nothing_new(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(17)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        library = {"PRESENT": ["A", "B", "C"]}
        cfg = self._cfg(tmp, adata_path, [0.1, 0.5])

        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_sweep_dataset(cfg, "l1")
            with mock.patch.object(sb.ls, "sweep_subsample_betas") as spy:
                sb.compute_sweep_dataset(cfg, "l1")
                spy.assert_not_called()

    def test_unresolvable_target_is_skipped(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata = _make_store_adata(19)
        adata_path = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(adata_path)
        cfg = _minimal_cfg(
            name="sweep_missing", kind="cancer", adata_path=adata_path, cache_root=tmp,
            t_cell_types=["T1"], target_signatures=["PRESENT", "MISSING"], neg_controls=[],
            cancer_factors=[], vessel={}, method="l1", standardize=True,
            sweep_penalties={"l1": [0.1]}, sweep_k=2,
        )
        library = {"PRESENT": ["A", "B", "C"]}   # MISSING absent from MSigDB
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_sweep_dataset(cfg, "l1")
        self.assertIsNotNone(sb.load_sweep(cfg, "PRESENT", method="l1"))
        self.assertIsNone(sb.load_sweep(cfg, "MISSING", method="l1"))
        # an unresolvable target leaves a .skip marker so the next run short-circuits.
        self.assertTrue(sb._sweep_skip_marker(cfg, "MISSING", method="l1").exists())


class ComputeSweepDatasetResumabilityTests(unittest.TestCase):
    """The SLURM-resumability contract mirrored from `compute_dataset`: a target whose fit
    RAISES must be `.skip`-marked (not abort the run), a fully-cached/skip-marked dataset
    must short-circuit BEFORE reading adata, and `overwrite=True` must clear a stale skip."""

    def _cancer_cfg(self, tmp, adata_path, targets, penalties=(0.1,)):
        return _minimal_cfg(
            name="sweep_resume", kind="cancer", adata_path=adata_path, cache_root=tmp,
            t_cell_types=["T1"], target_signatures=list(targets), neg_controls=[],
            cancer_factors=[], vessel={}, method="l1", standardize=True,
            sweep_penalties={"l1": list(penalties)}, sweep_k=2,
        )

    def _write_adata(self, tmp, seed):
        adata = _make_store_adata(seed)
        p = os.path.join(tmp, "adata.h5ad")
        adata.write_h5ad(p)
        return p

    def test_raising_target_is_skip_marked_and_others_still_computed(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata_path = self._write_adata(tmp, 21)
        cfg = self._cancer_cfg(tmp, adata_path, ["PRESENT", "BOOM"])
        library = {"PRESENT": ["A", "B", "C"], "BOOM": ["A", "B", "C"]}

        real = sb.ls.sweep_subsample_betas

        def fake(ad2, gene, pens, **kw):
            if gene == "BOOM":
                raise ValueError("boom")
            return real(ad2, gene, pens, **kw)

        with mock.patch.object(sb.sh, "load_msigdb", return_value=library), \
             mock.patch.object(sb.ls, "sweep_subsample_betas", side_effect=fake):
            sb.compute_sweep_dataset(cfg, "l1")          # must NOT raise

        self.assertIsNotNone(sb.load_sweep(cfg, "PRESENT", method="l1"))
        self.assertIsNone(sb.load_sweep(cfg, "BOOM", method="l1"))
        self.assertTrue(sb._sweep_skip_marker(cfg, "BOOM", method="l1").exists())

    def test_fully_cached_run_short_circuits_before_reading_adata(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata_path = self._write_adata(tmp, 23)
        cfg = self._cancer_cfg(tmp, adata_path, ["PRESENT"])
        library = {"PRESENT": ["A", "B", "C"]}

        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_sweep_dataset(cfg, "l1")

        # Second run: everything cached -> must not touch adata / MSigDB at all.
        with mock.patch.object(sb.sc, "read_h5ad",
                               side_effect=AssertionError("adata re-read")) as rd, \
             mock.patch.object(sb.sh, "load_msigdb",
                               side_effect=AssertionError("MSigDB re-read")):
            sb.compute_sweep_dataset(cfg, "l1")
            rd.assert_not_called()

    def test_skip_marked_dataset_short_circuits(self):
        # A dataset whose ONLY target is permanently unresolvable must still short-circuit
        # (skip marker counts as 'done') and not re-read adata on the next run.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata_path = self._write_adata(tmp, 24)
        cfg = self._cancer_cfg(tmp, adata_path, ["MISSING"])
        with mock.patch.object(sb.sh, "load_msigdb", return_value={}):
            sb.compute_sweep_dataset(cfg, "l1")
        self.assertTrue(sb._sweep_skip_marker(cfg, "MISSING", method="l1").exists())
        with mock.patch.object(sb.sc, "read_h5ad",
                               side_effect=AssertionError("adata re-read")) as rd:
            sb.compute_sweep_dataset(cfg, "l1")
            rd.assert_not_called()

    def test_overwrite_clears_stale_skip_and_recomputes(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata_path = self._write_adata(tmp, 25)
        cfg = self._cancer_cfg(tmp, adata_path, ["BOOM"])
        library = {"BOOM": ["A", "B", "C"]}
        real = sb.ls.sweep_subsample_betas

        # First run raises -> skip marker written, no cache.
        def boom(ad2, gene, pens, **kw):
            raise ValueError("boom")

        with mock.patch.object(sb.sh, "load_msigdb", return_value=library), \
             mock.patch.object(sb.ls, "sweep_subsample_betas", side_effect=boom):
            sb.compute_sweep_dataset(cfg, "l1")
        self.assertTrue(sb._sweep_skip_marker(cfg, "BOOM", method="l1").exists())

        # overwrite=True with a working fit: skip cleared, cache written.
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library), \
             mock.patch.object(sb.ls, "sweep_subsample_betas", side_effect=real):
            sb.compute_sweep_dataset(cfg, "l1", overwrite=True)
        self.assertFalse(sb._sweep_skip_marker(cfg, "BOOM", method="l1").exists())
        self.assertIsNotNone(sb.load_sweep(cfg, "BOOM", method="l1"))

    def test_shrinking_k_recomputes_fresh(self):
        # Cached with k=2 subsamples; re-running with k=1 (mismatched subsample set) must
        # recompute fresh rather than union a stale {full,0,1} cache into a {full,0} request.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata_path = self._write_adata(tmp, 26)
        library = {"PRESENT": ["A", "B", "C"]}
        cfg2 = self._cancer_cfg(tmp, adata_path, ["PRESENT"])      # sweep_k=2
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_sweep_dataset(cfg2, "l1")
        self.assertEqual(set(sb.load_sweep(cfg2, "PRESENT", method="l1")["subsample"].unique()),
                         {"full", 0, 1})

        cfg1 = self._cancer_cfg(tmp, adata_path, ["PRESENT"])
        cfg1.sweep_k = 1
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_sweep_dataset(cfg1, "l1")
        self.assertEqual(set(sb.load_sweep(cfg1, "PRESENT", method="l1")["subsample"].unique()),
                         {"full", 0})

    def test_colon_single_gene_is_swept(self):
        # The colon raw single gene (not a gene set) must be swept directly, like
        # `compute_run`'s raw branch -- parity with `compute_dataset`'s `all_targets`.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata_path = self._write_adata(tmp, 27)
        cfg = _minimal_cfg(
            name="sweep_colon", kind="colon", adata_path=adata_path, cache_root=tmp,
            cell_type_col="cell_type", annot_col="cell_type", cell_type="T1",
            single_gene="A", t_cell_types=[], target_signatures=["PRESENT"], neg_controls=[],
            cancer_factors=[], vessel={}, method="l1", standardize=True,
            sweep_penalties={"l1": [0.1]}, sweep_k=2,
        )
        library = {"PRESENT": ["B", "C"]}
        with mock.patch.object(sb.sh, "load_msigdb", return_value=library):
            sb.compute_sweep_dataset(cfg, "l1")
        self.assertIsNotNone(sb.load_sweep(cfg, "A", method="l1"))       # raw gene swept
        self.assertIsNotNone(sb.load_sweep(cfg, "PRESENT", method="l1"))


SLC_EXTRA = ["SLC2A1", "SLCO1B1", "SLC2A1P", "CD8A"]


def _make_slc_adata(seed=0):
    """`_make_store_adata` plus extra genes: two true SLC transporters (SLC2A1, SLCO1B1), an
    SLC pseudogene (SLC2A1P) and a non-SLC gene (CD8A), with distinct per-cell expression."""
    base = _make_store_adata(seed)
    rng = np.random.default_rng(seed + 1000)
    extra = (rng.random((N, len(SLC_EXTRA))).astype(np.float32) + 0.5)
    X = np.hstack([base.X, extra])
    a = ad.AnnData(X=X.copy())
    a.var_names = GENES + SLC_EXTRA
    a.obs_names = base.obs_names
    a.layers["normalized_count"] = X.copy()
    a.obsm["spatial"] = base.obsm["spatial"]
    a.obs["cell_type"] = base.obs["cell_type"]
    a.obsm["x_factors"] = base.obsm["x_factors"]
    for k in ("x_factors_cols", "x_factor_map", "x_genes"):
        a.uns[k] = base.uns[k]
    return a


class FactorGroupTests(unittest.TestCase):
    """The SLC factor group: cache_dir routing, cell-autonomous expression factors, the
    compute_dataset branch, and the validation / sweep guards."""

    def _slc_setup(self, seed, **ov):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        adata_path = os.path.join(tmp, "adata.h5ad")
        _make_slc_adata(seed).write_h5ad(adata_path)
        kw = dict(name="fg", kind="cancer", adata_path=adata_path, cache_root=tmp,
                  t_cell_types=["T1"], target_signatures=["S1"], neg_controls=[],
                  cancer_factors=[], vessel={}, method="OLS", n_sub=3)
        kw.update(ov)
        return _minimal_cfg(**kw), {"S1": ["A", "B", "C"]}

    def test_cache_dir_nbhd_unchanged_and_slc_nested(self):
        nb = _minimal_cfg(name="nm", cache_root="/root")
        self.assertEqual("/root/nm", nb.cache_dir)
        self.assertEqual("nbhd", nb.factor_group)
        sl = _minimal_cfg(name="nm", cache_root="/root", factor_group="slc")
        self.assertEqual("/root/nm/fg_slc", sl.cache_dir)
        bo = _minimal_cfg(name="nm", cache_root="/root", factor_group="both")
        self.assertEqual("/root/nm/fg_both", bo.cache_dir)

    def test_slc_regex_selects_only_transporters(self):
        from metab_processing.LinearRegression import signature_helpers as sh
        from metab_processing.LinearRegression.signature_configs import SLC_REGEX
        a = _make_slc_adata(1)
        self.assertEqual(["SLC2A1", "SLCO1B1"], sh.add_slc_factors(a, SLC_REGEX, verbose=False))
        self.assertEqual(["SLC2A1", "SLCO1B1"], list(a.uns["x_custom_cols"]))
        for g in ("SLC2A1P", "CD8A"):
            self.assertNotIn(g, a.uns["x_custom_cols"])

    def test_expression_factors_equal_per_cell_expression(self):
        from metab_processing.LinearRegression import signature_helpers as sh
        from metab_processing.LinearRegression.signature_configs import SLC_REGEX
        a = _make_slc_adata(2)
        sh.add_slc_factors(a, SLC_REGEX, verbose=False)
        cols = list(a.uns["x_custom_cols"])
        want = a[:, cols].layers["normalized_count"]
        np.testing.assert_allclose(np.asarray(a.obsm["x_custom"]), np.asarray(want))

    def test_expression_factors_idempotent_and_skip_missing(self):
        from metab_processing.LinearRegression.build_x import add_expression_factors
        a = _make_slc_adata(3)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            add_expression_factors(a, ["SLC2A1", "NOPE"])
        self.assertTrue(any("NOPE" in str(x.message) for x in w))
        add_expression_factors(a, ["SLC2A1", "SLCO1B1"])
        add_expression_factors(a, ["SLC2A1"])          # re-add: no duplicate column
        self.assertEqual(["SLC2A1", "SLCO1B1"], list(a.uns["x_custom_cols"]))
        self.assertEqual((N, 2), a.obsm["x_custom"].shape)
        add_expression_factors(a, ["NOPE"])            # nothing present: no-op
        self.assertEqual((N, 2), a.obsm["x_custom"].shape)

    def test_no_slc_genes_returns_empty(self):
        from metab_processing.LinearRegression import signature_helpers as sh
        from metab_processing.LinearRegression.signature_configs import SLC_REGEX
        a = _make_store_adata(4)
        self.assertEqual([], sh.add_slc_factors(a, SLC_REGEX, verbose=False))
        self.assertNotIn("x_custom", a.obsm)

    def test_compute_dataset_slc_uses_slc_columns_and_own_cache_dir(self):
        import json
        # Give the config non-empty cancer_factors + vessel so that IF the nbhd gating
        # regressed (add_cancer_factors ran in slc mode), the resulting `{ct}-CF1` /
        # `{ct}-proximity` / VESSEL custom columns would break the exact-equality assertion
        # below -- making this a real gating test, not a vacuous string check.
        cfg_slc, lib = self._slc_setup(5, factor_group="slc",
                                       cancer_factors=["CF1"], vessel={"VESSEL_X": ["A"]})
        lib = {**lib, "CF1": ["A", "B"]}
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg_slc)
        self.assertTrue(cfg_slc.cache_dir.endswith("/fg_slc"))
        res = sb.load_res(cfg_slc, "S1", "T1_only")
        self.assertIsNotNone(res)
        # EXACTLY the SLC columns are custom factors -- no nbhd `{ct}-SET` / proximity leak.
        self.assertEqual({"SLC2A1", "SLCO1B1"},
                         set(res.loc[res["group"] == "custom", "factor"]))
        self.assertEqual([], [f for f in res["factor"] if f.endswith("-proximity")])
        membership = json.load(open(os.path.join(cfg_slc.cache_dir, "_membership.json")))
        self.assertEqual({"present": ["SLC2A1", "SLCO1B1"], "missing": [], "total": 2},
                         membership["_SLC_FACTORS"])
        self.assertIn("S1", membership)
        # Cancer-factor membership is nbhd-only, so CF1/VESSEL_X are absent in slc mode.
        self.assertNotIn("CF1", membership)
        self.assertNotIn("VESSEL_X", membership)

    def test_compute_dataset_both_includes_slc_and_nbhd_factors(self):
        # factor_group='both' builds BOTH custom blocks: the cell-autonomous SLC columns AND
        # the cancer neighborhood {ct}-SET / proximity columns, cached under /fg_both.
        import json
        cfg, lib = self._slc_setup(15, factor_group="both",
                                   cancer_factors=["CF1"], vessel={"VESSEL_X": ["A"]})
        lib = {**lib, "CF1": ["A", "B"]}
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg)
        self.assertTrue(cfg.cache_dir.endswith("/fg_both"))
        res = sb.load_res(cfg, "S1", "T1_only")
        self.assertIsNotNone(res)
        custom = set(res.loc[res["group"] == "custom", "factor"])
        self.assertTrue({"SLC2A1", "SLCO1B1"} <= custom)                  # SLC block present
        self.assertTrue(any(f.endswith("-proximity") for f in res["factor"]))  # nbhd present
        self.assertTrue(any("-CF1" in str(f) for f in res["factor"]))
        membership = json.load(open(os.path.join(cfg.cache_dir, "_membership.json")))
        self.assertIn("_SLC_FACTORS", membership)
        self.assertIn("CF1", membership)                                   # nbhd membership too

    def test_slc_factor_in_target_is_dropped_from_target_not_leaked(self):
        # A target signature that CONTAINS an SLC gene: that gene is the cell's own
        # expression, so leaving it in both the target sum (y) and the SLC design (X) is
        # self-leakage. compute_run drops it from the target (keeps it as a predictor);
        # membership records it in `slc_removed` (parallel to TF `factor_removed`).
        import json
        cfg, _ = self._slc_setup(9, factor_group="slc")
        lib = {"S1": ["A", "B", "SLC2A1"]}        # signature overlaps an SLC transporter
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg)
        membership = json.load(open(os.path.join(cfg.cache_dir, "_membership.json")))
        self.assertIn("SLC2A1", membership["S1"]["present"])      # present in the data
        self.assertEqual(["SLC2A1"], membership["S1"]["slc_removed"])
        res = sb.load_res(cfg, "S1", "T1_only")
        # SLC2A1 is still a PREDICTOR (custom factor), just no longer part of the target.
        self.assertIn("SLC2A1", set(res.loc[res["group"] == "custom", "factor"]))

    def test_expression_factors_permuted_obs_and_sparse_layer(self):
        # A reindex/positional-merge bug would misalign rows: use a permuted obs order and a
        # sparse normalized_count layer, then assert each stored column equals that gene's
        # own per-cell expression.
        from scipy import sparse
        from metab_processing.LinearRegression.build_x import add_expression_factors
        a = _make_slc_adata(8)
        perm = np.random.default_rng(0).permutation(a.n_obs)
        a = a[perm].copy()
        a.layers["normalized_count"] = sparse.csr_matrix(a.layers["normalized_count"])
        add_expression_factors(a, ["SLC2A1", "SLCO1B1"])
        cols = list(a.uns["x_custom_cols"])
        want = a[:, cols].to_df("normalized_count")[cols].to_numpy()
        np.testing.assert_allclose(np.asarray(a.obsm["x_custom"]), want)

    def test_slc_and_nbhd_do_not_collide(self):
        cfg_slc, lib = self._slc_setup(6, factor_group="slc")
        cfg_nb = _minimal_cfg(**{**cfg_slc.__dict__, "factor_group": "nbhd"})
        self.assertNotEqual(cfg_slc.cache_dir, cfg_nb.cache_dir)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg_slc)
            self.assertIsNone(sb.load_res(cfg_nb, "S1", "T1_only"))   # nbhd not satisfied
            sb.compute_dataset(cfg_nb)
        self.assertIsNotNone(sb.load_res(cfg_nb, "S1", "T1_only"))
        self.assertIsNotNone(sb.load_res(cfg_slc, "S1", "T1_only"))
        self.assertEqual(os.path.join(cfg_nb.cache_dir, "fg_slc"), cfg_slc.cache_dir)
        res_nb = sb.load_res(cfg_nb, "S1", "T1_only")
        self.assertFalse({"SLC2A1", "SLCO1B1"} & set(res_nb["factor"]))   # nbhd untouched

    def test_slc_pooled_group_column_still_built(self):
        cfg, lib = self._slc_setup(7, factor_group="slc", t_cell_types=["T1", "T2"])
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg)
        labels = [s["label"] for s in sb.runspecs(cfg)]
        self.assertTrue(any(sb.load_res(cfg, "S1", lb) is not None for lb in labels))
        self.assertTrue(all(sb.load_res(cfg, "S1", lb) is not None for lb in labels))

    def test_sweep_rejects_non_nbhd(self):
        cfg = _minimal_cfg(factor_group="slc", sweep_penalties={"l1": [0.1]}, method="l1")
        with self.assertRaises(NotImplementedError):
            sb.compute_sweep_dataset(cfg, "l1")

    def test_unknown_factor_group_raises(self):
        cfg = _minimal_cfg(factor_group="bogus")
        with self.assertRaises(ValueError):
            sb.compute_dataset(cfg)


def _make_counts_adata(seed=0, with_obs_qc=False):
    """`_make_store_adata` plus a `raw_count` layer (integer counts), so the CPM layer and the
    count covariates can be derived. `with_obs_qc` also sets obs['total_counts'] /
    obs['n_genes_by_counts'] (the preferred, true-depth source)."""
    a = _make_store_adata(seed)
    rng = np.random.default_rng(seed + 500)
    raw = rng.integers(0, 50, size=a.shape).astype(np.float32)
    a.layers["raw_count"] = raw
    if with_obs_qc:
        a.obs["total_counts"] = raw.sum(1).astype(float)
        a.obs["n_genes_by_counts"] = (raw > 0).sum(1).astype(float)
    return a


class CacheDirVariantTests(unittest.TestCase):
    """`cache_dir` routing for the y-transform / covariate variants -- the default stays the
    historical path byte-for-byte; each non-default knob adds its own subdir."""

    def test_default_unchanged(self):
        self.assertEqual("/root/nm", _minimal_cfg(name="nm", cache_root="/root").cache_dir)

    def test_cpm_nests(self):
        c = _minimal_cfg(name="nm", cache_root="/root", y_transform="cpm")
        self.assertEqual("/root/nm/y_cpm", c.cache_dir)

    def test_covariates_sorted_and_joined(self):
        c = _minimal_cfg(name="nm", cache_root="/root",
                         covariates=("n_total_transcripts", "n_total_genes"))
        self.assertEqual("/root/nm/cov_n_total_genes+n_total_transcripts", c.cache_dir)

    def test_slc_cpm_cov_compose_in_order(self):
        c = _minimal_cfg(name="nm", cache_root="/root", factor_group="slc",
                         y_transform="cpm", covariates=("n_total_genes",))
        self.assertEqual("/root/nm/fg_slc/y_cpm__cov_n_total_genes", c.cache_dir)

    def test_exclude_factor_groups_nests_sorted(self):
        c = _minimal_cfg(name="nm", cache_root="/root",
                         exclude_factor_groups=("ltf", "tf"))
        self.assertEqual("/root/nm/excl_ltf+tf", c.cache_dir)
        # default (no exclude_factor_groups) stays the historical path.
        self.assertEqual("/root/nm", _minimal_cfg(name="nm", cache_root="/root").cache_dir)

    def test_exclude_factor_groups_composes_after_covariates(self):
        c = _minimal_cfg(name="nm", cache_root="/root", covariates=("n_total_genes",),
                         exclude_factor_groups=("lr",))
        self.assertEqual("/root/nm/cov_n_total_genes__excl_lr", c.cache_dir)


class EnsureCpmLayerTests(unittest.TestCase):
    def test_cpm_is_log1p_normalize_total_rowsum(self):
        from metab_processing.LinearRegression.build_x import ensure_cpm_layer
        a = _make_counts_adata(1)
        ensure_cpm_layer(a)
        raw = a.layers["raw_count"]
        lib = raw.sum(1, keepdims=True)
        want = np.log1p(raw / lib * 1e6)
        np.testing.assert_allclose(np.asarray(a.layers["log1p_cpm"]), want, rtol=1e-5)

    def test_prefers_obs_total_counts(self):
        from metab_processing.LinearRegression.build_x import ensure_cpm_layer
        a = _make_counts_adata(2, with_obs_qc=True)
        a.obs["total_counts"] = a.obs["total_counts"] * 2.0      # a DISTINCT library size
        ensure_cpm_layer(a)
        raw = np.asarray(a.layers["raw_count"])
        lib = a.obs["total_counts"].to_numpy()[:, None]
        np.testing.assert_allclose(np.asarray(a.layers["log1p_cpm"]),
                                   np.log1p(raw / lib * 1e6), rtol=1e-5)

    def test_sparse_matches_dense(self):
        from scipy import sparse
        from metab_processing.LinearRegression.build_x import ensure_cpm_layer
        dense = _make_counts_adata(3); ensure_cpm_layer(dense)
        sp = _make_counts_adata(3)
        sp.layers["raw_count"] = sparse.csr_matrix(sp.layers["raw_count"])
        ensure_cpm_layer(sp)
        got = sp.layers["log1p_cpm"]
        got = got.toarray() if sparse.issparse(got) else np.asarray(got)
        np.testing.assert_allclose(got, np.asarray(dense.layers["log1p_cpm"]), rtol=1e-5)

    def test_idempotent_and_requires_raw(self):
        from metab_processing.LinearRegression.build_x import ensure_cpm_layer
        a = _make_counts_adata(4); ensure_cpm_layer(a)
        before = np.asarray(a.layers["log1p_cpm"]).copy()
        a.layers["raw_count"] = a.layers["raw_count"] * 0 + 1     # change raw; layer must NOT rebuild
        ensure_cpm_layer(a)
        np.testing.assert_allclose(np.asarray(a.layers["log1p_cpm"]), before)
        b = _make_store_adata(4)                                  # no raw_count layer
        with self.assertRaises(ValueError):
            ensure_cpm_layer(b)

    def test_zero_library_and_nan_total_counts_produce_no_nan(self):
        from metab_processing.LinearRegression.build_x import ensure_cpm_layer
        a = _make_counts_adata(20, with_obs_qc=True)
        raw = np.asarray(a.layers["raw_count"]); raw[0] = 0.0      # an empty cell (lib 0)
        a.layers["raw_count"] = raw
        tc = a.obs["total_counts"].to_numpy().astype(float)
        tc[0] = 0.0; tc[1] = np.nan                               # zero + NaN library sizes
        a.obs["total_counts"] = tc
        ensure_cpm_layer(a)
        cpm = np.asarray(a.layers["log1p_cpm"])
        self.assertFalse(np.isnan(cpm).any())                    # guard neutralizes 0 / NaN depth
        np.testing.assert_allclose(cpm[0], 0.0)                  # empty cell stays all-zero


class AddCountCovariatesTests(unittest.TestCase):
    def test_values_from_raw_when_no_obs(self):
        from metab_processing.LinearRegression.build_x import add_count_covariates
        a = _make_counts_adata(5)
        added = add_count_covariates(a, ("n_total_genes", "n_total_transcripts"))
        self.assertEqual(["n_total_genes", "n_total_transcripts"], added)
        cols = list(a.uns["x_custom_cols"])
        x = np.asarray(a.obsm["x_custom"])
        raw = np.asarray(a.layers["raw_count"])
        np.testing.assert_allclose(x[:, cols.index("n_total_transcripts")], raw.sum(1))
        np.testing.assert_allclose(x[:, cols.index("n_total_genes")], (raw > 0).sum(1))

    def test_prefers_obs_qc_columns(self):
        from metab_processing.LinearRegression.build_x import add_count_covariates
        a = _make_counts_adata(6, with_obs_qc=True)
        a.obs["total_counts"] = a.obs["total_counts"] + 7.0      # make obs != raw row-sum
        a.obs["n_genes_by_counts"] = a.obs["n_genes_by_counts"] + 3.0
        add_count_covariates(a, ("n_total_genes", "n_total_transcripts"))
        cols = list(a.uns["x_custom_cols"]); x = np.asarray(a.obsm["x_custom"])
        np.testing.assert_allclose(x[:, cols.index("n_total_transcripts")],
                                   a.obs["total_counts"].to_numpy())
        np.testing.assert_allclose(x[:, cols.index("n_total_genes")],
                                   a.obs["n_genes_by_counts"].to_numpy())

    def test_idempotent_empty_and_unknown(self):
        from metab_processing.LinearRegression.build_x import add_count_covariates
        a = _make_counts_adata(7)
        add_count_covariates(a, ("n_total_genes",))
        add_count_covariates(a, ("n_total_genes",))              # re-add: no duplicate
        self.assertEqual(["n_total_genes"], list(a.uns["x_custom_cols"]))
        self.assertEqual([], add_count_covariates(a, ()))        # empty -> no-op
        with self.assertRaises(ValueError):
            add_count_covariates(a, ("bogus",))

    def test_sparse_raw_matches_dense(self):
        from scipy import sparse
        from metab_processing.LinearRegression.build_x import add_count_covariates
        dense = _make_counts_adata(21)
        sp = _make_counts_adata(21)
        sp.layers["raw_count"] = sparse.csr_matrix(sp.layers["raw_count"])
        add_count_covariates(dense, ("n_total_genes", "n_total_transcripts"))
        add_count_covariates(sp, ("n_total_genes", "n_total_transcripts"))
        np.testing.assert_allclose(np.asarray(sp.obsm["x_custom"]),
                                   np.asarray(dense.obsm["x_custom"]))

    def test_covariate_enters_both_fitters_standardized(self):
        from metab_processing.LinearRegression import least_squares as ls
        from metab_processing.LinearRegression.build_x import add_count_covariates
        a = _make_counts_adata(22)
        add_count_covariates(a, ("n_total_genes",))              # a raw-scale (large) count column
        df = ls.fit_gene_betas(a, genes=["A"], metabolites=[], custom="all",
                               annot_col="cell_type", annot_value="T1", standardize=True)
        row = df[df["factor"] == "n_total_genes"]
        self.assertEqual("custom", row["group"].iloc[0])         # tagged custom, z-scored with the rest
        self.assertTrue(np.isfinite(row["beta"].iloc[0]))        # not blown up by raw scale
        sub = ls.subsample_gene_betas(a, "A", factors=None, n_subsamples=3, metabolites=[],
                                      custom="all", annot_col="cell_type", annot_value="T1",
                                      standardize=True)
        self.assertIn("n_total_genes", list(sub.columns))


class AddGeneSignatureScoreLayerTests(unittest.TestCase):
    def test_score_uses_named_layer(self):
        from metab_processing.LinearRegression import signature_helpers as sh
        from metab_processing.LinearRegression.build_x import ensure_cpm_layer, LAYER
        a = _make_counts_adata(8); ensure_cpm_layer(a)
        genes = ["C", "D"]      # neither is a factor column -> no overlap removal
        ad2 = sh.add_gene_signature(a, "SIG", positive=genes, keep_when_overlap="factor",
                                    score_layer="log1p_cpm")
        y = ad2[:, "SIG"].to_df(LAYER)["SIG"].to_numpy()         # fitters read LAYER
        want = a[:, genes].to_df("log1p_cpm")[genes].sum(1).to_numpy()
        np.testing.assert_allclose(y, want, rtol=1e-5)

    def test_default_layer_unchanged_and_missing_raises(self):
        from metab_processing.LinearRegression import signature_helpers as sh
        from metab_processing.LinearRegression.build_x import LAYER
        a = _make_counts_adata(9)
        ad2 = sh.add_gene_signature(a, "SIG", positive=["C", "D"], keep_when_overlap="factor")
        want = a[:, ["C", "D"]].to_df(LAYER)[["C", "D"]].sum(1).to_numpy()
        np.testing.assert_allclose(ad2[:, "SIG"].to_df(LAYER)["SIG"].to_numpy(), want, rtol=1e-5)
        with self.assertRaises(ValueError):
            sh.add_gene_signature(a, "SIG2", positive=["A"], score_layer="nope")


class ComputeDatasetVariantTests(unittest.TestCase):
    """End-to-end wiring of y_transform / covariates through `compute_dataset`."""

    def _setup(self, seed, with_obs_qc=False, **ov):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        p = os.path.join(tmp, "adata.h5ad")
        _make_counts_adata(seed, with_obs_qc=with_obs_qc).write_h5ad(p)
        kw = dict(name="cv", kind="cancer", adata_path=p, cache_root=tmp,
                  t_cell_types=["T1"], target_signatures=["S1"], neg_controls=[],
                  cancer_factors=[], vessel={}, method="OLS", n_sub=3)
        kw.update(ov)
        return _minimal_cfg(**kw), {"S1": ["A", "B", "C"]}

    def test_cpm_changes_y_and_caches_separately(self):
        cfg_n, lib = self._setup(10)
        cfg_c = _minimal_cfg(**{**cfg_n.__dict__, "y_transform": "cpm"})
        self.assertTrue(cfg_c.cache_dir.endswith("/y_cpm"))
        self.assertNotEqual(cfg_n.cache_dir, cfg_c.cache_dir)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg_n)
            sb.compute_dataset(cfg_c)
        rn = sb.load_res(cfg_n, "S1", "T1_only")
        rc = sb.load_res(cfg_c, "S1", "T1_only")
        self.assertIsNotNone(rn); self.assertIsNotNone(rc)
        # X is identical (same factor universe) -- only y changed ...
        self.assertEqual(set(rn["factor"]), set(rc["factor"]))
        # ... so the CPM target y gives DIFFERENT betas (the wiring really changed y).
        merged = rn.merge(rc, on="factor", suffixes=("_n", "_c"))
        self.assertFalse(np.allclose(merged["beta_n"], merged["beta_c"]))

    def test_covariates_become_predictors_and_logged(self):
        import json
        cfg, lib = self._setup(11, covariates=("n_total_genes",))
        self.assertTrue(cfg.cache_dir.endswith("/cov_n_total_genes"))
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg)
        res = sb.load_res(cfg, "S1", "T1_only")
        self.assertIn("n_total_genes", set(res.loc[res["group"] == "custom", "factor"]))
        membership = json.load(open(os.path.join(cfg.cache_dir, "_membership.json")))
        self.assertEqual(["n_total_genes"], membership["_COVARIATES"]["present"])

    def test_default_run_has_no_cpm_layer_or_covariates(self):
        import json
        cfg, lib = self._setup(12)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg)
        membership = json.load(open(os.path.join(cfg.cache_dir, "_membership.json")))
        self.assertNotIn("_COVARIATES", membership)
        res = sb.load_res(cfg, "S1", "T1_only")
        self.assertEqual([], [f for f in res["factor"] if "n_total" in str(f)])

    def test_cpm_with_raw_single_gene_rejected(self):
        # A colon raw single-gene target has no pseudo-gene for the CPM score to replace.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        p = os.path.join(tmp, "adata.h5ad")
        a = _make_counts_adata(13)
        a.obs["cond"] = "UC"; a.obs["pat"] = "p1"; a.obs["smp"] = "s1"
        a.write_h5ad(p)
        cfg = _minimal_cfg(name="cl", kind="colon", adata_path=p, cache_root=tmp,
                           annot_col="cell_type", cell_type="T1", single_gene="A",
                           condition_col="cond", patient_col="pat", sample_col="smp",
                           target_signatures=["S1"], t_cell_types=[], y_transform="cpm")
        with mock.patch.object(sb.sh, "load_msigdb", return_value={"S1": ["A", "B"]}):
            with self.assertRaises(NotImplementedError):
                sb.compute_dataset(cfg)

    def test_sweep_rejects_cpm_and_covariates(self):
        cfg_c = _minimal_cfg(sweep_penalties={"l1": [0.1]}, method="l1", y_transform="cpm")
        cfg_v = _minimal_cfg(sweep_penalties={"l1": [0.1]}, method="l1",
                             covariates=("n_total_genes",))
        cfg_e = _minimal_cfg(sweep_penalties={"l1": [0.1]}, method="l1",
                             exclude_factor_groups=("tf",))
        for cfg in (cfg_c, cfg_v, cfg_e):
            with self.assertRaises(NotImplementedError):
                sb.compute_sweep_dataset(cfg, "l1")

    def test_unknown_y_transform_and_covariate_raise(self):
        cfg_y, lib = self._setup(14, y_transform="bogus")
        cfg_c, _ = self._setup(15, covariates=("nope",))
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            with self.assertRaises(ValueError):
                sb.compute_dataset(cfg_y)
            with self.assertRaises(ValueError):
                sb.compute_dataset(cfg_c)

    def test_unknown_exclude_factor_group_raises(self):
        cfg, lib = self._setup(16, exclude_factor_groups=("bogus",))
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            with self.assertRaises(ValueError):
                sb.compute_dataset(cfg)

    def test_exclude_factor_groups_removes_tf_columns_end_to_end(self):
        """`_make_store_adata`'s x_factor_map entries (TF1/B/TF2) are all tf-group (bare
        names, no separator). exclude_factor_groups=('tf',) must make them disappear from
        the computed result's factor rows entirely, while an unrelated custom-block
        covariate (a different group) is unaffected -- and the two configs cache
        separately."""
        cfg_n, lib = self._setup(17, covariates=("n_total_transcripts",))
        cfg_e = _minimal_cfg(**{**cfg_n.__dict__, "exclude_factor_groups": ("tf",)})
        self.assertTrue(cfg_e.cache_dir.endswith("excl_tf"))
        self.assertNotEqual(cfg_n.cache_dir, cfg_e.cache_dir)
        with mock.patch.object(sb.sh, "load_msigdb", return_value=lib):
            sb.compute_dataset(cfg_n)
            sb.compute_dataset(cfg_e)
        rn = sb.load_res(cfg_n, "S1", "T1_only")
        re = sb.load_res(cfg_e, "S1", "T1_only")
        self.assertIsNotNone(rn); self.assertIsNotNone(re)
        self.assertTrue({"TF1", "TF2", "B"} & set(rn["factor"]))
        self.assertFalse({"TF1", "TF2", "B"} & set(re["factor"]))
        self.assertIn("n_total_transcripts", set(re["factor"]))   # custom block untouched


if __name__ == "__main__":
    unittest.main()
