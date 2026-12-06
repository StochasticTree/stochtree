import numpy as np
import pandas as pd
import pytest

from stochtree import (
    BCFModel,
    Dataset,
    Forest,
    ForestContainer,
    compute_forest_leaf_indices,
    compute_forest_max_leaf_index,
)


class TestKernel:
    def test_forest(self):
        # Create dataset
        X = np.array([
            [1.5, 8.7, 1.2],
            [2.7, 3.4, 5.4],
            [3.6, 1.2, 9.3],
            [4.4, 5.4, 10.4],
            [5.3, 9.3, 3.6],
            [6.1, 10.4, 4.4],
        ])
        n, p = X.shape
        num_trees = 2
        output_dim = 1
        forest_dataset = Dataset()
        forest_dataset.add_covariates(X)
        forest_samples = ForestContainer(num_trees, output_dim, True, False)

        # Initialize a forest with constant root predictions
        forest_samples.add_sample(0.0)

        # Split the root of the first tree in the ensemble at X[,1] > 4.0
        forest_samples.add_numeric_split(0, 0, 0, 0, 4.0, -5.0, 5.0)

        # Check that regular and "raw" predictions are the same (since the leaf is constant)
        computed = compute_forest_leaf_indices(forest_samples, X)
        max_leaf_index = compute_forest_max_leaf_index(forest_samples)
        expected = np.array([
            [0],
            [0],
            [0],
            [1],
            [1],
            [1],
            [2],
            [2],
            [2],
            [2],
            [2],
            [2],
        ])

        # Assertion
        np.testing.assert_almost_equal(computed, expected)
        assert max_leaf_index == [2]

        # Split the left leaf of the first tree in the ensemble at X[,2] > 4.0
        forest_samples.add_numeric_split(0, 0, 1, 1, 4.0, -7.5, -2.5)

        # Check that regular and "raw" predictions are the same (since the leaf is constant)
        computed = compute_forest_leaf_indices(forest_samples, X)
        max_leaf_index = compute_forest_max_leaf_index(forest_samples)
        expected = np.array([
            [2],
            [1],
            [1],
            [0],
            [0],
            [0],
            [3],
            [3],
            [3],
            [3],
            [3],
            [3],
        ])

        # Assertion
        np.testing.assert_almost_equal(computed, expected)
        assert max_leaf_index == [3]

    def test_bcf_internal_propensity_leaf_indices(self):
        rng = np.random.default_rng(12345)
        n = 40
        X_num = rng.uniform(0.0, 1.0, size=(n, 3))
        Z = (X_num[:, 0] + rng.normal(0.0, 0.2, size=n) > 0.5).astype(float)
        y = 2.0 * X_num[:, 0] + 1.5 * Z + rng.normal(0.0, 0.2, size=n)

        # 1. Numeric matrix covariates with internal propensity model
        bcf_num = BCFModel()
        bcf_num.sample(
            X_train=X_num,
            Z_train=Z,
            y_train=y,
            num_gfr=2,
            num_burnin=0,
            num_mcmc=2,
            prognostic_forest_params={"num_trees": 5},
            treatment_effect_forest_params={"num_trees": 4},
            general_params={"random_seed": 99},
        )
        pi_hat_num = bcf_num.bart_propensity_model.predict(
            X=X_num, terms="y_hat", type="mean"
        )
        for ftype, n_trees in (("prognostic", 5), ("treatment", 4)):
            idx_auto = compute_forest_leaf_indices(bcf_num, X_num, forest_type=ftype)
            idx_explicit = compute_forest_leaf_indices(
                bcf_num, X_num, forest_type=ftype, propensity=pi_hat_num
            )
            assert idx_auto.shape == (n * n_trees, 2)
            np.testing.assert_array_equal(idx_auto, idx_explicit)

        # 2. DataFrame covariates with categorical column and internal propensity model
        X_df = pd.DataFrame(
            {
                "x0": X_num[:, 0],
                "x1": X_num[:, 1],
                "grp": pd.Categorical(np.where(X_num[:, 2] > 0.5, "high", "low")),
            }
        )
        bcf_df = BCFModel()
        bcf_df.sample(
            X_train=X_df,
            Z_train=Z,
            y_train=y,
            num_gfr=2,
            num_burnin=0,
            num_mcmc=2,
            prognostic_forest_params={"num_trees": 5},
            treatment_effect_forest_params={"num_trees": 4},
            general_params={"random_seed": 99},
        )
        X_df_proc = bcf_df._covariate_preprocessor.transform(X_df)
        pi_hat_df = bcf_df.bart_propensity_model.predict(
            X=X_df_proc, terms="y_hat", type="mean"
        )
        idx_df_auto = compute_forest_leaf_indices(
            bcf_df, X_df, forest_type="prognostic"
        )
        idx_df_explicit = compute_forest_leaf_indices(
            bcf_df, X_df, forest_type="prognostic", propensity=pi_hat_df
        )
        assert idx_df_auto.shape == (n * 5, 2)
        np.testing.assert_array_equal(idx_df_auto, idx_df_explicit)

        with pytest.raises(ValueError, match="forest_type"):
            compute_forest_leaf_indices(bcf_df, X_df, forest_type="invalid")
