import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from stochtree import (
    BARTModel,
    Dataset,
    Forest,
    ForestModelConfig,
    ForestSampler,
    GlobalModelConfig,
    GlobalVarianceModel,
    LeafVarianceModel,
    OutcomeModel,
    Residual,
    RNG,
)


class TestBART:
    def test_bart_constant_leaf_homoskedastic(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        X = rng.uniform(0, 1, (n, p_X))

        # Define the outcome mean function
        def outcome_mean(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 2.5, 7.5),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = outcome_mean(X) + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        y_train = y[train_inds]
        # y_test = y[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
        )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        bart_model_2 = BARTModel()
        bart_model_2.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
        )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)

        # Assertions
        bart_preds_combined = bart_model_3.predict(X=X_train)
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )
        np.testing.assert_allclose(
            bart_model_3.global_var_samples[0:num_mcmc], bart_model.global_var_samples
        )
        np.testing.assert_allclose(
            bart_model_3.global_var_samples[num_mcmc : (2 * num_mcmc)],
            bart_model_2.global_var_samples,
        )

    def test_bart_univariate_leaf_regression_homoskedastic(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        p_W = 1
        X = rng.uniform(0, 1, (n, p_X))
        W = rng.uniform(0, 1, (n, p_W))

        # Define the outcome mean function
        def outcome_mean(X, W):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5 * W[:, 0],
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5 * W[:, 0],
                    np.where(
                        (X[:, 0] >= 0.5) & (X[:, 0] < 0.75),
                        2.5 * W[:, 0],
                        7.5 * W[:, 0],
                    ),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = outcome_mean(X, W) + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        basis_train = W[train_inds, :]
        basis_test = W[test_inds, :]
        y_train = y[train_inds]
        # y_test = y[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            leaf_basis_train=basis_train,
            X_test=X_test,
            leaf_basis_test=basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
        )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        bart_model_2 = BARTModel()
        bart_model_2.sample(
            X_train=X_train,
            y_train=y_train,
            leaf_basis_train=basis_train,
            X_test=X_test,
            leaf_basis_test=basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
        )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)

        # Assertions
        bart_preds_combined = bart_model_3.predict(
            X=X_train, leaf_basis=basis_train
        )
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )
        np.testing.assert_allclose(
            bart_model_3.global_var_samples[0:num_mcmc], bart_model.global_var_samples
        )
        np.testing.assert_allclose(
            bart_model_3.global_var_samples[num_mcmc : (2 * num_mcmc)],
            bart_model_2.global_var_samples,
        )

    def test_bart_multivariate_leaf_regression_homoskedastic(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        p_W = 5
        X = rng.uniform(0, 1, (n, p_X))
        W = rng.uniform(0, 1, (n, p_W))

        # Define the outcome mean function
        def outcome_mean(X, W):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5 * W[:, 0],
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5 * W[:, 0],
                    np.where(
                        (X[:, 0] >= 0.5) & (X[:, 0] < 0.75),
                        2.5 * W[:, 0],
                        7.5 * W[:, 0],
                    ),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = outcome_mean(X, W) + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        basis_train = W[train_inds, :]
        basis_test = W[test_inds, :]
        y_train = y[train_inds]
        # y_test = y[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        with pytest.warns(UserWarning):
            bart_model = BARTModel()
            bart_model.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
            )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        with pytest.warns(UserWarning):
            bart_model_2 = BARTModel()
            bart_model_2.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
            )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)

        # Assertions
        bart_preds_combined = bart_model_3.predict(
            X=X_train, leaf_basis=basis_train
        )
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )
        np.testing.assert_allclose(
            bart_model_3.global_var_samples[0:num_mcmc], bart_model.global_var_samples
        )
        np.testing.assert_allclose(
            bart_model_3.global_var_samples[num_mcmc : (2 * num_mcmc)],
            bart_model_2.global_var_samples,
        )

    def test_bart_constant_leaf_heteroskedastic(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        X = rng.uniform(0, 1, (n, p_X))

        # Define the outcome mean function
        def outcome_mean(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 2.5, 7.5),
                ),
            )

        # Define the conditional standard deviation function
        def conditional_stddev(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                0.25,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    0.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 1, 2),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = outcome_mean(X) + epsilon * conditional_stddev(X)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        with pytest.warns(UserWarning):
            bart_model = BARTModel()
            general_params = {"sample_sigma2_global": True}
            variance_forest_params = {"num_trees": 50}
            bart_model.sample(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
            )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        with pytest.warns(UserWarning):
            bart_model_2 = BARTModel()
            bart_model_2.sample(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
            )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)

        # Assertions
        bart_preds_combined = bart_model_3.predict(X=X_train)
        y_hat_train_combined, sigma2_x_train_combined = (
            bart_preds_combined["y_hat"],
            bart_preds_combined["variance_forest_predictions"],
        )
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        assert sigma2_x_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )
        np.testing.assert_allclose(
            sigma2_x_train_combined[:, 0:num_mcmc], bart_model.sigma2_x_train
        )
        np.testing.assert_allclose(
            sigma2_x_train_combined[:, num_mcmc : (2 * num_mcmc)],
            bart_model_2.sigma2_x_train,
        )

    def test_bart_univariate_leaf_regression_heteroskedastic(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        p_W = 1
        X = rng.uniform(0, 1, (n, p_X))
        W = rng.uniform(0, 1, (n, p_W))

        # Define the outcome mean function
        def outcome_mean(X, W):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5 * W[:, 0],
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5 * W[:, 0],
                    np.where(
                        (X[:, 0] >= 0.5) & (X[:, 0] < 0.75),
                        2.5 * W[:, 0],
                        7.5 * W[:, 0],
                    ),
                ),
            )

        # Define the conditional standard deviation function
        def conditional_stddev(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                0.25,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    0.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 1, 2),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = outcome_mean(X, W) + epsilon * conditional_stddev(X)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        basis_train = W[train_inds, :]
        basis_test = W[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        with pytest.warns(UserWarning):
            bart_model = BARTModel()
            general_params = {"sample_sigma2_global": True}
            variance_forest_params = {"num_trees": 50}
            bart_model.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        with pytest.warns(UserWarning):
            bart_model_2 = BARTModel()
            bart_model_2.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)

        # Assertions
        bart_preds_combined = bart_model_3.predict(
            X=X_train, leaf_basis=basis_train
        )
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )

    def test_bart_multivariate_leaf_regression_heteroskedastic(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        p_W = 5
        X = rng.uniform(0, 1, (n, p_X))
        W = rng.uniform(0, 1, (n, p_W))

        # Define the outcome mean function
        def outcome_mean(X, W):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5 * W[:, 0],
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5 * W[:, 0],
                    np.where(
                        (X[:, 0] >= 0.5) & (X[:, 0] < 0.75),
                        2.5 * W[:, 0],
                        7.5 * W[:, 0],
                    ),
                ),
            )

        # Define the conditional standard deviation function
        def conditional_stddev(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                0.25,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    0.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 1, 2),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = outcome_mean(X, W) + epsilon * conditional_stddev(X)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        basis_train = W[train_inds, :]
        basis_test = W[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        with pytest.warns(UserWarning):
            bart_model = BARTModel()
            general_params = {"sample_sigma2_global": True}
            variance_forest_params = {"num_trees": 50}
            bart_model.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        with pytest.warns(UserWarning):
            bart_model_2 = BARTModel()
            bart_model_2.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)

        # Assertions
        bart_preds_combined = bart_model_3.predict(
            X=X_train, leaf_basis=basis_train
        )
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )

    def test_bart_constant_leaf_heteroskedastic_rfx(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        X = rng.uniform(0, 1, (n, p_X))

        # Generate RFX group labels and basis term
        num_rfx_basis = 1
        num_rfx_groups = 4
        group_labels = rng.choice(num_rfx_groups, size=n)
        rfx_basis = np.empty((n, num_rfx_basis))
        rfx_basis[:, 0] = 1.0
        if num_rfx_basis > 1:
            rfx_basis[:, 1:] = rng.uniform(-1, 1, (n, num_rfx_basis - 1))

        # Define the outcome mean function
        def outcome_mean(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 2.5, 7.5),
                ),
            )

        # Define the conditional standard deviation function
        def conditional_stddev(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                0.25,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    0.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 1, 2),
                ),
            )

        # Define the group rfx function
        def rfx_term(group_labels, basis):
            return np.where(
                group_labels == 0,
                0,
                np.where(group_labels == 1, 4, np.where(group_labels == 2, 8, 12)),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = (
            outcome_mean(X)
            + rfx_term(group_labels, rfx_basis)
            + epsilon * conditional_stddev(X)
        )

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        group_labels_train = group_labels[train_inds]
        group_labels_test = group_labels[test_inds]
        rfx_basis_train = rfx_basis[train_inds, :]
        rfx_basis_test = rfx_basis[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        with pytest.warns(UserWarning):
            bart_model = BARTModel()
            general_params = {"sample_sigma2_global": True}
            variance_forest_params = {"num_trees": 50}
            bart_model.sample(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                rfx_group_ids_train=group_labels_train,
                rfx_basis_train=rfx_basis_train,
                rfx_group_ids_test=group_labels_test,
                rfx_basis_test=rfx_basis_test,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
            )
        rfx_preds_train = bart_model.rfx_container.predict(
            group_labels_train, rfx_basis_train
        )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        with pytest.warns(UserWarning):
            bart_model_2 = BARTModel()
            bart_model_2.sample(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                rfx_group_ids_train=group_labels_train,
                rfx_basis_train=rfx_basis_train,
                rfx_group_ids_test=group_labels_test,
                rfx_basis_test=rfx_basis_test,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
            )
        rfx_preds_train_2 = bart_model_2.rfx_container.predict(
            group_labels_train, rfx_basis_train
        )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)
        rfx_preds_train_3 = bart_model_3.rfx_container.predict(
            group_labels_train, rfx_basis_train
        )

        # Assertions
        bart_preds_combined = bart_model_3.predict(
            X=X_train,
            rfx_group_ids=group_labels_train,
            rfx_basis=rfx_basis_train,
        )
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )
        np.testing.assert_allclose(rfx_preds_train_3[:, 0:num_mcmc], rfx_preds_train)
        np.testing.assert_allclose(
            rfx_preds_train_3[:, num_mcmc : (2 * num_mcmc)], rfx_preds_train_2
        )

    def test_bart_univariate_leaf_regression_heteroskedastic_rfx(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        p_W = 1
        X = rng.uniform(0, 1, (n, p_X))
        W = rng.uniform(0, 1, (n, p_W))

        # Generate RFX group labels and basis term
        num_rfx_basis = 1
        num_rfx_groups = 4
        group_labels = rng.choice(num_rfx_groups, size=n)
        rfx_basis = np.empty((n, num_rfx_basis))
        rfx_basis[:, 0] = 1.0
        if num_rfx_basis > 1:
            rfx_basis[:, 1:] = rng.uniform(-1, 1, (n, num_rfx_basis - 1))

        # Define the outcome mean function
        def outcome_mean(X, W):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5 * W[:, 0],
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5 * W[:, 0],
                    np.where(
                        (X[:, 0] >= 0.5) & (X[:, 0] < 0.75),
                        2.5 * W[:, 0],
                        7.5 * W[:, 0],
                    ),
                ),
            )

        # Define the group rfx function
        def rfx_term(group_labels, basis):
            return np.where(
                group_labels == 0,
                0,
                np.where(group_labels == 1, 4, np.where(group_labels == 2, 8, 12)),
            )

        # Define the conditional standard deviation function
        def conditional_stddev(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                0.25,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    0.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 1, 2),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = (
            outcome_mean(X, W)
            + rfx_term(group_labels, rfx_basis)
            + epsilon * conditional_stddev(X)
        )

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        basis_train = W[train_inds, :]
        basis_test = W[test_inds, :]
        group_labels_train = group_labels[train_inds]
        group_labels_test = group_labels[test_inds]
        rfx_basis_train = rfx_basis[train_inds, :]
        rfx_basis_test = rfx_basis[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        with pytest.warns(UserWarning):
            bart_model = BARTModel()
            general_params = {"sample_sigma2_global": True}
            variance_forest_params = {"num_trees": 50}
            bart_model.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                rfx_group_ids_train=group_labels_train,
                rfx_basis_train=rfx_basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                rfx_group_ids_test=group_labels_test,
                rfx_basis_test=rfx_basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
            )
        rfx_preds_train = bart_model.rfx_container.predict(
            group_labels_train, rfx_basis_train
        )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        with pytest.warns(UserWarning):
            bart_model_2 = BARTModel()
            bart_model_2.sample(
                X_train=X_train,
                y_train=y_train,
                leaf_basis_train=basis_train,
                rfx_group_ids_train=group_labels_train,
                rfx_basis_train=rfx_basis_train,
                X_test=X_test,
                leaf_basis_test=basis_test,
                rfx_group_ids_test=group_labels_test,
                rfx_basis_test=rfx_basis_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params=general_params,
                variance_forest_params=variance_forest_params,
            )
        rfx_preds_train_2 = bart_model_2.rfx_container.predict(
            group_labels_train, rfx_basis_train
        )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)
        rfx_preds_train_3 = bart_model_3.rfx_container.predict(
            group_labels_train, rfx_basis_train
        )

        # Assertions
        bart_preds_combined = bart_model_3.predict(
            X=X_train,
            leaf_basis=basis_train,
            rfx_group_ids=group_labels_train,
            rfx_basis=rfx_basis_train,
        )
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )
        np.testing.assert_allclose(rfx_preds_train_3[:, 0:num_mcmc], rfx_preds_train)
        np.testing.assert_allclose(
            rfx_preds_train_3[:, num_mcmc : (2 * num_mcmc)], rfx_preds_train_2
        )

    def test_bart_rfx_parameters(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        p_W = 1
        X = rng.uniform(0, 1, (n, p_X))
        W = rng.uniform(0, 1, (n, p_W))

        # Generate RFX group labels and basis term
        num_rfx_basis = 2
        num_rfx_groups = 4
        group_labels = rng.choice(num_rfx_groups, size=n)
        rfx_basis = np.empty((n, num_rfx_basis))
        rfx_basis[:, 0] = 1.0
        if num_rfx_basis > 1:
            rfx_basis[:, 1:] = rng.uniform(-1, 1, (n, num_rfx_basis - 1))

        # Define the outcome mean function
        def outcome_mean(X, W):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5 * W[:, 0],
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5 * W[:, 0],
                    np.where(
                        (X[:, 0] >= 0.5) & (X[:, 0] < 0.75),
                        2.5 * W[:, 0],
                        7.5 * W[:, 0],
                    ),
                ),
            )

        # Define the group rfx function
        def rfx_term(group_labels, basis):
            return np.where(
                group_labels == 0, -5 + 1.0 * basis[:, 1], 5 - 1.0 * basis[:, 1]
            )

        # Define the conditional standard deviation function
        def conditional_stddev(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                0.25,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    0.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 1, 2),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = (
            outcome_mean(X, W)
            + rfx_term(group_labels, rfx_basis)
            + epsilon * conditional_stddev(X)
        )

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        basis_train = W[train_inds, :]
        basis_test = W[test_inds, :]
        group_labels_train = group_labels[train_inds]
        group_labels_test = group_labels[test_inds]
        rfx_basis_train = rfx_basis[train_inds, :]
        rfx_basis_test = rfx_basis[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Specify no rfx parameters
        general_params = {}
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            leaf_basis_train=basis_train,
            rfx_group_ids_train=group_labels_train,
            rfx_basis_train=rfx_basis_train,
            X_test=X_test,
            leaf_basis_test=basis_test,
            rfx_group_ids_test=group_labels_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params=general_params,
        )

        # Specify scalar rfx parameters
        rfx_params = {
            "model_spec": "custom",
            "working_parameter_prior_mean": 1.0,
            "group_parameter_prior_mean": 1.0,
            "working_parameter_prior_cov": 1.0,
            "group_parameter_prior_cov": 1.0,
            "variance_prior_shape": 1,
            "variance_prior_scale": 1,
        }
        bart_model_2 = BARTModel()
        bart_model_2.sample(
            X_train=X_train,
            y_train=y_train,
            leaf_basis_train=basis_train,
            rfx_group_ids_train=group_labels_train,
            rfx_basis_train=rfx_basis_train,
            X_test=X_test,
            leaf_basis_test=basis_test,
            rfx_group_ids_test=group_labels_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            random_effects_params=rfx_params,
        )

        # Specify all relevant rfx parameters as vectors
        rfx_params = {
            "model_spec": "custom",
            "working_parameter_prior_mean": np.repeat(1.0, num_rfx_basis),
            "group_parameter_prior_mean": np.repeat(1.0, num_rfx_basis),
            "working_parameter_prior_cov": np.identity(num_rfx_basis),
            "group_parameter_prior_cov": np.identity(num_rfx_basis),
            "variance_prior_shape": 1,
            "variance_prior_scale": 1,
        }
        bart_model_3 = BARTModel()
        bart_model_3.sample(
            X_train=X_train,
            y_train=y_train,
            leaf_basis_train=basis_train,
            rfx_group_ids_train=group_labels_train,
            rfx_basis_train=rfx_basis_train,
            X_test=X_test,
            leaf_basis_test=basis_test,
            rfx_group_ids_test=group_labels_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            random_effects_params=rfx_params,
        )

        # Fit a simpler intercept-only RFX model
        rfx_params = {"model_spec": "intercept_only"}
        bart_model_4 = BARTModel()
        bart_model_4.sample(
            X_train=X_train,
            y_train=y_train,
            leaf_basis_train=basis_train,
            rfx_group_ids_train=group_labels_train,
            X_test=X_test,
            leaf_basis_test=basis_test,
            rfx_group_ids_test=group_labels_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            random_effects_params=rfx_params,
        )
        preds = bart_model_4.predict(
            X=X_test,
            leaf_basis=basis_test,
            rfx_group_ids=group_labels_test,
            type="posterior",
            terms="rfx",
        )
        assert preds.shape == (n_test, num_mcmc)
    
    def test_probit_bart(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 10
        X = rng.uniform(0, 1, (n, p_X))

        # Define the outcome mean function
        def outcome_mean(X):
            return np.where(
                (X[:, 0] >= 0.0) & (X[:, 0] < 0.25),
                -7.5,
                np.where(
                    (X[:, 0] >= 0.25) & (X[:, 0] < 0.5),
                    -2.5,
                    np.where((X[:, 0] >= 0.5) & (X[:, 0] < 0.75), 2.5, 7.5),
                ),
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        z = outcome_mean(X) + epsilon
        y = (z > 0).astype(int)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        y_train = y[train_inds]
        # y_test = y[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BART with test set and propensity score
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params={"outcome_model": OutcomeModel(outcome="binary", link="probit"), 
                            "sample_sigma2_global": False}
        )

        # Assertions
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Run second BART model
        bart_model_2 = BARTModel()
        bart_model_2.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params={"outcome_model": OutcomeModel(outcome="binary", link="probit"), 
                            "sample_sigma2_global": False}
        )

        # Assertions
        assert bart_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model_2.y_hat_test.shape == (n_test, num_mcmc)

        # Combine into a single model
        bart_models_json = [bart_model.to_json(), bart_model_2.to_json()]
        bart_model_3 = BARTModel()
        bart_model_3.from_json_string_list(bart_models_json)

        # Assertions
        bart_preds_combined = bart_model_3.predict(X=X_train)
        y_hat_train_combined = bart_preds_combined["y_hat"]
        assert y_hat_train_combined.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(
            y_hat_train_combined[:, 0:num_mcmc], bart_model.y_hat_train
        )
        np.testing.assert_allclose(
            y_hat_train_combined[:, num_mcmc : (2 * num_mcmc)], bart_model_2.y_hat_train
        )
        np.testing.assert_allclose(
            bart_model_3.leaf_scale_samples[0:num_mcmc], bart_model.leaf_scale_samples
        )
        np.testing.assert_allclose(
            bart_model_3.leaf_scale_samples[num_mcmc : (2 * num_mcmc)],
            bart_model_2.leaf_scale_samples,
        )

    def test_cloglog_binary_bart(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate simulated data
        n = 200
        p = 5
        X = rng.uniform(0, 1, (n, p))
        f_X = 2.0 * (X[:, 0] > 0.5).astype(float) - 1.0
        prob = 1.0 - np.exp(-np.exp(f_X))
        y = rng.binomial(1, prob, n).astype(float)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.2, random_state=random_seed)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 0
        num_burnin = 10
        num_mcmc = 10

        # Fit cloglog binary model (MCMC only)
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params={
                "outcome_model": OutcomeModel(outcome="binary", link="cloglog"),
                "sample_sigma2_global": False,
                "num_chains": 1,
            },
        )

        # Check model outputs
        assert bart_model.y_hat_train is not None
        assert bart_model.y_hat_test is not None
        assert not hasattr(bart_model, 'cloglog_cutpoint_samples') or bart_model.cloglog_cutpoint_samples is None
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

        # Predict from model on linear scale
        preds_linear = bart_model.predict(
            X=X_test, type="posterior", scale="linear", terms="y_hat"
        )
        assert preds_linear.shape == (n_test, num_mcmc)

        # Predict from model on probability scale
        preds_prob = bart_model.predict(
            X=X_test, type="posterior", scale="probability", terms="y_hat"
        )
        assert preds_prob.shape == (n_test, num_mcmc)

        # Predict posterior mean on linear scale
        preds_mean = bart_model.predict(
            X=X_test, type="mean", scale="linear", terms="y_hat"
        )
        assert preds_mean.shape == (n_test,)

        # Predict posterior mean on probability scale
        preds_mean_prob = bart_model.predict(
            X=X_test, type="mean", scale="probability", terms="y_hat"
        )
        assert preds_mean_prob.shape == (n_test,)

        # Predict class labels
        preds_class = bart_model.predict(
            X=X_test, type="posterior", scale="class", terms="y_hat"
        )
        assert preds_class.shape == (n_test, num_mcmc)
        assert np.all((preds_class >= 0) & (preds_class <= 1))

    def test_cloglog_binary_bart_with_gfr(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate simulated data
        n = 200
        p = 5
        X = rng.uniform(0, 1, (n, p))
        f_X = 2.0 * (X[:, 0] > 0.5).astype(float) - 1.0
        prob = 1.0 - np.exp(-np.exp(f_X))
        y = rng.binomial(1, prob, n).astype(float)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.2, random_state=random_seed)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Fit cloglog binary model with GFR warmstart
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params={
                "outcome_model": OutcomeModel(outcome="binary", link="cloglog"),
                "sample_sigma2_global": False,
                "num_chains": 1,
            },
        )

        # Check model outputs
        assert bart_model.y_hat_train is not None
        assert bart_model.y_hat_test is not None
        assert not hasattr(bart_model, 'cloglog_cutpoint_samples') or bart_model.cloglog_cutpoint_samples is None
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)

    def test_cloglog_ordinal_bart(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate simulated ordinal data (3 categories)
        n = 300
        p = 5
        X = rng.uniform(0, 1, (n, p))
        f_X = 2.0 * (X[:, 0] > 0.5).astype(float) - 1.0
        gamma_true = np.array([-1.0, 0.5])
        n_categories = 3

        # Compute ordinal class probabilities
        true_probs = np.zeros((n, n_categories))
        true_probs[:, 0] = 1.0 - np.exp(-np.exp(gamma_true[0] + f_X))
        true_probs[:, 1] = np.exp(-np.exp(gamma_true[0] + f_X)) * (
            1.0 - np.exp(-np.exp(gamma_true[1] + f_X))
        )
        true_probs[:, 2] = 1.0 - true_probs[:, 0] - true_probs[:, 1]

        # Generate ordinal outcomes (1-indexed)
        y = np.array([
            rng.choice(np.arange(1, n_categories + 1), p=true_probs[i, :])
            for i in range(n)
        ]).astype(float)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.2, random_state=random_seed)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 0
        num_burnin = 10
        num_mcmc = 10

        # Fit cloglog ordinal model (MCMC only)
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params={
                "outcome_model": OutcomeModel(outcome="ordinal", link="cloglog"),
                "sample_sigma2_global": False,
                "num_chains": 1,
            },
        )

        # Check model outputs
        assert bart_model.y_hat_train is not None
        assert bart_model.y_hat_test is not None
        assert bart_model.cloglog_cutpoint_samples is not None
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)
        # 3 categories means 2 cutpoint rows
        assert bart_model.cloglog_cutpoint_samples.shape == (2, num_mcmc)
        assert bart_model.cloglog_num_categories == 3

        # Predict from model on linear scale
        preds_linear = bart_model.predict(
            X=X_test, type="posterior", scale="linear", terms="y_hat"
        )
        assert preds_linear.shape == (n_test, num_mcmc)

        # Predict from model on probability scale
        preds_prob = bart_model.predict(
            X=X_test, type="posterior", scale="probability", terms="y_hat"
        )
        assert preds_prob.shape == (n_test, n_categories, num_mcmc)
        # Category probabilities should sum to 1 for each (observation, sample)
        assert np.allclose(preds_prob.sum(axis=1), 1.0)

        # Predict posterior mean on linear scale
        preds_mean = bart_model.predict(
            X=X_test, type="mean", scale="linear", terms="y_hat"
        )
        assert preds_mean.shape == (n_test,)

        # Predict posterior mean on probability scale
        preds_mean_prob = bart_model.predict(
            X=X_test, type="mean", scale="probability", terms="y_hat"
        )
        assert preds_mean_prob.shape == (n_test, n_categories)
        # Category probabilities should sum to 1 for each observation
        assert np.allclose(preds_mean_prob.sum(axis=1), 1.0)

        # Predict class labels
        preds_class = bart_model.predict(
            X=X_test, type="posterior", scale="class", terms="y_hat"
        )
        assert preds_class.shape == (n_test, num_mcmc)
        assert np.all((preds_class >= 1) & (preds_class <= n_categories))

    def test_cloglog_ordinal_bart_with_gfr(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate simulated ordinal data (3 categories)
        n = 300
        p = 5
        X = rng.uniform(0, 1, (n, p))
        f_X = 0.5 * (X[:, 0] > 0.5).astype(float) - 0.25
        gamma_true = np.array([-0.5, 0.5])
        n_categories = 3

        # Compute ordinal class probabilities
        true_probs = np.zeros((n, n_categories))
        true_probs[:, 0] = 1.0 - np.exp(-np.exp(gamma_true[0] + f_X))
        true_probs[:, 1] = np.exp(-np.exp(gamma_true[0] + f_X)) * (
            1.0 - np.exp(-np.exp(gamma_true[1] + f_X))
        )
        true_probs[:, 2] = 1.0 - true_probs[:, 0] - true_probs[:, 1]

        # Generate ordinal outcomes (1-indexed)
        y = np.array([
            rng.choice(np.arange(1, n_categories + 1), p=true_probs[i, :])
            for i in range(n)
        ]).astype(float)

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.2, random_state=random_seed)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        y_train = y[train_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Fit cloglog ordinal model with GFR warmstart
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params={
                "outcome_model": OutcomeModel(outcome="ordinal", link="cloglog"),
                "sample_sigma2_global": False,
                "num_chains": 1,
            },
        )

        # Check model outputs
        assert bart_model.y_hat_train is not None
        assert bart_model.y_hat_test is not None
        assert bart_model.cloglog_cutpoint_samples is not None
        assert bart_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bart_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bart_model.cloglog_cutpoint_samples.shape == (2, num_mcmc)

    def test_categorical_covariates_mean_only(self):
        """A mean-only BART model with categorical (one-hot expanded) covariates
        must sample and predict without error.

        Regression test: the "zero out excluded variable weights" step ran
        outside the include_*_forest guards, so variable_weights_variance was
        never expanded to the processed (one-hot) length for a model without a
        variance forest, and indexing it raised an IndexError.
        """
        rng = np.random.default_rng(0)
        n = 100
        X_num = rng.uniform(0, 1, (n, 3))
        X = pd.DataFrame(X_num, columns=["a", "b", "c"])
        X["cat"] = pd.Categorical(rng.choice(["x", "y", "z"], size=n))
        y = X_num[:, 0] + rng.normal(scale=0.5, size=n)

        model = BARTModel()
        # Mean forest only (no variance forest) is the failing configuration.
        model.sample(X_train=X, y_train=y, num_gfr=0, num_burnin=0, num_mcmc=5)

        preds = model.predict(X)
        assert preds["y_hat"].shape[0] == n


class TestBARTFloat32:
    """Tests that float32 inputs are accepted and produce valid results (GH #389)."""

    def setup_method(self):
        rng = np.random.default_rng(42)
        n, p = 100, 5
        X = rng.uniform(0, 1, (n, p)).astype(np.float32)
        y = (X[:, 0] * 3 + rng.normal(0, 0.5, n)).astype(np.float32)
        idx = np.arange(n)
        train, test = idx[:80], idx[80:]
        self.X_train = X[train]
        self.X_test = X[test]
        self.y_train = y[train]
        self.n_train = 80
        self.n_test = 20
        self.num_mcmc = 10

    def test_bart_float32_runs(self):
        bart_model = BARTModel()
        bart_model.sample(
            X_train=self.X_train,
            y_train=self.y_train,
            X_test=self.X_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
        )
        assert bart_model.y_hat_train.shape == (self.n_train, self.num_mcmc)
        assert bart_model.y_hat_test.shape == (self.n_test, self.num_mcmc)
        preds = bart_model.predict(X=self.X_test)
        assert preds["y_hat"].shape == (self.n_test, self.num_mcmc)

    def test_bart_float32_matches_float64(self):
        """float32 and float64 inputs with the same seed should produce close results."""
        bart32 = BARTModel()
        bart32.sample(
            X_train=self.X_train,
            y_train=self.y_train,
            X_test=self.X_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
            general_params={"random_seed": 1},
        )
        bart64 = BARTModel()
        bart64.sample(
            X_train=self.X_train.astype(np.float64),
            y_train=self.y_train.astype(np.float64),
            X_test=self.X_test.astype(np.float64),
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
            general_params={"random_seed": 1},
        )
        np.testing.assert_allclose(bart32.y_hat_train, bart64.y_hat_train, rtol=1e-5, atol=1e-6)
        pred32 = bart32.predict(X=self.X_test)
        pred64 = bart32.predict(X=self.X_test.astype(np.float64))
        np.testing.assert_allclose(pred32["y_hat"], pred64["y_hat"], rtol=1e-5, atol=1e-6)

    def test_bart_float32_leaf_basis(self):
        rng = np.random.default_rng(7)
        basis_train = rng.uniform(0, 1, (self.n_train, 1)).astype(np.float32)
        basis_test = rng.uniform(0, 1, (self.n_test, 1)).astype(np.float32)
        bart_model = BARTModel()
        bart_model.sample(
            X_train=self.X_train,
            y_train=self.y_train,
            leaf_basis_train=basis_train,
            X_test=self.X_test,
            leaf_basis_test=basis_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
        )
        assert bart_model.y_hat_train.shape == (self.n_train, self.num_mcmc)
        assert bart_model.y_hat_test.shape == (self.n_test, self.num_mcmc)
        preds = bart_model.predict(X=self.X_test, leaf_basis=basis_test)
        assert preds["y_hat"].shape == (self.n_test, self.num_mcmc)

    def test_bart_float32_leaf_basis_matches_float64(self):
        rng = np.random.default_rng(7)
        basis_train = rng.uniform(0, 1, (self.n_train, 1)).astype(np.float32)
        basis_test = rng.uniform(0, 1, (self.n_test, 1)).astype(np.float32)
        common = dict(num_gfr=5, num_burnin=0, num_mcmc=self.num_mcmc, general_params={"random_seed": 1})
        bart32 = BARTModel()
        bart32.sample(X_train=self.X_train, y_train=self.y_train,
                      leaf_basis_train=basis_train, X_test=self.X_test,
                      leaf_basis_test=basis_test, **common)
        bart64 = BARTModel()
        bart64.sample(X_train=self.X_train.astype(np.float64),
                      y_train=self.y_train.astype(np.float64),
                      leaf_basis_train=basis_train.astype(np.float64),
                      X_test=self.X_test.astype(np.float64),
                      leaf_basis_test=basis_test.astype(np.float64), **common)
        np.testing.assert_allclose(bart32.y_hat_train, bart64.y_hat_train, rtol=1e-5, atol=1e-6)
        pred32 = bart32.predict(X=self.X_test, leaf_basis=basis_test)
        pred64 = bart32.predict(X=self.X_test.astype(np.float64), leaf_basis=basis_test.astype(np.float64))
        np.testing.assert_allclose(pred32["y_hat"], pred64["y_hat"], rtol=1e-5, atol=1e-6)

    def test_bart_float32_rfx(self):
        rng = np.random.default_rng(7)
        n_groups = 4
        group_ids_train = rng.integers(0, n_groups, self.n_train)
        group_ids_test = rng.integers(0, n_groups, self.n_test)
        rfx_basis_train = np.ones((self.n_train, 1), dtype=np.float32)
        rfx_basis_test = np.ones((self.n_test, 1), dtype=np.float32)
        bart_model = BARTModel()
        bart_model.sample(
            X_train=self.X_train,
            y_train=self.y_train,
            X_test=self.X_test,
            rfx_group_ids_train=group_ids_train,
            rfx_basis_train=rfx_basis_train,
            rfx_group_ids_test=group_ids_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
        )
        assert bart_model.y_hat_train.shape == (self.n_train, self.num_mcmc)
        assert bart_model.y_hat_test.shape == (self.n_test, self.num_mcmc)
        preds = bart_model.predict(X=self.X_test, rfx_group_ids=group_ids_test, rfx_basis=rfx_basis_test)
        assert preds["y_hat"].shape == (self.n_test, self.num_mcmc)

    def test_bart_float32_rfx_matches_float64(self):
        rng = np.random.default_rng(7)
        n_groups = 4
        group_ids_train = rng.integers(0, n_groups, self.n_train)
        group_ids_test = rng.integers(0, n_groups, self.n_test)
        rfx_basis_train = np.ones((self.n_train, 1), dtype=np.float32)
        rfx_basis_test = np.ones((self.n_test, 1), dtype=np.float32)
        common = dict(rfx_group_ids_train=group_ids_train, rfx_group_ids_test=group_ids_test,
                      num_gfr=5, num_burnin=0, num_mcmc=self.num_mcmc, general_params={"random_seed": 1})
        bart32 = BARTModel()
        bart32.sample(X_train=self.X_train, y_train=self.y_train, X_test=self.X_test,
                      rfx_basis_train=rfx_basis_train, rfx_basis_test=rfx_basis_test, **common)
        bart64 = BARTModel()
        bart64.sample(X_train=self.X_train.astype(np.float64),
                      y_train=self.y_train.astype(np.float64),
                      X_test=self.X_test.astype(np.float64),
                      rfx_basis_train=rfx_basis_train.astype(np.float64),
                      rfx_basis_test=rfx_basis_test.astype(np.float64), **common)
        np.testing.assert_allclose(bart32.y_hat_train, bart64.y_hat_train, rtol=1e-4, atol=1e-6)
        pred32 = bart32.predict(X=self.X_test, rfx_group_ids=group_ids_test, rfx_basis=rfx_basis_test)
        pred64 = bart32.predict(X=self.X_test.astype(np.float64), rfx_group_ids=group_ids_test, rfx_basis=rfx_basis_test.astype(np.float64))
        np.testing.assert_allclose(pred32["y_hat"], pred64["y_hat"], rtol=1e-4, atol=1e-6)


class TestLeafVariancePrior:
    def test_leaf_variance_model_uses_ig_shape_scale(self):
        # 1. Exact draw-by-draw match with GlobalVarianceModel when L == n and sum(leaf^2) == sum(r^2)
        a = 3.0
        b = 1.5
        forest = Forest(3, 1, True)
        forest.set_root_leaves(2.0)
        residual = Residual(np.full(3, 2.0))

        leaf_model = LeafVarianceModel()
        global_model = GlobalVarianceModel()
        rng_leaf = RNG(12345)
        rng_global = RNG(12345)
        draws_leaf = np.array(
            [leaf_model.sample_one_iteration(forest, rng_leaf, a, b) for _ in range(10)]
        )
        draws_global = np.array(
            [
                global_model.sample_one_iteration(residual, rng_global, a, b)
                for _ in range(10)
            ]
        )
        np.testing.assert_array_equal(draws_leaf, draws_global)

        # 2. Exact invariance when trading (a, b) against (0.5 * L, 0.5 * sum(leaf^2)):
        #    (L = 2, leaf = 2.0 -> S = 8.0, a = 3.0, b = 3.5) and
        #    (L = 4, leaf = 1.5 -> S = 9.0, a = 2.0, b = 3.0) both yield IG(4.0, 7.5).
        f1 = Forest(2, 1, True)
        f1.set_root_leaves(2.0)
        f2 = Forest(4, 1, True)
        f2.set_root_leaves(1.5)
        rng1 = RNG(54321)
        rng2 = RNG(54321)
        d1 = np.array(
            [leaf_model.sample_one_iteration(f1, rng1, 3.0, 3.5) for _ in range(10)]
        )
        d2 = np.array(
            [leaf_model.sample_one_iteration(f2, rng2, 2.0, 3.0) for _ in range(10)]
        )
        np.testing.assert_array_equal(d1, d2)

    def test_bart_continuous_default_sigma2_leaf_scale(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(0, 1, (80, 3))
        y = 3.0 * X[:, 0] + rng.normal(0, 1.5, 80)
        num_trees = 20

        m_def_std = BARTModel()
        m_def_std.sample(
            X_train=X,
            y_train=y,
            num_gfr=0,
            num_burnin=5,
            num_mcmc=10,
            general_params={"standardize": True, "random_seed": 7},
            mean_forest_params={"num_trees": num_trees, "sample_sigma2_leaf": True},
        )
        m_exp_std = BARTModel()
        m_exp_std.sample(
            X_train=X,
            y_train=y,
            num_gfr=0,
            num_burnin=5,
            num_mcmc=10,
            general_params={"standardize": True, "random_seed": 7},
            mean_forest_params={
                "num_trees": num_trees,
                "sample_sigma2_leaf": True,
                "sigma2_leaf_scale": 0.5 / num_trees,
            },
        )
        np.testing.assert_array_equal(
            m_def_std.leaf_scale_samples, m_exp_std.leaf_scale_samples
        )

        m_def_unstd = BARTModel()
        m_def_unstd.sample(
            X_train=X,
            y_train=y,
            num_gfr=0,
            num_burnin=5,
            num_mcmc=10,
            general_params={"standardize": False, "random_seed": 7},
            mean_forest_params={"num_trees": num_trees, "sample_sigma2_leaf": True},
        )
        m_exp_unstd = BARTModel()
        m_exp_unstd.sample(
            X_train=X,
            y_train=y,
            num_gfr=0,
            num_burnin=5,
            num_mcmc=10,
            general_params={"standardize": False, "random_seed": 7},
            mean_forest_params={
                "num_trees": num_trees,
                "sample_sigma2_leaf": True,
                "sigma2_leaf_scale": np.var(y) / (2 * num_trees),
            },
        )
        np.testing.assert_array_equal(
            m_def_unstd.leaf_scale_samples, m_exp_unstd.leaf_scale_samples
        )


class TestBARTKeepDropVars:
    def test_keep_drop_vars_and_forest_isolation(self):
        rng = np.random.default_rng(0)
        n = 160
        X = rng.uniform(size=(n, 4))
        df = pd.DataFrame(X, columns=["x0", "x1", "x2", "x3"])
        y = X.sum(axis=1) + (0.1 + X[:, 3]) * rng.standard_normal(n)

        # 1. drop_vars as list vs np.ndarray of indices produce identical splits and exclude dropped var
        m_list = BARTModel()
        m_list.sample(
            X_train=X,
            y_train=y,
            num_gfr=3,
            num_burnin=0,
            num_mcmc=15,
            general_params={"random_seed": 1},
            mean_forest_params={"drop_vars": [0]},
        )
        m_arr = BARTModel()
        m_arr.sample(
            X_train=X,
            y_train=y,
            num_gfr=3,
            num_burnin=0,
            num_mcmc=15,
            general_params={"random_seed": 1},
            mean_forest_params={"drop_vars": np.array([0])},
        )
        counts_list = m_list.forest_container_mean.get_overall_split_counts(4)
        counts_arr = m_arr.forest_container_mean.get_overall_split_counts(4)
        np.testing.assert_array_equal(counts_list, counts_arr)
        np.testing.assert_array_equal(m_list.y_hat_train, m_arr.y_hat_train)
        assert counts_arr[0] == 0
        assert np.all(counts_arr[1:] > 0)

        # 2. keep_vars / drop_vars as list[str] and np.ndarray[str] on DataFrame (mean & variance forests)
        for keep_spec in (["x2", "x3"], np.array(["x2", "x3"])):
            m_df = BARTModel()
            m_df.sample(
                X_train=df,
                y_train=y,
                num_gfr=3,
                num_burnin=0,
                num_mcmc=15,
                general_params={"random_seed": 2},
                mean_forest_params={"keep_vars": keep_spec},
                variance_forest_params={"num_trees": 10, "drop_vars": keep_spec},
            )
            mean_counts = m_df.forest_container_mean.get_overall_split_counts(4)
            var_counts = m_df.forest_container_variance.get_overall_split_counts(4)
            assert mean_counts[0] == 0 and mean_counts[1] == 0
            assert mean_counts[2] > 0 and mean_counts[3] > 0
            assert var_counts[2] == 0 and var_counts[3] == 0
            assert var_counts[0] + var_counts[1] > 0

        # 3. Restricting mean forest does not leak to variance forest or mutate caller variable_weights
        w_caller = np.full(4, 0.25)
        w_expected = w_caller.copy()
        m_iso = BARTModel()
        m_iso.sample(
            X_train=X,
            y_train=y,
            num_gfr=3,
            num_burnin=0,
            num_mcmc=15,
            general_params={"random_seed": 3, "variable_weights": w_caller},
            mean_forest_params={"keep_vars": [0, 1]},
            variance_forest_params={"num_trees": 10},
        )
        np.testing.assert_array_equal(w_caller, w_expected)
        mean_iso = m_iso.forest_container_mean.get_overall_split_counts(4)
        var_iso = m_iso.forest_container_variance.get_overall_split_counts(4)
        assert mean_iso[2] == 0 and mean_iso[3] == 0
        assert var_iso[2] + var_iso[3] > 0

        # 4. Validation errors
        with pytest.raises(ValueError, match="DataFrame"):
            BARTModel().sample(
                X_train=X, y_train=y, num_gfr=0, num_mcmc=2,
                mean_forest_params={"keep_vars": ["x0"]},
            )
        with pytest.raises(ValueError, match="not in X_train"):
            BARTModel().sample(
                X_train=df, y_train=y, num_gfr=0, num_mcmc=2,
                mean_forest_params={"drop_vars": np.array(["missing_col"])},
            )
        with pytest.raises(ValueError):
            BARTModel().sample(
                X_train=X, y_train=y, num_gfr=0, num_mcmc=2,
                mean_forest_params={"keep_vars": [True, False, True, False]},
            )

    def test_gfr_numeric_cutpoints_with_ties(self):
        # 1. Integer covariate 0..9 repeated 20 times (n = 200 > cutpoint_grid_size = 100)
        x_int = np.repeat(np.arange(10, dtype=float), 20)[:, None]
        y_int = np.where(x_int[:, 0] > 4.5, 10.0, 0.0)
        with pytest.warns(UserWarning):
            m_int = BARTModel()
            m_int.sample(
                X_train=x_int,
                y_train=y_int,
                num_gfr=1,
                num_burnin=0,
                num_mcmc=0,
                general_params={
                    "random_seed": 1,
                    "keep_gfr": True,
                    "standardize": False,
                    "sample_sigma2_global": False,
                    "sigma2_init": 0.01,
                },
                mean_forest_params={
                    "num_trees": 1,
                    "max_depth": 1,
                    "sample_sigma2_leaf": False,
                    "sigma2_leaf_init": 25.0,
                },
            )
        assert not m_int.forest_container_mean.is_leaf_node(0, 0, 0)
        assert m_int.forest_container_mean.node_split_threshold(0, 0, 0) == 4.0

        # 2. Duplicated continuous covariate with odd step_size = 3 (n = 300, grid = 100)
        # Each bin spans 2 duplicated pairs (4 rows), so bin 36 ends at unique_vals[73] (~0.4901).
        unique_vals = np.linspace(0.01, 0.99, 150)
        x_dup = np.repeat(unique_vals, 2)[:, None]
        y_dup = np.where(x_dup[:, 0] > 0.493, 10.0, 0.0)
        m_dup = BARTModel()
        m_dup.sample(
            X_train=x_dup,
            y_train=y_dup,
            num_gfr=1,
            num_burnin=0,
            num_mcmc=0,
            general_params={
                "random_seed": 1,
                "keep_gfr": True,
                "standardize": False,
                "sample_sigma2_global": False,
                "sigma2_init": 0.01,
            },
            mean_forest_params={
                "num_trees": 1,
                "max_depth": 1,
                "sample_sigma2_leaf": False,
                "sigma2_leaf_init": 25.0,
            },
        )
        assert not m_dup.forest_container_mean.is_leaf_node(0, 0, 0)
        assert m_dup.forest_container_mean.node_split_threshold(0, 0, 0) == unique_vals[73]

    def test_mcmc_grow_num_threads_includes_all_observations(self):
        # Regression test for #459: n = 201 with num_threads = 2 previously processed two chunks
        # of 100 and skipped row 200 during MCMC grow evaluation, rejecting every grow proposal.
        n = 201
        X = np.zeros((n, 1))
        X[n - 1, 0] = 1.0
        y = 0.1 * np.sin(np.arange(1, n + 1, dtype=float))
        y[n - 1] = 30.0

        models = {}
        for num_threads in (1, 2):
            m = BARTModel()
            m.sample(
                X_train=X,
                y_train=y,
                num_gfr=0,
                num_burnin=20,
                num_mcmc=10,
                general_params={"random_seed": 1, "num_threads": num_threads},
                mean_forest_params={"num_trees": 50, "min_samples_leaf": 1},
            )
            models[num_threads] = m

        assert models[1].forest_container_mean.get_overall_split_counts(1)[0] > 0
        np.testing.assert_array_equal(
            models[2].forest_container_mean.get_overall_split_counts(1),
            models[1].forest_container_mean.get_overall_split_counts(1),
        )
        np.testing.assert_allclose(
            models[2].y_hat_train, models[1].y_hat_train, rtol=0, atol=1e-15
        )
        assert models[2].y_hat_train[n - 1].mean() > 20.0

    def test_variance_forest_rfx_and_weight_preservation(self):
        import warnings

        # 1. Exact scale-invariance identity for #457: with a 1-tree log-linear variance forest,
        # rescaling (sigma2_init -> c * sigma2_init, var_forest_leaf_init -> v0 / c,
        # var_forest_prior_scale -> b_forest / c) scales exp(f_v(x_i)) by exact 1/c while leaving
        # effective observation variance sigma2_init * exp(f_v(x_i)) invariant. Because RFX uses
        # sigma2_init * rfx_var_weight[i], y_hat, sigma2_x, and rfx match to 1e-12 across MCMC
        # steps iff variance-forest weights exp(f_v(x_i)) are propagated into rfx_dataset_train.
        n = 40
        group = np.repeat(np.arange(4, dtype=int), n // 4)
        idx = np.arange(1, n + 1, dtype=float)
        X = np.column_stack([np.sin(idx), np.cos(idx)])
        y = np.array([-3.0, -1.0, 1.0, 3.0])[group] + 0.2 * np.sin(5.0 * idx)
        c_scale = 100.0
        pair_seed = int(np.random.default_rng().integers(1, 1_000_000))

        def _fit_scaled(scale: float) -> BARTModel:
            m = BARTModel()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.sample(
                    X_train=X,
                    y_train=y,
                    rfx_group_ids_train=group,
                    num_gfr=0,
                    num_burnin=0,
                    num_mcmc=5,
                    general_params={
                        "standardize": False,
                        "sigma2_init": scale * 1.5,
                        "random_seed": pair_seed,
                    },
                    mean_forest_params={
                        "num_trees": 5,
                        "min_samples_leaf": 2,
                        "sigma2_leaf_init": 0.2,
                        "sigma2_leaf_scale": 0.2,
                    },
                    variance_forest_params={
                        "num_trees": 1,
                        "min_samples_leaf": 2,
                        "var_forest_leaf_init": 0.8 / scale,
                        "var_forest_prior_shape": 2.5,
                        "var_forest_prior_scale": 1.2 / scale,
                    },
                    random_effects_params={"model_spec": "intercept_only"},
                )
            return m

        m1 = _fit_scaled(1.0)
        mc = _fit_scaled(c_scale)
        np.testing.assert_allclose(mc.sigma2_x_train, m1.sigma2_x_train, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mc.y_hat_train, m1.y_hat_train, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            mc.predict(X=X, rfx_group_ids=group, terms="rfx"),
            m1.predict(X=X, rfx_group_ids=group, terms="rfx"),
            rtol=0,
            atol=1e-12,
        )

        # 2. Low-level prepare_for_sampler with leaf_model=3 preserves existing variance weights
        X_small = np.zeros((3, 1))
        ds = Dataset()
        ds.add_covariates(X_small)
        ds.add_variance_weights(np.array([0.5, 2.0, np.inf]))
        resid = Residual(np.zeros(3))
        f_cfg = ForestModelConfig(
            num_trees=4,
            num_features=1,
            num_observations=3,
            feature_types=np.zeros(1, dtype=int),
            variable_weights=np.ones(1),
            leaf_dimension=1,
            leaf_model_type=3,
        )
        g_cfg = GlobalModelConfig(global_error_variance=1.0)
        sampler = ForestSampler(ds, g_cfg, f_cfg)
        forest = Forest(4, 1, True, True)
        sampler.prepare_for_sampler(ds, resid, forest, 3, np.array([3.0]))
        w_after = ds.get_variance_weights()
        np.testing.assert_allclose(w_after[:2], np.array([1.5, 6.0]), rtol=0, atol=1e-14)
        assert np.isinf(w_after[2])

    def test_previous_model_warmstart_and_leaf_scale_resets(self):
        import warnings

        # 1. #460 + warm-start-node-order: default num_gfr=5, omitted warmstart_sample_num,
        # num_chains > 5, and variance forest warm-start (is_mean_model=False)
        n = 40
        idx = np.arange(1, n + 1, dtype=float)
        X = np.column_stack([np.sin(idx), np.cos(idx), (idx / n)])
        f = 3.0 * X[:, 2] - 1.5
        sd = np.exp(0.8 * X[:, 0] - 1.2)
        y = f + sd * np.sin(11.0 * idx)

        prev = BARTModel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prev.sample(
                X_train=X,
                y_train=y,
                num_gfr=0,
                num_burnin=5,
                num_mcmc=3,
                mean_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )
        js = prev.to_json()

        pair_seed = int(np.random.default_rng().integers(1, 1_000_000))
        fresh = BARTModel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fresh.sample(
                X_train=X,
                y_train=y,
                num_mcmc=3,
                general_params={"random_seed": pair_seed},
                mean_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )

        continued_1 = BARTModel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            continued_1.sample(
                X_train=X,
                y_train=y,
                num_mcmc=3,
                previous_model_json=js,
                general_params={"random_seed": pair_seed, "num_chains": 1},
                mean_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )

        continued = BARTModel()
        with pytest.warns(UserWarning, match="num_gfr will be ignored"):
            continued.sample(
                X_train=X,
                y_train=y,
                num_mcmc=3,
                previous_model_json=js,
                general_params={"random_seed": pair_seed, "num_chains": 6},
                mean_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )
        assert continued.num_gfr == 0
        assert continued.y_hat_train.shape == (n, 18)
        assert not np.array_equal(continued.y_hat_train[:, :3], fresh.y_hat_train)
        # Chain 0 of the 6-chain warm-start matches a standalone 1-chain warm-start identically
        np.testing.assert_allclose(
            continued.y_hat_train[:, :3], continued_1.y_hat_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            continued.sigma2_x_train[:, :3],
            continued_1.sigma2_x_train,
            rtol=0,
            atol=1e-12,
        )

        # 2. leaf-scale-init (#461): 2D sigma2_leaf_init is not mutated, and cold multi-chain
        # runs (num_gfr=0, num_chains > 1) reset sigma2_leaf to sigma2_leaf_init on each chain.
        # Comparing two 2-chain root-only runs with identical sigma2_leaf_init & sigma2_leaf_shape
        # (hence identical RNG consumption) but distinct sigma2_leaf_scale: Chain 0 iter 1 diverges,
        # while Chain 1 iter 0 matches to 1e-12 iff Chain 1 resets sigma2_leaf to sigma2_leaf_init.
        init_arr = np.array([[10.0]])
        chain_seed = int(np.random.default_rng().integers(1, 1_000_000))

        def _fit_cold_chains(b_leaf: float) -> BARTModel:
            m = BARTModel()
            m.sample(
                X_train=np.zeros((20, 1)),
                y_train=np.linspace(-0.5, 0.5, 20),
                num_gfr=0,
                num_burnin=0,
                num_mcmc=2,
                general_params={
                    "standardize": False,
                    "random_seed": chain_seed,
                    "num_chains": 2,
                    "sample_sigma2_global": False,
                    "sigma2_init": 1.0,
                },
                mean_forest_params={
                    "num_trees": 10,
                    "alpha": 0.0,
                    "min_samples_leaf": 5,
                    "sigma2_leaf_shape": 2.0,
                    "sigma2_leaf_scale": b_leaf,
                    "sigma2_leaf_init": init_arr,
                },
            )
            return m

        m_hi = _fit_cold_chains(100.0)
        m_lo = _fit_cold_chains(1e-4)
        assert init_arr[0, 0] == 10.0
        np.testing.assert_allclose(
            m_hi.y_hat_train[:, 0], m_lo.y_hat_train[:, 0], rtol=0, atol=1e-12
        )
        assert not np.allclose(m_hi.y_hat_train[:, 1], m_lo.y_hat_train[:, 1])
        np.testing.assert_allclose(
            m_hi.y_hat_train[:, 2], m_lo.y_hat_train[:, 2], rtol=0, atol=1e-12
        )


class TestBARTCloglog:
    @staticmethod
    def _simulate_cloglog_data(n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        X = rng.uniform(0.0, 1.0, size=(n, 3))
        lam = 1.5 * np.sin(2.0 * np.pi * X[:, 0]) + X[:, 1] - 0.5
        s0 = np.exp(-np.exp(lam))
        p0 = 1.0 - s0
        s1 = np.exp(-np.exp(lam + 0.5))
        p1 = s0 * (1.0 - s1)
        p2 = s0 * s1

        y_bin = (rng.uniform(size=n) > p0).astype(float)
        u_ord = rng.uniform(size=n)
        y_ord = np.where(u_ord < p0, 0.0, np.where(u_ord < p0 + p1, 1.0, 2.0))
        return X, lam, p0, p1, p2, y_bin, y_ord

    def test_cloglog_default_gfr_mcmc_accuracy(self):
        X, _, p0, _, _, y_bin, y_ord = self._simulate_cloglog_data(n=1000, seed=0)

        # Binary cloglog (#445 reproducer)
        m_bin = BARTModel()
        m_bin.sample(
            X_train=X,
            y_train=y_bin,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=20,
            general_params={
                "outcome_model": OutcomeModel(outcome="binary", link="cloglog"),
                "random_seed": 1,
            },
        )
        assert np.all(np.isfinite(m_bin.y_hat_train))
        assert np.max(np.abs(m_bin.y_hat_train)) < 15.0
        prob_bin = m_bin.predict(X=X, type="mean", terms="y_hat", scale="probability")
        assert np.all(np.isfinite(prob_bin))
        rmse_bin = float(np.sqrt(np.mean(((1.0 - prob_bin) - p0) ** 2)))
        assert rmse_bin < 0.16

        # 3-category ordinal cloglog
        m_ord = BARTModel()
        m_ord.sample(
            X_train=X,
            y_train=y_ord,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=20,
            general_params={
                "outcome_model": OutcomeModel(outcome="ordinal", link="cloglog"),
                "random_seed": 1,
            },
        )
        assert np.all(np.isfinite(m_ord.y_hat_train))
        assert np.max(np.abs(m_ord.y_hat_train)) < 15.0
        assert np.all(np.isfinite(m_ord.cloglog_cutpoint_samples))
        prob_ord = m_ord.predict(X=X, type="mean", terms="y_hat", scale="probability")
        assert prob_ord.shape == (1000, 3)
        assert np.all(np.isfinite(prob_ord))
        rmse_ord = float(np.sqrt(np.mean((prob_ord[:, 0] - p0) ** 2)))
        assert rmse_ord < 0.16

    def test_cloglog_chain_resets_and_json_warmstart(self):
        X, _, _, _, _, y_bin, y_ord = self._simulate_cloglog_data(n=80, seed=0)
        rng_seeds = np.random.default_rng()

        # 1. GFR -> MCMC multi-chain reset with keep_gfr=True
        seed_gfr = int(rng_seeds.integers(1, 1_000_000))
        m_gfr_mcmc_1 = BARTModel()
        m_gfr_mcmc_1.sample(
            X_train=X,
            y_train=y_ord,
            num_gfr=3,
            num_burnin=0,
            num_mcmc=4,
            general_params={
                "outcome_model": OutcomeModel(outcome="ordinal", link="cloglog"),
                "keep_gfr": True,
                "num_chains": 1,
                "random_seed": seed_gfr,
            },
            mean_forest_params={"num_trees": 20},
        )
        m_gfr_mcmc = BARTModel()
        m_gfr_mcmc.sample(
            X_train=X,
            y_train=y_ord,
            num_gfr=3,
            num_burnin=0,
            num_mcmc=4,
            general_params={
                "outcome_model": OutcomeModel(outcome="ordinal", link="cloglog"),
                "keep_gfr": True,
                "num_chains": 2,
                "random_seed": seed_gfr,
            },
            mean_forest_params={"num_trees": 20},
        )
        assert m_gfr_mcmc.y_hat_train.shape == (80, 11)
        assert np.all(np.isfinite(m_gfr_mcmc.y_hat_train))
        assert np.all(np.isfinite(m_gfr_mcmc.cloglog_cutpoint_samples))
        np.testing.assert_allclose(
            m_gfr_mcmc.y_hat_train[:, :7], m_gfr_mcmc_1.y_hat_train, rtol=0, atol=1e-12
        )

        # 2. previous_model_json warm-start & JSON prediction round-trip (binary & ordinal)
        for outcome_type, y_curr in (("binary", y_bin), ("ordinal", y_ord)):
            src = BARTModel()
            src.sample(
                X_train=X,
                y_train=y_curr,
                num_gfr=3,
                num_burnin=0,
                num_mcmc=3,
                general_params={
                    "outcome_model": OutcomeModel(outcome=outcome_type, link="cloglog"),
                },
                mean_forest_params={"num_trees": 20},
            )
            src_json = src.to_json()
            reloaded = BARTModel()
            reloaded.from_json(src_json)
            np.testing.assert_allclose(
                src.predict(X=X, type="mean", terms="y_hat", scale="probability"),
                reloaded.predict(X=X, type="mean", terms="y_hat", scale="probability"),
                rtol=1e-12,
                atol=1e-12,
            )

            seed_warm = int(rng_seeds.integers(1, 1_000_000))
            warm_1 = BARTModel()
            with pytest.warns(UserWarning, match="previous_model_warmstart_sample_num"):
                warm_1.sample(
                    X_train=X,
                    y_train=y_curr,
                    num_gfr=0,
                    num_burnin=0,
                    num_mcmc=3,
                    previous_model_json=src_json,
                    general_params={
                        "outcome_model": OutcomeModel(
                            outcome=outcome_type, link="cloglog"
                        ),
                        "num_chains": 1,
                        "random_seed": seed_warm,
                    },
                    mean_forest_params={"num_trees": 20},
                )
            warm = BARTModel()
            with pytest.warns(UserWarning, match="previous_model_warmstart_sample_num"):
                warm.sample(
                    X_train=X,
                    y_train=y_curr,
                    num_gfr=0,
                    num_burnin=0,
                    num_mcmc=3,
                    previous_model_json=src_json,
                    general_params={
                        "outcome_model": OutcomeModel(
                            outcome=outcome_type, link="cloglog"
                        ),
                        "num_chains": 2,
                        "random_seed": seed_warm,
                    },
                    mean_forest_params={"num_trees": 20},
                )
            assert warm.y_hat_train.shape == (80, 6)
            assert np.all(np.isfinite(warm.y_hat_train))
            np.testing.assert_allclose(
                warm.y_hat_train[:, :3], warm_1.y_hat_train, rtol=0, atol=1e-12
            )

        # 3. Multi-chain cold root reset (num_gfr=0)
        seed_cold = int(rng_seeds.integers(1, 1_000_000))
        m_cold_1 = BARTModel()
        m_cold_1.sample(
            X_train=X,
            y_train=y_ord,
            num_gfr=0,
            num_burnin=3,
            num_mcmc=4,
            general_params={
                "outcome_model": OutcomeModel(outcome="ordinal", link="cloglog"),
                "num_chains": 1,
                "random_seed": seed_cold,
            },
            mean_forest_params={"num_trees": 20},
        )
        m_cold = BARTModel()
        m_cold.sample(
            X_train=X,
            y_train=y_ord,
            num_gfr=0,
            num_burnin=3,
            num_mcmc=4,
            general_params={
                "outcome_model": OutcomeModel(outcome="ordinal", link="cloglog"),
                "num_chains": 2,
                "random_seed": seed_cold,
            },
            mean_forest_params={"num_trees": 20},
        )
        assert m_cold.y_hat_train.shape == (80, 8)
        assert np.all(np.isfinite(m_cold.y_hat_train))
        np.testing.assert_allclose(
            m_cold.y_hat_train[:, :4], m_cold_1.y_hat_train, rtol=0, atol=1e-12
        )

    def test_cloglog_validation_and_low_level_prepare(self):
        rng = np.random.default_rng(0)
        n = 30
        X = rng.uniform(size=(n, 3))
        y_bin = np.tile([0.0, 1.0], n // 2)
        groups = np.repeat(np.arange(3, dtype=int), n // 3)

        # Reject random effects with cloglog (including custom rfx spec without rfx_basis_train)
        with pytest.raises(
            ValueError, match="Random effects with a cloglog link are unsupported"
        ):
            BARTModel().sample(
                X_train=X,
                y_train=y_bin,
                rfx_group_ids_train=groups,
                num_gfr=2,
                num_mcmc=2,
                general_params={
                    "outcome_model": OutcomeModel(outcome="binary", link="cloglog")
                },
                random_effects_params={"model_spec": "custom"},
            )

        # Reject num_trees = 0 with cloglog
        with pytest.raises(ValueError, match="Cloglog link requires a mean forest"):
            BARTModel().sample(
                X_train=X,
                y_train=y_bin,
                num_gfr=0,
                num_mcmc=2,
                general_params={
                    "outcome_model": OutcomeModel(outcome="binary", link="cloglog")
                },
                mean_forest_params={"num_trees": 0},
            )

        # Reject single-class outcomes for binary and ordinal cloglog
        y_single = np.zeros(n)
        for outcome_type in ("binary", "ordinal"):
            with pytest.raises(ValueError):
                BARTModel().sample(
                    X_train=X,
                    y_train=y_single,
                    num_gfr=2,
                    num_mcmc=2,
                    general_params={
                        "outcome_model": OutcomeModel(
                            outcome=outcome_type, link="cloglog"
                        )
                    },
                )

        # Low-level prepare_for_sampler with leaf_model=4 preserves integer labels & syncs slot 1
        labels = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
        X_small = rng.uniform(size=(6, 2))
        dataset = Dataset()
        dataset.add_covariates(X_small)
        dataset.add_auxiliary_dimension(6)  # slot 0
        dataset.add_auxiliary_dimension(6)  # slot 1
        residual = Residual(labels)
        f_cfg = ForestModelConfig(
            num_trees=5,
            num_features=2,
            num_observations=6,
            feature_types=np.zeros(2, dtype=int),
            variable_weights=np.full(2, 0.5),
            leaf_dimension=1,
            leaf_model_type=4,
        )
        g_cfg = GlobalModelConfig(global_error_variance=1.0)
        sampler = ForestSampler(dataset, g_cfg, f_cfg)
        forest = Forest(5, 1, True, False)
        sampler.prepare_for_sampler(dataset, residual, forest, 4, np.array([1.5]))

        np.testing.assert_array_equal(np.squeeze(residual.get_residual()), labels)
        np.testing.assert_allclose(
            dataset.get_auxiliary_data_vector(1), np.full(6, 1.5), rtol=0, atol=1e-15
        )

    def test_bart_gfr_preprocessing_and_validation(self):
        import warnings

        rng = np.random.default_rng(461)
        n = 120
        c = rng.integers(0, 12, size=n)
        x = rng.uniform(size=n)
        df_cat = pd.DataFrame({"c": pd.Categorical(c), "x": x})
        y = (c % 4).astype(float) + 2.0 * x + 0.05 * rng.standard_normal(n)

        # 1. Default num_features_subsample uses post-encoding column count (13, not 2)
        m_default = BARTModel()
        m_default.sample(
            X_train=df_cat,
            y_train=y,
            num_gfr=5,
            num_mcmc=0,
            general_params={"random_seed": 7},
            mean_forest_params={"num_trees": 20},
        )
        m_explicit = BARTModel()
        m_explicit.sample(
            X_train=df_cat,
            y_train=y,
            num_gfr=5,
            num_mcmc=0,
            general_params={"random_seed": 7},
            mean_forest_params={"num_trees": 20, "num_features_subsample": 13},
        )
        np.testing.assert_allclose(
            m_default.y_hat_train, m_explicit.y_hat_train, rtol=0, atol=1e-12
        )
        split_counts = m_default.forest_container_mean.get_granular_split_counts(
            m_default.num_covariates
        )
        assert (split_counts > 0).sum(axis=2).max() > 2

        # 2. Dropped unsupported column (DateTime) warns and matches fit without it
        df_date = pd.DataFrame({
            "x": x,
            "date": pd.date_range("2020-01-01", periods=n),
        })
        with pytest.warns(UserWarning, match="DateTime"):
            m_date = BARTModel()
            m_date.sample(
                X_train=df_date,
                y_train=y,
                num_gfr=3,
                num_mcmc=5,
                general_params={"random_seed": 11},
                mean_forest_params={"num_trees": 10},
            )
        m_nodate = BARTModel()
        m_nodate.sample(
            X_train=df_date[["x"]],
            y_train=y,
            num_gfr=3,
            num_mcmc=5,
            general_params={"random_seed": 11},
            mean_forest_params={"num_trees": 10},
        )
        np.testing.assert_allclose(
            m_date.y_hat_train, m_nodate.y_hat_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            m_date.predict(df_date, terms="y_hat", type="mean"),
            m_nodate.predict(df_date[["x"]], terms="y_hat", type="mean"),
            rtol=0,
            atol=1e-12,
        )

        # 3. String (str & object) and 1-level categorical columns + JSON round-trip
        colors = np.array(["blue", "green", "red"])[c % 3]
        df_cat3 = pd.DataFrame({"x": x, "color": pd.Categorical(colors)})
        m_cat3 = BARTModel()
        m_cat3.sample(
            X_train=df_cat3,
            y_train=y,
            num_gfr=3,
            num_mcmc=5,
            general_params={"random_seed": 13},
            mean_forest_params={"num_trees": 10},
        )
        for dtype in ("str", "object"):
            df_s = pd.DataFrame({"x": x, "color": pd.Series(colors, dtype=dtype)})
            m_s = BARTModel()
            m_s.sample(
                X_train=df_s,
                y_train=y,
                num_gfr=3,
                num_mcmc=5,
                general_params={"random_seed": 13},
                mean_forest_params={"num_trees": 10},
            )
            np.testing.assert_allclose(
                m_s.y_hat_train, m_cat3.y_hat_train, rtol=0, atol=1e-12
            )
            m_s_rt = BARTModel()
            m_s_rt.from_json(m_s.to_json())
            np.testing.assert_allclose(
                m_s_rt.predict(df_s, terms="y_hat", type="mean"),
                m_s.predict(df_s, terms="y_hat", type="mean"),
                rtol=0,
                atol=1e-12,
            )
            # Reject NumPy prediction array after string/categorical DataFrame fit
            with pytest.raises(ValueError, match="fit on a dataframe"):
                m_s_rt.predict(np.column_stack([x, c % 3]))

        df_one_lvl = pd.DataFrame({"x": x, "const_cat": pd.Categorical(["only"] * n)})
        m_one_lvl = BARTModel()
        m_one_lvl.sample(
            X_train=df_one_lvl,
            y_train=y,
            num_gfr=3,
            num_mcmc=5,
            general_params={"random_seed": 17},
            mean_forest_params={"num_trees": 10},
        )
        assert np.all(np.isfinite(m_one_lvl.y_hat_train))

        # 4. GFR splits on two-valued non-integer and negative covariates (exact 1-tree cutpoint check)
        for low_val, high_val in ((0.2, 0.7), (-1.6, 0.6)):
            X_two = np.where(np.arange(n) < n // 2, low_val, high_val).reshape(-1, 1)
            y_two = np.where(np.arange(n) < n // 2, -5.0, 5.0)
            m_two = BARTModel()
            m_two.sample(
                X_train=X_two,
                y_train=y_two,
                num_gfr=1,
                num_burnin=0,
                num_mcmc=0,
                general_params={"keep_gfr": True},
                mean_forest_params={
                    "num_trees": 1,
                    "max_depth": 1,
                    "min_samples_leaf": 1,
                },
            )
            assert not m_two.forest_container_mean.is_leaf_node(0, 0, 0)
            assert m_two.forest_container_mean.node_split_threshold(
                0, 0, 0
            ) == pytest.approx(low_val, abs=1e-12)

        # 5. Upfront validation errors (before sampling)
        X_num = np.column_stack([x, (c % 3).astype(float)])
        with pytest.raises(ValueError, match="fit on a dataframe"):
            BARTModel().sample(X_train=df_cat3, y_train=y, X_test=X_num[:10])
        with pytest.raises(ValueError, match="y_train must be a 1-dimensional"):
            BARTModel().sample(X_train=X_num, y_train=np.column_stack([y, y]))
        with pytest.raises(ValueError, match="y_train is constant"):
            BARTModel().sample(X_train=X_num, y_train=np.ones(n))
        with pytest.raises(ValueError, match="positive scalar"):
            BARTModel().sample(
                X_train=X_num,
                y_train=np.ones(n),
                general_params={"standardize": False},
            )

        m_missing_rfx = BARTModel()
        with pytest.raises(ValueError, match="rfx_group_ids_test must be provided"):
            m_missing_rfx.sample(
                X_train=X_num,
                y_train=y,
                X_test=X_num[:10],
                rfx_group_ids_train=c % 3,
                random_effects_params={"model_spec": "intercept_only"},
            )
        assert not m_missing_rfx.is_sampled()

        m_missing_basis = BARTModel()
        with pytest.raises(ValueError, match="leaf_basis_test must be provided"):
            m_missing_basis.sample(
                X_train=X_num,
                y_train=y,
                leaf_basis_train=np.ones((n, 1)),
                X_test=X_num[:10],
            )
        assert not m_missing_basis.is_sampled()



    def test_cloglog_class_label_offset_and_probit_extreme_eta(self):
        import json

        # 1. cloglog-class-label-offset (#461): exact shift invariance between 0-based and 1-based labels
        n = 30
        x0 = np.linspace(0.01, 0.99, n)
        X = np.column_stack([x0, np.sin(2.0 * np.pi * x0)])
        y_ord0 = np.digitize(x0, [1.0 / 3.0, 2.0 / 3.0]).astype(float)  # 0, 1, 2
        y_bin0 = (y_ord0 > 0).astype(float)  # 0, 1
        rng_seeds = np.random.default_rng()

        for outcome_type, y0, expected_0 in (
            ("ordinal", y_ord0, [0, 1, 2]),
            ("binary", y_bin0, [0, 1]),
        ):
            pair_seed = int(rng_seeds.integers(1, 1_000_000))
            ppd_seed = int(rng_seeds.integers(1, 1_000_000))
            m0 = BARTModel()
            m0.sample(
                X_train=X,
                y_train=y0,
                num_gfr=2,
                num_burnin=0,
                num_mcmc=3,
                general_params={
                    "random_seed": pair_seed,
                    "outcome_model": OutcomeModel(outcome=outcome_type, link="cloglog"),
                },
                mean_forest_params={"num_trees": 10},
            )
            m1 = BARTModel()
            m1.sample(
                X_train=X,
                y_train=y0 + 1.0,
                num_gfr=2,
                num_burnin=0,
                num_mcmc=3,
                general_params={
                    "random_seed": pair_seed,
                    "outcome_model": OutcomeModel(outcome=outcome_type, link="cloglog"),
                },
                mean_forest_params={"num_trees": 10},
            )

            # Linear predictors and probabilities match identically; class & PPD labels shift by exact +1
            np.testing.assert_allclose(m1.y_hat_train, m0.y_hat_train, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                m1.predict(X=X, terms="y_hat", scale="probability"),
                m0.predict(X=X, terms="y_hat", scale="probability"),
                rtol=0,
                atol=1e-12,
            )
            classes_0 = m0.predict(X=X, terms="y_hat", scale="class")
            classes_1 = m1.predict(X=X, terms="y_hat", scale="class")
            ppd_0 = m0.sample_posterior_predictive(
                X=X, num_draws_per_sample=2, random_seed=ppd_seed
            )
            ppd_1 = m1.sample_posterior_predictive(
                X=X, num_draws_per_sample=2, random_seed=ppd_seed
            )
            assert set(np.unique(classes_0).tolist()).issubset(set(expected_0))
            np.testing.assert_array_equal(classes_1, classes_0 + 1)
            np.testing.assert_array_equal(ppd_1, ppd_0 + 1)

            for m, classes in ((m0, classes_0), (m1, classes_1)):
                js = m.to_json()
                m_rt = BARTModel()
                m_rt.from_json(js)
                np.testing.assert_array_equal(
                    m_rt.predict(X=X, terms="y_hat", scale="class"), classes
                )
                m_list = BARTModel()
                m_list.from_json_string_list([js])
                np.testing.assert_array_equal(
                    m_list.predict(X=X, terms="y_hat", scale="class"), classes
                )

                raw = json.loads(js)
                del raw["cloglog_min_label"]
                m_legacy = BARTModel()
                m_legacy.from_json(json.dumps(raw))
                assert m_legacy.cloglog_min_label == (
                    1 if outcome_type == "ordinal" else 0
                )

        # 2. Direct unit tests of _sample_probit_latent on moderate and extreme eta
        from scipy.stats import norm
        from stochtree.utils import _sample_probit_latent

        rng_prob = np.random.default_rng(42)
        m_draws = 20000
        for y_val, eta_val, w_val in (
            (1.0, -1.2, None),
            (1.0, 0.8, 2.5),
            (0.0, 1.3, None),
            (0.0, -0.6, 0.5),
        ):
            sigma = 1.0 if w_val is None else 1.0 / np.sqrt(w_val)
            alpha = -eta_val / sigma
            y_arr = np.full(m_draws, y_val)
            eta_arr = np.full(m_draws, eta_val)
            w_arr = None if w_val is None else np.full(m_draws, w_val)
            z_draws = _sample_probit_latent(y_arr, eta_arr, rng_prob, w_arr)
            if y_val == 1.0:
                assert np.all(z_draws > 0.0)
                lam = norm.pdf(alpha) / norm.sf(alpha)
                expected_mean = eta_val + sigma * lam
                expected_var = (sigma**2) * (1.0 + alpha * lam - lam**2)
            else:
                assert np.all(z_draws < 0.0)
                lam = norm.pdf(alpha) / norm.cdf(alpha)
                expected_mean = eta_val - sigma * lam
                expected_var = (sigma**2) * (1.0 - alpha * lam - lam**2)
            assert abs(z_draws.mean() - expected_mean) < 0.03
            assert abs(z_draws.var() - expected_var) < 0.03

        # Extreme tails (|eta| = 20 and 50) + zero-weight passthrough
        y_ext = np.array([1.0] * 1000 + [0.0] * 1000 + [1.0] * 1000 + [0.0] * 1000)
        eta_ext = np.array([-20.0] * 1000 + [20.0] * 1000 + [-50.0] * 1000 + [50.0] * 1000)
        z_ext = _sample_probit_latent(y_ext, eta_ext, rng_prob)
        assert np.all(np.isfinite(z_ext))
        assert np.all(z_ext[y_ext == 1.0] > 0.0)
        assert np.all(z_ext[y_ext == 0.0] < 0.0)
        assert 0.04 < z_ext[:1000].mean() < 0.06
        assert -0.06 < z_ext[1000:2000].mean() < -0.04
        assert 0.015 < z_ext[2000:3000].mean() < 0.025
        assert -0.025 < z_ext[3000:].mean() < -0.015

        z_zero_w = _sample_probit_latent(
            np.array([0.0, 1.0]),
            np.array([12.5, -12.5]),
            rng_prob,
            observation_weights=np.array([0.0, 0.0]),
        )
        np.testing.assert_array_equal(z_zero_w, np.array([12.5, -12.5]))

    def test_bart_no_mean_forest_and_multichain_keep_burnin(self):
        rng = np.random.default_rng(461)
        n = 80
        X = rng.uniform(0.0, 1.0, size=(n, 3))
        groups = np.repeat(np.array([0, 1], dtype=int), n // 2)
        y_var_only = 11.0 + 0.3 * rng.standard_normal(n)
        y_rfx = 10.0 + 2.0 * groups + 0.1 * rng.standard_normal(n)

        # 1. Variance-forest-only BART (num_trees=0 with default sample_sigma2_leaf=True)
        m_var = BARTModel()
        m_var.sample(
            X_train=X,
            y_train=y_var_only,
            num_gfr=2,
            num_burnin=0,
            num_mcmc=4,
            general_params={"random_seed": 1},
            mean_forest_params={"num_trees": 0},
            variance_forest_params={"num_trees": 10},
        )
        assert not m_var.include_mean_forest
        assert not m_var.sample_sigma2_leaf
        var_preds = m_var.predict(
            X=X[:10], terms="variance_forest", type="posterior"
        )
        z_ref = np.random.default_rng(5).normal(size=var_preds.shape)
        ppd_var = m_var.sample_posterior_predictive(
            X=X[:10], num_draws_per_sample=1, random_seed=5
        )
        assert ppd_var.shape == (10, 4)
        np.testing.assert_allclose(
            ppd_var,
            m_var.y_bar + np.sqrt(var_preds) * z_ref,
            rtol=1e-12,
            atol=1e-12,
        )

        # 2. Variance-forest + RFX BART without mean forest retains y_bar in y_hat & predict
        m_rfx = BARTModel()
        m_rfx.sample(
            X_train=X,
            y_train=y_rfx,
            rfx_group_ids_train=groups,
            X_test=X[:10],
            rfx_group_ids_test=groups[:10],
            num_gfr=2,
            num_burnin=0,
            num_mcmc=4,
            general_params={"random_seed": 2},
            mean_forest_params={"num_trees": 0},
            variance_forest_params={"num_trees": 10},
            random_effects_params={"model_spec": "intercept_only"},
        )
        assert m_rfx.y_hat_train.shape == (n, 4)
        assert m_rfx.y_hat_test.shape == (10, 4)
        preds_train = m_rfx.predict(
            X=X, rfx_group_ids=groups, terms=["y_hat", "rfx"], type="posterior"
        )
        preds_test = m_rfx.predict(
            X=X[:10],
            rfx_group_ids=groups[:10],
            terms=["y_hat", "rfx"],
            type="posterior",
        )
        np.testing.assert_allclose(
            m_rfx.y_hat_train,
            m_rfx.y_bar + preds_train["rfx_predictions"],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            m_rfx.y_hat_test,
            m_rfx.y_bar + preds_test["rfx_predictions"],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            preds_train["y_hat"],
            m_rfx.y_bar + preds_train["rfx_predictions"],
            rtol=1e-12,
            atol=1e-12,
        )
        pred_rfx = m_rfx.predict(
            X=X, rfx_group_ids=groups, terms="y_hat", type="mean"
        )
        np.testing.assert_allclose(
            pred_rfx, m_rfx.y_hat_train.mean(axis=1), rtol=1e-12, atol=1e-12
        )
        ppd_rfx = m_rfx.sample_posterior_predictive(
            X=X[:6], rfx_group_ids=groups[:6], num_draws_per_sample=2, random_seed=6
        )
        assert ppd_rfx.shape == (6, 4, 2)

        # 3. Multi-chain keep_burnin=True allocates num_burnin * num_chains draws
        m_kb = BARTModel()
        m_kb.sample(
            X_train=X,
            y_train=y_rfx,
            num_gfr=2,
            num_burnin=4,
            num_mcmc=5,
            general_params={
                "random_seed": 3,
                "keep_gfr": False,
                "keep_burnin": True,
                "num_chains": 2,
            },
            mean_forest_params={"num_trees": 10},
        )
        assert m_kb.num_samples == 18
        assert m_kb.y_hat_train.shape == (n, 18)
