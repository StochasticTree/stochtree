import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from stochtree import BCFModel


class TestBCF:
    def test_binary_bcf(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 5
        X = rng.uniform(0, 1, (n, p_X))
        pi_X = 0.25 + 0.5 * X[:, 0]
        Z = rng.binomial(1, pi_X, n).astype(float)

        # Define the outcome mean functions (prognostic and treatment effects)
        mu_X = pi_X * 5
        tau_X = X[:, 1] * 2

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = mu_X + tau_X * Z + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        Z_train = Z[train_inds]
        Z_test = Z[test_inds]
        y_train = y[train_inds]
        pi_train = pi_X[train_inds]
        pi_test = pi_X[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BCF settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BCF with test set and propensity score
        bcf_model = BCFModel()
        variance_forest_params = {"num_trees": 0}
        bcf_model.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            propensity_train=pi_train,
            X_test=X_test,
            Z_test=Z_test,
            propensity_test=pi_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            variance_forest_params=variance_forest_params,
        )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.tau_hat_test.shape == (n_test, num_mcmc)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check that we can predict just treatment effects
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF without test set and with propensity score
        bcf_model = BCFModel()
        variance_forest_params = {"num_trees": 0}
        bcf_model.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            propensity_train=pi_train,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            variance_forest_params=variance_forest_params,
        )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)
        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF with test set and without propensity score
        bcf_model = BCFModel()
        variance_forest_params = {"num_trees": 0}
        bcf_model.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            X_test=X_test,
            Z_test=Z_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            variance_forest_params=variance_forest_params,
        )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_train.shape == (n_train, 10)
        assert bcf_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.tau_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_test.shape == (n_test, 10)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(X=X_test, Z=Z_test, terms="cate")
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF without test set and without propensity score
        bcf_model = BCFModel()
        variance_forest_params = {"num_trees": 0}
        bcf_model.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            variance_forest_params=variance_forest_params,
        )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_train.shape == (n_train, 10)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(X=X_test, Z=Z_test, terms="cate")

        # Check that we can run BCF without propensities
        bcf_model = BCFModel()
        general_params = {"propensity_covariate": "none"}
        bcf_model.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params=general_params,
        )

    def test_continuous_univariate_bcf(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 5
        X = rng.uniform(0, 1, (n, p_X))
        pi_X = 0.25 + 0.5 * X[:, 0]
        Z = pi_X + rng.normal(0, 1, n)

        # Define the outcome mean functions (prognostic and treatment effects)
        mu_X = pi_X * 5
        tau_X = X[:, 1] * 2

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = mu_X + tau_X * Z + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        Z_train = Z[train_inds]
        Z_test = Z[test_inds]
        y_train = y[train_inds]
        pi_train = pi_X[train_inds]
        pi_test = pi_X[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BCF settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BCF with test set and propensity score
        # adaptive_coding=True triggers a UserWarning for non-binary treatment
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                propensity_train=pi_train,
                X_test=X_test,
                Z_test=Z_test,
                propensity_test=pi_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.tau_hat_test.shape == (n_test, num_mcmc)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run second BCF model with test set and propensity score
        with pytest.warns(UserWarning):
            bcf_model_2 = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model_2.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                propensity_train=pi_train,
                X_test=X_test,
                Z_test=Z_test,
                propensity_test=pi_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model_2.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model_2.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model_2.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model_2.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model_2.tau_hat_test.shape == (n_test, num_mcmc)

        # Check overall prediction method
        bcf_preds_2 = bcf_model_2.predict(X_test, Z_test, pi_test)
        tau_hat_2, mu_hat_2, y_hat_2 = (
            bcf_preds_2["tau_hat"],
            bcf_preds_2["mu_hat"],
            bcf_preds_2["y_hat"],
        )
        assert tau_hat_2.shape == (n_test, num_mcmc)
        assert mu_hat_2.shape == (n_test, num_mcmc)
        assert y_hat_2.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat_2 = bcf_model_2.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat_2.shape == (n_test, num_mcmc)

        # Combine into a single model
        bcf_models_json = [bcf_model.to_json(), bcf_model_2.to_json()]
        bcf_model_3 = BCFModel()
        bcf_model_3.from_json_string_list(bcf_models_json)

        # Assertions
        bcf_preds_3 = bcf_model_3.predict(X_test, Z_test, pi_test)
        # Use "cate" (tau_0 + tau(X)) for the CATE comparison, consistent with how
        # tau_hat and tau_hat_2 were set above (via predict(terms="cate"))
        cate_hat_3, mu_hat_3, y_hat_3 = (
            bcf_preds_3["cate"],
            bcf_preds_3["mu_hat"],
            bcf_preds_3["y_hat"],
        )
        assert cate_hat_3.shape == (n_train, num_mcmc * 2)
        assert mu_hat_3.shape == (n_train, num_mcmc * 2)
        assert y_hat_3.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(y_hat_3[:, 0:num_mcmc], y_hat)
        np.testing.assert_allclose(y_hat_3[:, num_mcmc : (2 * num_mcmc)], y_hat_2)
        np.testing.assert_allclose(mu_hat_3[:, 0:num_mcmc], mu_hat)
        np.testing.assert_allclose(mu_hat_3[:, num_mcmc : (2 * num_mcmc)], mu_hat_2)
        np.testing.assert_allclose(cate_hat_3[:, 0:num_mcmc], tau_hat)
        np.testing.assert_allclose(cate_hat_3[:, num_mcmc : (2 * num_mcmc)], tau_hat_2)
        np.testing.assert_allclose(
            bcf_model_3.global_var_samples[0:num_mcmc], bcf_model.global_var_samples
        )
        np.testing.assert_allclose(
            bcf_model_3.global_var_samples[num_mcmc : (2 * num_mcmc)],
            bcf_model_2.global_var_samples,
        )

        # Run BCF without test set and with propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                propensity_train=pi_train,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF with test set and without propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                X_test=X_test,
                Z_test=Z_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_train.shape == (n_train, 10)
        assert bcf_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.tau_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_test.shape == (n_test, 10)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(X=X_test, Z=Z_test, terms="cate")
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF without test set and without propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_train.shape == (n_train, 10)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(X=X_test, Z=Z_test, terms="cate")

        # Run second BCF model with test set and propensity score
        with pytest.warns(UserWarning):
            bcf_model_2 = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model_2.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model_2.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model_2.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model_2.tau_hat_train.shape == (n_train, num_mcmc)

        # Check overall prediction method
        bcf_preds_2 = bcf_model_2.predict(X_test, Z_test)
        tau_hat_2, mu_hat_2, y_hat_2 = (
            bcf_preds_2["tau_hat"],
            bcf_preds_2["mu_hat"],
            bcf_preds_2["y_hat"],
        )
        assert tau_hat_2.shape == (n_test, num_mcmc)
        assert mu_hat_2.shape == (n_test, num_mcmc)
        assert y_hat_2.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat_2 = bcf_model_2.predict(X=X_test, Z=Z_test, terms="cate")
        assert tau_hat_2.shape == (n_test, num_mcmc)

        # Combine into a single model
        bcf_models_json = [bcf_model.to_json(), bcf_model_2.to_json()]
        bcf_model_3 = BCFModel()
        bcf_model_3.from_json_string_list(bcf_models_json)

        # Assertions
        bcf_preds_3 = bcf_model_3.predict(X_test, Z_test)
        cate_hat_3, mu_hat_3, y_hat_3 = (
            bcf_preds_3["cate"],
            bcf_preds_3["mu_hat"],
            bcf_preds_3["y_hat"],
        )
        assert cate_hat_3.shape == (n_train, num_mcmc * 2)
        assert mu_hat_3.shape == (n_train, num_mcmc * 2)
        assert y_hat_3.shape == (n_train, num_mcmc * 2)
        np.testing.assert_allclose(y_hat_3[:, 0:num_mcmc], y_hat)
        np.testing.assert_allclose(mu_hat_3[:, 0:num_mcmc], mu_hat)
        np.testing.assert_allclose(cate_hat_3[:, 0:num_mcmc], tau_hat)
        np.testing.assert_allclose(
            bcf_model_3.global_var_samples[0:num_mcmc], bcf_model.global_var_samples
        )
        np.testing.assert_allclose(
            bcf_model_3.global_var_samples[num_mcmc : (2 * num_mcmc)],
            bcf_model_2.global_var_samples,
        )

    def test_multivariate_bcf(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 5
        X = rng.uniform(0, 1, (n, p_X))
        pi_X = np.c_[0.25 + 0.5 * X[:, 0], 0.5 - 0.25 * X[:, 1]]
        Z = pi_X + rng.normal(0, 1, (n, 2))
        treatment_dim = Z.shape[1]

        # Define the outcome mean functions (prognostic and treatment effects)
        mu_X = pi_X[:, 0] * 5
        tau_X = np.c_[X[:, 1] * 2, -0.5 * X[:, 2]]

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        treatment_term = (tau_X * Z).sum(axis=1)
        y = mu_X + treatment_term + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        Z_train = Z[train_inds]
        Z_test = Z[test_inds]
        y_train = y[train_inds]
        pi_train = pi_X[train_inds]
        pi_test = pi_X[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BCF settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BCF with test set and propensity score
        # adaptive_coding=True triggers a UserWarning for non-binary treatment
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                propensity_train=pi_train,
                X_test=X_test,
                Z_test=Z_test,
                propensity_test=pi_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc, treatment_dim)
        assert bcf_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.tau_hat_test.shape == (n_test, num_mcmc, treatment_dim)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc, treatment_dim)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc, treatment_dim)

        # Run BCF without test set and with propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                propensity_train=pi_train,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc, treatment_dim)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
        )
        assert tau_hat.shape == (n_test, num_mcmc, treatment_dim)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc, treatment_dim)

        # Run BCF with test set and without propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                X_test=X_test,
                Z_test=Z_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

        # Run BCF without test set and without propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 0}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                general_params={"adaptive_coding": True},
                variance_forest_params=variance_forest_params,
            )

    def test_binary_bcf_heteroskedastic(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 5
        X = rng.uniform(0, 1, (n, p_X))
        pi_X = 0.25 + 0.5 * X[:, 0]
        Z = rng.binomial(1, pi_X, n).astype(float)

        # Define the outcome mean functions (prognostic and treatment effects)
        mu_X = pi_X * 5
        tau_X = X[:, 1] * 2

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = mu_X + tau_X * Z + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        Z_train = Z[train_inds]
        Z_test = Z[test_inds]
        y_train = y[train_inds]
        pi_train = pi_X[train_inds]
        pi_test = pi_X[test_inds]
        n_train = X_train.shape[0]
        n_test = X_test.shape[0]

        # BCF settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Run BCF with test set and propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 50}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                propensity_train=pi_train,
                X_test=X_test,
                Z_test=Z_test,
                propensity_test=pi_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.sigma2_x_train.shape == (n_train, num_mcmc)
        assert bcf_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.tau_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.sigma2_x_test.shape == (n_train, num_mcmc)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        tau_hat, mu_hat, y_hat, sigma2_x_hat = (
            bcf_preds["tau_hat"],
            bcf_preds["mu_hat"],
            bcf_preds["y_hat"],
            bcf_preds["variance_forest_predictions"],
        )
        assert tau_hat.shape == (n_test, num_mcmc)
        assert mu_hat.shape == (n_test, num_mcmc)
        assert y_hat.shape == (n_test, num_mcmc)
        assert sigma2_x_hat.shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF without test set and with propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 50}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                propensity_train=pi_train,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.sigma2_x_train.shape == (n_train, num_mcmc)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test, pi_test)
        assert bcf_preds["tau_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["mu_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["y_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["variance_forest_predictions"].shape == (n_test, num_mcmc)

        # Check predictions match
        bcf_preds = bcf_model.predict(X_train, Z_train, pi_train)
        assert bcf_preds["tau_hat"].shape == (n_train, num_mcmc)
        assert bcf_preds["mu_hat"].shape == (n_train, num_mcmc)
        assert bcf_preds["y_hat"].shape == (n_train, num_mcmc)
        assert bcf_preds["variance_forest_predictions"].shape == (n_train, num_mcmc)
        np.testing.assert_allclose(bcf_preds["y_hat"], bcf_model.y_hat_train)
        np.testing.assert_allclose(bcf_preds["mu_hat"], bcf_model.mu_hat_train)
        np.testing.assert_allclose(bcf_preds["tau_hat"], bcf_model.tau_hat_train)
        np.testing.assert_allclose(
            bcf_preds["variance_forest_predictions"], bcf_model.sigma2_x_train
        )

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(
            X=X_test, Z=Z_test, propensity=pi_test, terms="cate"
        )
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF with test set and without propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 50}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                X_test=X_test,
                Z_test=Z_test,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_train.shape == (n_train, 10)
        assert bcf_model.y_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.mu_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.tau_hat_test.shape == (n_test, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_test.shape == (n_test, 10)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test)
        assert bcf_preds["tau_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["mu_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["y_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["variance_forest_predictions"].shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(X=X_test, Z=Z_test, terms="cate")
        assert tau_hat.shape == (n_test, num_mcmc)

        # Run BCF without test set and without propensity score
        with pytest.warns(UserWarning):
            bcf_model = BCFModel()
            variance_forest_params = {"num_trees": 50}
            bcf_model.sample(
                X_train=X_train,
                Z_train=Z_train,
                y_train=y_train,
                num_gfr=num_gfr,
                num_burnin=num_burnin,
                num_mcmc=num_mcmc,
                variance_forest_params=variance_forest_params,
            )

        # Assertions
        assert bcf_model.y_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.mu_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.tau_hat_train.shape == (n_train, num_mcmc)
        assert bcf_model.bart_propensity_model.y_hat_train.shape == (n_train, 10)

        # Check overall prediction method
        bcf_preds = bcf_model.predict(X_test, Z_test)
        assert bcf_preds["tau_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["mu_hat"].shape == (n_test, num_mcmc)
        assert bcf_preds["y_hat"].shape == (n_test, num_mcmc)

        # Check treatment effect prediction method
        tau_hat = bcf_model.predict(X=X_test, Z=Z_test, terms="cate")

    def test_bcf_rfx_parameters(self):
        # RNG
        random_seed = 101
        rng = np.random.default_rng(random_seed)

        # Generate covariates and basis
        n = 100
        p_X = 5
        X = rng.uniform(0, 1, (n, p_X))
        pi_X = 0.25 + 0.5 * X[:, 0]
        Z = rng.binomial(1, pi_X, n).astype(float)

        # Define the outcome mean functions (prognostic and treatment effects)
        mu_X = pi_X * 5
        tau_X = X[:, 1] * 2

        # Generate RFX group labels and basis term
        num_rfx_basis = 2
        num_rfx_groups = 4
        group_labels = rng.choice(num_rfx_groups, size=n)
        rfx_basis = np.empty((n, num_rfx_basis))
        rfx_basis[:, 0] = 1.0
        if num_rfx_basis > 1:
            rfx_basis[:, 1:] = rng.uniform(-1, 1, (n, num_rfx_basis - 1))

        # Define the group rfx function
        def rfx_term(group_labels, basis):
            return np.where(
                group_labels == 0, -5 + 1.0 * basis[:, 1], 5 - 1.0 * basis[:, 1]
            )

        # Generate outcome
        epsilon = rng.normal(0, 1, n)
        y = mu_X + tau_X * Z + rfx_term(group_labels, rfx_basis) + epsilon

        # Test-train split
        sample_inds = np.arange(n)
        train_inds, test_inds = train_test_split(sample_inds, test_size=0.5)
        X_train = X[train_inds, :]
        X_test = X[test_inds, :]
        Z_train = Z[train_inds]
        Z_test = Z[test_inds]
        y_train = y[train_inds]
        pi_train = pi_X[train_inds]
        pi_test = pi_X[test_inds]
        group_labels_train = group_labels[train_inds]
        group_labels_test = group_labels[test_inds]
        rfx_basis_train = rfx_basis[train_inds, :]
        rfx_basis_test = rfx_basis[test_inds, :]

        # BART settings
        num_gfr = 10
        num_burnin = 0
        num_mcmc = 10

        # Specify no rfx parameters
        general_params = {}
        bcf_model = BCFModel()
        bcf_model.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            propensity_train=pi_train,
            X_test=X_test,
            Z_test=Z_test,
            propensity_test=pi_test,
            rfx_group_ids_train=group_labels_train,
            rfx_basis_train=rfx_basis_train,
            rfx_group_ids_test=group_labels_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            general_params=general_params,
        )

        # Specify scalar rfx parameters
        rfx_params = {
            "working_parameter_prior_mean": 1.0,
            "group_parameter_prior_mean": 1.0,
            "working_parameter_prior_cov": 1.0,
            "group_parameter_prior_cov": 1.0,
            "variance_prior_shape": 1,
            "variance_prior_scale": 1,
        }
        bcf_model_2 = BCFModel()
        bcf_model_2.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            propensity_train=pi_train,
            X_test=X_test,
            Z_test=Z_test,
            propensity_test=pi_test,
            rfx_group_ids_train=group_labels_train,
            rfx_basis_train=rfx_basis_train,
            rfx_group_ids_test=group_labels_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            random_effects_params=rfx_params,
        )

        # Specify all relevant rfx parameters as vectors
        rfx_params = {
            "working_parameter_prior_mean": np.repeat(1.0, num_rfx_basis),
            "group_parameter_prior_mean": np.repeat(1.0, num_rfx_basis),
            "working_parameter_prior_cov": np.identity(num_rfx_basis),
            "group_parameter_prior_cov": np.identity(num_rfx_basis),
            "variance_prior_shape": 1,
            "variance_prior_scale": 1,
        }
        bcf_model_3 = BCFModel()
        bcf_model_3.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            propensity_train=pi_train,
            X_test=X_test,
            Z_test=Z_test,
            propensity_test=pi_test,
            rfx_group_ids_train=group_labels_train,
            rfx_basis_train=rfx_basis_train,
            rfx_group_ids_test=group_labels_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            random_effects_params=rfx_params,
        )

    def test_internal_propensity_with_categorical_dataframe(self):
        # When X is a DataFrame with categorical columns, preprocessing changes
        # the column structure (one-hot encoding). The internal BART propensity
        # model must receive the preprocessed X_test, not the raw original.
        rng = np.random.default_rng(42)
        n = 100
        p = 4
        X_num = rng.uniform(0, 1, (n, p))
        X_cat = rng.choice(["a", "b", "c"], size=n)
        X = pd.DataFrame(X_num, columns=[f"x{i}" for i in range(p)])
        X["cat"] = pd.Categorical(X_cat)

        pi_X = 0.25 + 0.5 * X_num[:, 0]
        Z = rng.binomial(1, pi_X, n).astype(float)
        y = X_num[:, 0] * 2 + X_num[:, 1] * Z + rng.normal(0, 1, n)

        train_inds, test_inds = train_test_split(np.arange(n), test_size=0.2, random_state=0)
        X_train = X.iloc[train_inds].reset_index(drop=True)
        X_test = X.iloc[test_inds].reset_index(drop=True)
        Z_train = Z[train_inds]
        Z_test = Z[test_inds]
        y_train = y[train_inds]

        # No propensity_train provided — triggers internal BART propensity model.
        # Python uses preprocessed covariates correctly, so this should not raise.
        bcf_model = BCFModel()
        bcf_model.sample(
            X_train=X_train,
            Z_train=Z_train,
            y_train=y_train,
            X_test=X_test,
            Z_test=Z_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=5,
        )
        assert bcf_model.y_hat_train is not None
        assert bcf_model.y_hat_test is not None
        assert bcf_model.tau_hat_train is not None
        assert bcf_model.tau_hat_test is not None

    def test_warmstart_reuses_internal_propensity(self):
        # When a BCF model fitted without user-supplied propensities is used to
        # warm-start a new run, the second run should reuse the internal
        # propensity model rather than re-fitting it from scratch.
        rng = np.random.default_rng(7)
        n = 100
        X = rng.uniform(0, 1, (n, 5))
        pi_X = 0.25 + 0.5 * X[:, 0]
        Z = rng.binomial(1, pi_X, n).astype(float)
        y = pi_X * 3 + X[:, 1] * Z + rng.normal(0, 1, n)
        n_train = 80
        X_train, X_test = X[:n_train], X[n_train:]
        Z_train, Z_test = Z[:n_train], Z[n_train:]
        y_train = y[:n_train]

        # Fit first model — no propensity provided, so internal model is fitted
        m1 = BCFModel()
        m1.sample(
            X_train=X_train, Z_train=Z_train, y_train=y_train,
            X_test=X_test, Z_test=Z_test,
            num_gfr=5, num_burnin=0, num_mcmc=10,
            general_params={"random_seed": 1},
        )
        assert m1.internal_propensity_model
        # Propensity predictions from the first model (via predict, which is
        # what the warm-start path uses after JSON round-trip)
        pi_train_m1 = m1.bart_propensity_model.predict(X=X_train, terms="y_hat", type="mean")

        # Warm-start a second model from the first — propensity should be reused
        m2 = BCFModel()
        m2.sample(
            X_train=X_train, Z_train=Z_train, y_train=y_train,
            X_test=X_test, Z_test=Z_test,
            num_gfr=0, num_burnin=0, num_mcmc=10,
            previous_model_json=m1.to_json(),
            previous_model_warmstart_sample_num=9,
            general_params={"random_seed": 2},
        )
        assert m2.internal_propensity_model
        # Propensities used in m2 should match those from the reused propensity model
        pi_train_m2 = m2.bart_propensity_model.predict(X_train, terms="y_hat", type="mean")
        np.testing.assert_array_equal(pi_train_m1, pi_train_m2)
        # Output shapes should be correct
        assert m2.y_hat_train.shape == (n_train, 10)
        assert m2.y_hat_test.shape == (n - n_train, 10)


class TestBCFFloat32:
    """Tests that float32 inputs are accepted for all BCF array parameters (GH #389)."""

    def setup_method(self):
        rng = np.random.default_rng(42)
        n = 200
        p_X = 5
        X = rng.uniform(0, 1, (n, p_X)).astype(np.float32)
        pi_X = (0.25 + 0.5 * X[:, 0]).astype(np.float32)
        Z = rng.binomial(1, pi_X.astype(float), n).astype(np.float32)
        y = (pi_X * 3 + Z * 0.5 + rng.normal(0, 0.3, n)).astype(np.float32)
        idx = np.arange(n)
        train, test = idx[:150], idx[150:]
        self.X_train = X[train]
        self.X_test = X[test]
        self.Z_train = Z[train]
        self.Z_test = Z[test]
        self.y_train = y[train]
        self.pi_train = pi_X[train]
        self.pi_test = pi_X[test]
        self.n_train = 150
        self.n_test = 50
        self.num_mcmc = 10

    def test_bcf_float32_with_propensity(self):
        """float32 Z, y, X, and explicit propensity."""
        bcf_model = BCFModel()
        bcf_model.sample(
            X_train=self.X_train,
            Z_train=self.Z_train,
            y_train=self.y_train,
            propensity_train=self.pi_train,
            X_test=self.X_test,
            Z_test=self.Z_test,
            propensity_test=self.pi_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
        )
        assert bcf_model.y_hat_train.shape == (self.n_train, self.num_mcmc)
        assert bcf_model.y_hat_test.shape == (self.n_test, self.num_mcmc)
        assert bcf_model.tau_hat_train.shape == (self.n_train, self.num_mcmc)
        assert bcf_model.tau_hat_test.shape == (self.n_test, self.num_mcmc)
        preds = bcf_model.predict(X=self.X_test, Z=self.Z_test, propensity=self.pi_test)
        assert preds["y_hat"].shape == (self.n_test, self.num_mcmc)
        assert preds["tau_hat"].shape == (self.n_test, self.num_mcmc)

    def test_bcf_float32_with_propensity_matches_float64(self):
        common = dict(num_gfr=5, num_burnin=0, num_mcmc=self.num_mcmc, general_params={"random_seed": 1})
        bcf32 = BCFModel()
        bcf32.sample(X_train=self.X_train, Z_train=self.Z_train, y_train=self.y_train,
                     propensity_train=self.pi_train, X_test=self.X_test,
                     Z_test=self.Z_test, propensity_test=self.pi_test, **common)
        bcf64 = BCFModel()
        bcf64.sample(X_train=self.X_train.astype(np.float64),
                     Z_train=self.Z_train.astype(np.float64),
                     y_train=self.y_train.astype(np.float64),
                     propensity_train=self.pi_train.astype(np.float64),
                     X_test=self.X_test.astype(np.float64),
                     Z_test=self.Z_test.astype(np.float64),
                     propensity_test=self.pi_test.astype(np.float64), **common)
        np.testing.assert_allclose(bcf32.y_hat_train, bcf64.y_hat_train, rtol=1e-4, atol=1e-6)
        pred32 = bcf32.predict(X=self.X_test, Z=self.Z_test, propensity=self.pi_test)
        pred64 = bcf32.predict(X=self.X_test.astype(np.float64), Z=self.Z_test.astype(np.float64),
                               propensity=self.pi_test.astype(np.float64))
        np.testing.assert_allclose(pred32["y_hat"], pred64["y_hat"], rtol=1e-4, atol=1e-6)

    def test_bcf_float32_no_propensity(self):
        """float32 Z, y, X with internal propensity estimation."""
        bcf_model = BCFModel()
        bcf_model.sample(
            X_train=self.X_train,
            Z_train=self.Z_train,
            y_train=self.y_train,
            X_test=self.X_test,
            Z_test=self.Z_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
        )
        assert bcf_model.y_hat_train.shape == (self.n_train, self.num_mcmc)
        assert bcf_model.y_hat_test.shape == (self.n_test, self.num_mcmc)
        preds = bcf_model.predict(X=self.X_test, Z=self.Z_test)
        assert preds["y_hat"].shape == (self.n_test, self.num_mcmc)

    def test_bcf_float32_no_propensity_matches_float64(self):
        common = dict(num_gfr=5, num_burnin=0, num_mcmc=self.num_mcmc, general_params={"random_seed": 1})
        bcf32 = BCFModel()
        bcf32.sample(X_train=self.X_train, Z_train=self.Z_train, y_train=self.y_train,
                     X_test=self.X_test, Z_test=self.Z_test, **common)
        bcf64 = BCFModel()
        bcf64.sample(X_train=self.X_train.astype(np.float64),
                     Z_train=self.Z_train.astype(np.float64),
                     y_train=self.y_train.astype(np.float64),
                     X_test=self.X_test.astype(np.float64),
                     Z_test=self.Z_test.astype(np.float64), **common)
        np.testing.assert_allclose(bcf32.y_hat_train, bcf64.y_hat_train, rtol=1e-4, atol=1e-6)
        pred32 = bcf32.predict(X=self.X_test, Z=self.Z_test)
        pred64 = bcf32.predict(X=self.X_test.astype(np.float64), Z=self.Z_test.astype(np.float64))
        np.testing.assert_allclose(pred32["y_hat"], pred64["y_hat"], rtol=1e-4, atol=1e-6)

    def test_bcf_float32_rfx(self):
        """float32 rfx_basis_train and rfx_basis_test."""
        rng = np.random.default_rng(7)
        n_groups = 4
        group_ids_train = rng.integers(0, n_groups, self.n_train)
        group_ids_test = rng.integers(0, n_groups, self.n_test)
        rfx_basis_train = np.ones((self.n_train, 1), dtype=np.float32)
        rfx_basis_test = np.ones((self.n_test, 1), dtype=np.float32)
        bcf_model = BCFModel()
        bcf_model.sample(
            X_train=self.X_train,
            Z_train=self.Z_train,
            y_train=self.y_train,
            propensity_train=self.pi_train,
            X_test=self.X_test,
            Z_test=self.Z_test,
            propensity_test=self.pi_test,
            rfx_group_ids_train=group_ids_train,
            rfx_basis_train=rfx_basis_train,
            rfx_group_ids_test=group_ids_test,
            rfx_basis_test=rfx_basis_test,
            num_gfr=5,
            num_burnin=0,
            num_mcmc=self.num_mcmc,
        )
        assert bcf_model.y_hat_train.shape == (self.n_train, self.num_mcmc)
        assert bcf_model.y_hat_test.shape == (self.n_test, self.num_mcmc)
        preds = bcf_model.predict(X=self.X_test, Z=self.Z_test, propensity=self.pi_test,
                                   rfx_group_ids=group_ids_test, rfx_basis=rfx_basis_test)
        assert preds["y_hat"].shape == (self.n_test, self.num_mcmc)

    def test_bcf_float32_rfx_matches_float64(self):
        rng = np.random.default_rng(7)
        n_groups = 4
        group_ids_train = rng.integers(0, n_groups, self.n_train)
        group_ids_test = rng.integers(0, n_groups, self.n_test)
        rfx_basis_train = np.ones((self.n_train, 1), dtype=np.float32)
        rfx_basis_test = np.ones((self.n_test, 1), dtype=np.float32)
        common = dict(propensity_train=self.pi_train, propensity_test=self.pi_test,
                      rfx_group_ids_train=group_ids_train, rfx_group_ids_test=group_ids_test,
                      num_gfr=5, num_burnin=0, num_mcmc=self.num_mcmc, general_params={"random_seed": 1})
        bcf32 = BCFModel()
        bcf32.sample(X_train=self.X_train, Z_train=self.Z_train, y_train=self.y_train,
                     X_test=self.X_test, Z_test=self.Z_test,
                     rfx_basis_train=rfx_basis_train, rfx_basis_test=rfx_basis_test, **common)
        bcf64 = BCFModel()
        bcf64.sample(X_train=self.X_train.astype(np.float64),
                     Z_train=self.Z_train.astype(np.float64),
                     y_train=self.y_train.astype(np.float64),
                     X_test=self.X_test.astype(np.float64),
                     Z_test=self.Z_test.astype(np.float64),
                     rfx_basis_train=rfx_basis_train.astype(np.float64),
                     rfx_basis_test=rfx_basis_test.astype(np.float64), **common)
        np.testing.assert_allclose(bcf32.y_hat_train, bcf64.y_hat_train, rtol=1e-4, atol=1e-6)
        pred32 = bcf32.predict(X=self.X_test, Z=self.Z_test, propensity=self.pi_test,
                               rfx_group_ids=group_ids_test, rfx_basis=rfx_basis_test)
        pred64 = bcf32.predict(X=self.X_test.astype(np.float64), Z=self.Z_test.astype(np.float64),
                               propensity=self.pi_test.astype(np.float64),
                               rfx_group_ids=group_ids_test, rfx_basis=rfx_basis_test.astype(np.float64))
        np.testing.assert_allclose(pred32["y_hat"], pred64["y_hat"], rtol=1e-4, atol=1e-6)


class TestBCFUnstandardized:
    def test_bcf_unstandardized_nonzero_mean(self):
        rng = np.random.default_rng(0)
        n = 150
        X = rng.uniform(size=(n, 2))
        pi = 0.3 + 0.4 * X[:, 0]
        Z = rng.binomial(1, pi).astype(float)
        y = 2 * X[:, 1] + Z + rng.normal(scale=0.5, size=n)
        y_shifted = y + 10.0

        m_std = BCFModel()
        m_std.sample(
            X_train=X,
            Z_train=Z,
            y_train=y_shifted,
            propensity_train=pi,
            num_gfr=5,
            num_burnin=10,
            num_mcmc=20,
            general_params={"standardize": True, "random_seed": 1},
        )
        m_unstd = BCFModel()
        m_unstd.sample(
            X_train=X,
            Z_train=Z,
            y_train=y_shifted,
            propensity_train=pi,
            num_gfr=5,
            num_burnin=10,
            num_mcmc=20,
            general_params={"standardize": False, "random_seed": 1},
        )

        rmse_unstd = np.sqrt(np.mean((m_unstd.y_hat_train.mean(axis=1) - y_shifted) ** 2))
        assert rmse_unstd < 0.75
        np.testing.assert_allclose(
            m_unstd.tau_hat_train.mean(),
            m_std.tau_hat_train.mean(),
            atol=0.25,
        )
        np.testing.assert_allclose(
            m_unstd.global_var_samples.mean(),
            m_std.global_var_samples.mean(),
            rtol=0.35,
        )


class TestBCFBooleanTreatment:
    def test_bcf_bool_treatment_matches_float64(self):
        rng = np.random.default_rng(0)
        n_train, n_test = 150, 30
        n = n_train + n_test
        X = rng.uniform(size=(n, 3))
        pi = 0.3 + 0.4 * X[:, 1]
        Z_bool = rng.uniform(size=n) < pi
        Z_float = Z_bool.astype(np.float64)
        tau = 1.0 + X[:, 2]
        y = X[:, 0] + tau * Z_float + rng.normal(scale=0.2, size=n)

        X_tr, X_te = X[:n_train], X[n_train:]
        pi_tr, pi_te = pi[:n_train], pi[n_train:]
        y_tr = y[:n_train]
        Z_bool_tr, Z_bool_te = Z_bool[:n_train], Z_bool[n_train:]
        Z_float_tr, Z_float_te = Z_float[:n_train], Z_float[n_train:]

        common = dict(
            X_train=X_tr,
            y_train=y_tr,
            propensity_train=pi_tr,
            X_test=X_te,
            propensity_test=pi_te,
            num_gfr=5,
            num_burnin=5,
            num_mcmc=10,
            general_params={"random_seed": 1},
        )
        m_bool = BCFModel()
        m_bool.sample(Z_train=Z_bool_tr, Z_test=Z_bool_te, **common)

        m_float = BCFModel()
        m_float.sample(Z_train=Z_float_tr, Z_test=Z_float_te, **common)

        np.testing.assert_array_equal(m_bool.tau_0_samples, m_float.tau_0_samples)
        np.testing.assert_array_equal(m_bool.tau_hat_train, m_float.tau_hat_train)
        np.testing.assert_array_equal(m_bool.y_hat_train, m_float.y_hat_train)
        np.testing.assert_array_equal(m_bool.y_hat_test, m_float.y_hat_test)

        pred_bool = m_bool.predict(X=X_te, Z=Z_bool_te, propensity=pi_te)
        pred_float = m_float.predict(X=X_te, Z=Z_float_te, propensity=pi_te)
        np.testing.assert_array_equal(pred_bool["y_hat"], pred_float["y_hat"])
        np.testing.assert_array_equal(pred_bool["tau_hat"], pred_float["tau_hat"])

    def test_bcf_bool_treatment_internal_propensity_and_multivariate(self):
        rng = np.random.default_rng(42)
        n = 120
        X = rng.uniform(size=(n, 3))
        pi = 0.3 + 0.4 * X[:, 0]
        Z_bool = rng.uniform(size=n) < pi
        y = X[:, 1] + 1.5 * Z_bool.astype(float) + rng.normal(scale=0.3, size=n)

        # Internal propensity model (propensity_train=None) with boolean Z_train
        m_int_bool = BCFModel()
        m_int_bool.sample(
            X_train=X, Z_train=Z_bool, y_train=y,
            num_gfr=5, num_burnin=0, num_mcmc=10,
            general_params={"random_seed": 7},
        )
        m_int_float = BCFModel()
        m_int_float.sample(
            X_train=X, Z_train=Z_bool.astype(np.float64), y_train=y,
            num_gfr=5, num_burnin=0, num_mcmc=10,
            general_params={"random_seed": 7},
        )
        np.testing.assert_array_equal(m_int_bool.tau_hat_train, m_int_float.tau_hat_train)

        # Multivariate boolean Z_train
        Z2_bool = np.column_stack([Z_bool, rng.uniform(size=n) < 0.5])
        y2 = X[:, 1] + Z2_bool[:, 0].astype(float) - 0.5 * Z2_bool[:, 1].astype(float) + rng.normal(scale=0.3, size=n)
        m_mv_bool = BCFModel()
        m_mv_bool.sample(
            X_train=X, Z_train=Z2_bool, y_train=y2,
            num_gfr=5, num_burnin=0, num_mcmc=10,
            general_params={"random_seed": 11, "propensity_covariate": "none"},
        )
        m_mv_float = BCFModel()
        m_mv_float.sample(
            X_train=X, Z_train=Z2_bool.astype(np.float64), y_train=y2,
            num_gfr=5, num_burnin=0, num_mcmc=10,
            general_params={"random_seed": 11, "propensity_covariate": "none"},
        )
        np.testing.assert_array_equal(m_mv_bool.tau_hat_train, m_mv_float.tau_hat_train)

    def test_bcf_keep_and_drop_vars(self):
        rng = np.random.default_rng(0)
        n = 160
        X = rng.uniform(size=(n, 4))
        df = pd.DataFrame(X, columns=["x0", "x1", "x2", "x3"])
        Z = rng.binomial(1, 0.5, size=n).astype(float)
        pi = np.full(n, 0.5)
        f = X.sum(axis=1)
        y = f + 2.0 * Z * f + (0.1 + X[:, 3]) * rng.standard_normal(n)

        # 1. drop_vars as list vs np.ndarray of indices match bit-for-bit across mu and tau
        m_list = BCFModel()
        m_list.sample(
            X_train=X, Z_train=Z, y_train=y, propensity_train=pi,
            num_gfr=3, num_burnin=0, num_mcmc=15,
            general_params={"random_seed": 1, "propensity_covariate": "none"},
            prognostic_forest_params={"drop_vars": [0]},
            treatment_effect_forest_params={"drop_vars": [1]},
        )
        m_arr = BCFModel()
        m_arr.sample(
            X_train=X, Z_train=Z, y_train=y, propensity_train=pi,
            num_gfr=3, num_burnin=0, num_mcmc=15,
            general_params={"random_seed": 1, "propensity_covariate": "none"},
            prognostic_forest_params={"drop_vars": np.array([0])},
            treatment_effect_forest_params={"drop_vars": np.array([1])},
        )
        mu_counts = m_arr.forest_container_mu.get_overall_split_counts(4)
        tau_counts = m_arr.forest_container_tau.get_overall_split_counts(4)
        np.testing.assert_array_equal(
            m_list.forest_container_mu.get_overall_split_counts(4), mu_counts
        )
        np.testing.assert_array_equal(
            m_list.forest_container_tau.get_overall_split_counts(4), tau_counts
        )
        assert mu_counts[0] == 0 and np.all(mu_counts[1:] > 0)
        assert tau_counts[1] == 0 and tau_counts[0] > 0

        # 2. keep_vars / drop_vars as list[str] and np.ndarray[str] on DataFrame across mu, tau, variance
        w_caller = np.full(4, 0.25)
        w_expected = w_caller.copy()
        for keep_spec, drop_spec in (
            (["x2", "x3"], ["x0", "x1"]),
            (np.array(["x2", "x3"]), np.array(["x0", "x1"])),
        ):
            m_df = BCFModel()
            m_df.sample(
                X_train=df, Z_train=Z, y_train=y, propensity_train=pi,
                num_gfr=3, num_burnin=0, num_mcmc=15,
                general_params={
                    "random_seed": 2,
                    "propensity_covariate": "none",
                    "variable_weights": w_caller,
                },
                prognostic_forest_params={"keep_vars": keep_spec},
                treatment_effect_forest_params={"drop_vars": drop_spec},
                variance_forest_params={"num_trees": 10, "keep_vars": drop_spec},
            )
            np.testing.assert_array_equal(w_caller, w_expected)
            c_mu = m_df.forest_container_mu.get_overall_split_counts(4)
            c_tau = m_df.forest_container_tau.get_overall_split_counts(4)
            c_var = m_df.forest_container_variance.get_overall_split_counts(4)
            assert c_mu[0] == 0 and c_mu[1] == 0 and (c_mu[2] + c_mu[3] > 0)
            assert c_tau[0] == 0 and c_tau[1] == 0 and (c_tau[2] + c_tau[3] > 0)
            assert c_var[2] == 0 and c_var[3] == 0 and (c_var[0] + c_var[1] > 0)


    def test_bcf_variance_forest_rfx_and_tau0_coding_weights(self):
        import warnings

        # 1. Exact scale-invariance identity for BCF RFX + variance forest (#457):
        # warm-starting from a heteroskedastic 1-tree variance forest v(x)/c with
        # sigma2_global_init = c * s0 and var_forest_prior_scale = b_forest / c leaves
        # effective observation variance s0 * v(x) invariant, so mu_hat, tau_hat, sigma2_x,
        # and rfx match to 1e-12 across MCMC steps iff exp(f_v(x_i)) is propagated to RFX.
        n = 40
        group = np.repeat(np.arange(4, dtype=int), n // 4)
        idx = np.arange(1, n + 1, dtype=float)
        X = np.column_stack([np.where(idx <= n // 2, 0.0, 1.0), np.sin(idx)])
        Z = np.tile([0.0, 1.0], n // 2)
        pi = np.full(n, 0.5)
        y = np.array([-3.0, -1.0, 1.0, 3.0])[group] + 1.5 * Z + 0.2 * np.cos(3.0 * idx)
        c_scale = 100.0
        rng_seeds = np.random.default_rng()
        rfx_step_seed = int(rng_seeds.integers(1, 1_000_000))

        init_m = BCFModel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            init_m.sample(
                X_train=X,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                rfx_group_ids_train=group,
                num_gfr=0,
                num_burnin=0,
                num_mcmc=1,
                general_params={
                    "standardize": False,
                    "sigma2_global_init": 1.5,
                    "propensity_covariate": "none",
                    "adaptive_coding": False,
                },
                prognostic_forest_params={
                    "num_trees": 5,
                    "alpha": 1e-12,
                    "sample_sigma2_leaf": False,
                    "sigma2_leaf_init": 0.2,
                },
                treatment_effect_forest_params={
                    "num_trees": 5,
                    "alpha": 1e-12,
                    "sample_intercept": False,
                    "sample_sigma2_leaf": False,
                    "sigma2_leaf_init": 0.2,
                },
                variance_forest_params={"num_trees": 1, "alpha": 1e-12},
                random_effects_params={"model_spec": "intercept_only"},
            )
        init_m.forest_container_mu.set_root_leaves(0, 0.0)
        init_m.forest_container_tau.set_root_leaves(0, 0.0)

        def _fit_bcf_rfx_scaled(scale: float) -> BCFModel:
            init_m.forest_container_variance.set_root_leaves(
                0, float(np.log(0.8 / scale))
            )
            m = BCFModel()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.sample(
                    X_train=X,
                    Z_train=Z,
                    y_train=y,
                    propensity_train=pi,
                    rfx_group_ids_train=group,
                    num_gfr=0,
                    num_burnin=0,
                    num_mcmc=5,
                    previous_model_json=init_m.to_json(),
                    previous_model_warmstart_sample_num=0,
                    general_params={
                        "standardize": False,
                        "sigma2_global_init": scale * 1.5,
                        "propensity_covariate": "none",
                        "adaptive_coding": False,
                        "random_seed": rfx_step_seed,
                    },
                    prognostic_forest_params={
                        "num_trees": 5,
                        "min_samples_leaf": 2,
                        "sample_sigma2_leaf": False,
                        "sigma2_leaf_init": 0.2,
                    },
                    treatment_effect_forest_params={
                        "num_trees": 5,
                        "min_samples_leaf": 2,
                        "sample_intercept": False,
                        "sample_sigma2_leaf": False,
                        "sigma2_leaf_init": 0.2,
                    },
                    variance_forest_params={
                        "num_trees": 1,
                        "min_samples_leaf": 2,
                        "var_forest_prior_shape": 2.5,
                        "var_forest_prior_scale": 1.2 / scale,
                    },
                    random_effects_params={"model_spec": "intercept_only"},
                )
            return m

        m_rfx_1 = _fit_bcf_rfx_scaled(1.0)
        m_rfx_c = _fit_bcf_rfx_scaled(c_scale)
        np.testing.assert_allclose(
            m_rfx_c.sigma2_x_train, m_rfx_1.sigma2_x_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            m_rfx_c.mu_hat_train, m_rfx_1.mu_hat_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            m_rfx_c.tau_hat_train, m_rfx_1.tau_hat_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            m_rfx_c.predict(
                X=X, Z=Z, propensity=pi, rfx_group_ids=group, terms="rfx"
            ),
            m_rfx_1.predict(
                X=X, Z=Z, propensity=pi, rfx_group_ids=group, terms="rfx"
            ),
            rtol=0,
            atol=1e-12,
        )

        # 2. Exact 1-step equivalence (#457): warm-starting a heteroskedastic variance forest
        # with v(x) in {0.2, 5.0} produces identical 1-step mu, tau, tau_0, and (b_0, b_1)
        # draws to running with fixed observation_weights = 1 / v(x) in {5.0, 0.2}.
        n_het = 20
        half = n_het // 2
        X_het = np.where(np.arange(n_het) < half, 0.0, 1.0).reshape(-1, 1)
        Z_het = np.tile([0.0, 1.0], half)
        pi_het = np.full(n_het, 0.5)
        y_het = np.where(
            np.arange(n_het) < half, 2.0 * Z_het, -4.0 * Z_het
        ) + 0.1 * np.sin(np.arange(1, n_het + 1, dtype=float))
        obs_w_equiv = np.where(X_het[:, 0] <= 0.5, 5.0, 0.2)

        for adaptive_coding, sample_intercept, tau_root in (
            (False, True, 0.0),
            (True, False, 1.0),
        ):
            init_seed = int(rng_seeds.integers(1, 1_000_000))
            step_seed = int(rng_seeds.integers(1, 1_000_000))
            base_var = BCFModel()
            base_var.sample(
                X_train=X_het,
                Z_train=Z_het,
                y_train=y_het,
                propensity_train=pi_het,
                num_gfr=0,
                num_burnin=0,
                num_mcmc=1,
                general_params={
                    "standardize": False,
                    "sigma2_global_init": 1.0,
                    "propensity_covariate": "none",
                    "adaptive_coding": adaptive_coding,
                    "random_seed": init_seed,
                },
                prognostic_forest_params={
                    "num_trees": 1,
                    "alpha": 1e-12,
                    "sample_sigma2_leaf": False,
                    "sigma2_leaf_init": 0.5,
                },
                treatment_effect_forest_params={
                    "num_trees": 1,
                    "alpha": 1e-12,
                    "sample_sigma2_leaf": False,
                    "sample_intercept": sample_intercept,
                    "sigma2_leaf_init": 0.5,
                },
                variance_forest_params={"num_trees": 1, "alpha": 1e-12},
            )
            base_var.forest_container_mu.set_root_leaves(0, 0.0)
            base_var.forest_container_tau.set_root_leaves(0, tau_root)
            if sample_intercept:
                base_var.tau_0_samples[0, 0] = 0.0
            if adaptive_coding:
                base_var.b0_samples[0] = -0.5
                base_var.b1_samples[0] = 0.5
            base_var.forest_container_variance.add_numeric_split(
                0, 0, 0, 0, 0.5, float(np.log(0.2)), float(np.log(5.0))
            )

            base_obs = BCFModel()
            base_obs.sample(
                X_train=X_het,
                Z_train=Z_het,
                y_train=y_het,
                propensity_train=pi_het,
                observation_weights=obs_w_equiv,
                num_gfr=0,
                num_burnin=0,
                num_mcmc=1,
                general_params={
                    "standardize": False,
                    "sample_sigma2_global": False,
                    "sigma2_global_init": 1.0,
                    "propensity_covariate": "none",
                    "adaptive_coding": adaptive_coding,
                    "random_seed": init_seed,
                },
                prognostic_forest_params={
                    "num_trees": 1,
                    "alpha": 1e-12,
                    "sample_sigma2_leaf": False,
                    "sigma2_leaf_init": 0.5,
                },
                treatment_effect_forest_params={
                    "num_trees": 1,
                    "alpha": 1e-12,
                    "sample_sigma2_leaf": False,
                    "sample_intercept": sample_intercept,
                    "sigma2_leaf_init": 0.5,
                },
            )
            base_obs.forest_container_mu.set_root_leaves(0, 0.0)
            base_obs.forest_container_tau.set_root_leaves(0, tau_root)
            if sample_intercept:
                base_obs.tau_0_samples[0, 0] = 0.0
            if adaptive_coding:
                base_obs.b0_samples[0] = -0.5
                base_obs.b1_samples[0] = 0.5

            step_var = BCFModel()
            step_var.sample(
                X_train=X_het,
                Z_train=Z_het,
                y_train=y_het,
                propensity_train=pi_het,
                num_gfr=0,
                num_burnin=0,
                num_mcmc=1,
                previous_model_json=base_var.to_json(),
                previous_model_warmstart_sample_num=0,
                general_params={
                    "standardize": False,
                    "sigma2_global_init": 1.0,
                    "propensity_covariate": "none",
                    "adaptive_coding": adaptive_coding,
                    "random_seed": step_seed,
                },
                prognostic_forest_params={
                    "num_trees": 1,
                    "min_samples_leaf": 2,
                    "sample_sigma2_leaf": False,
                    "sigma2_leaf_init": 0.5,
                },
                treatment_effect_forest_params={
                    "num_trees": 1,
                    "min_samples_leaf": 2,
                    "sample_sigma2_leaf": False,
                    "sample_intercept": sample_intercept,
                    "sigma2_leaf_init": 0.5,
                },
                variance_forest_params={"num_trees": 1, "min_samples_leaf": 2},
            )
            step_obs = BCFModel()
            step_obs.sample(
                X_train=X_het,
                Z_train=Z_het,
                y_train=y_het,
                propensity_train=pi_het,
                observation_weights=obs_w_equiv,
                num_gfr=0,
                num_burnin=0,
                num_mcmc=1,
                previous_model_json=base_obs.to_json(),
                previous_model_warmstart_sample_num=0,
                general_params={
                    "standardize": False,
                    "sample_sigma2_global": False,
                    "sigma2_global_init": 1.0,
                    "propensity_covariate": "none",
                    "adaptive_coding": adaptive_coding,
                    "random_seed": step_seed,
                },
                prognostic_forest_params={
                    "num_trees": 1,
                    "min_samples_leaf": 2,
                    "sample_sigma2_leaf": False,
                    "sigma2_leaf_init": 0.5,
                },
                treatment_effect_forest_params={
                    "num_trees": 1,
                    "min_samples_leaf": 2,
                    "sample_sigma2_leaf": False,
                    "sample_intercept": sample_intercept,
                    "sigma2_leaf_init": 0.5,
                },
            )
            np.testing.assert_allclose(
                step_var.mu_hat_train, step_obs.mu_hat_train, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                step_var.tau_hat_train, step_obs.tau_hat_train, rtol=0, atol=1e-12
            )
            if sample_intercept:
                np.testing.assert_allclose(
                    step_var.tau_0_samples, step_obs.tau_0_samples, rtol=0, atol=1e-12
                )
            if adaptive_coding:
                np.testing.assert_allclose(
                    step_var.b0_samples, step_obs.b0_samples, rtol=0, atol=1e-12
                )
                np.testing.assert_allclose(
                    step_var.b1_samples, step_obs.b1_samples, rtol=0, atol=1e-12
                )

    def test_bcf_previous_model_warmstart_and_leaf_scale_resets(self):
        import warnings
        import pytest

        n = 40
        idx = np.arange(1, n + 1, dtype=float)
        X = np.column_stack([np.sin(idx), np.cos(idx), (idx / n)])
        Z = (idx % 2 == 0).astype(float)
        pi = np.full(n, 0.5)
        f = 2.0 * X[:, 2] + 1.5 * Z
        sd = np.exp(0.8 * X[:, 0] - 1.2)
        y = f + sd * np.sin(11.0 * idx)

        prev = BCFModel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prev.sample(
                X_train=X,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                num_gfr=0,
                num_burnin=5,
                num_mcmc=3,
                general_params={"propensity_covariate": "none"},
                prognostic_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                treatment_effect_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )
        js = prev.to_json()

        pair_seed = int(np.random.default_rng().integers(1, 1_000_000))
        fresh = BCFModel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fresh.sample(
                X_train=X,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                num_mcmc=3,
                general_params={"random_seed": pair_seed, "propensity_covariate": "none"},
                prognostic_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                treatment_effect_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )

        continued_1 = BCFModel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            continued_1.sample(
                X_train=X,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                num_mcmc=3,
                previous_model_json=js,
                general_params={
                    "random_seed": pair_seed,
                    "propensity_covariate": "none",
                    "num_chains": 1,
                },
                prognostic_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                treatment_effect_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )

        continued = BCFModel()
        with pytest.warns(UserWarning, match="num_gfr will be ignored"):
            continued.sample(
                X_train=X,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                num_mcmc=3,
                previous_model_json=js,
                general_params={
                    "random_seed": pair_seed,
                    "propensity_covariate": "none",
                    "num_chains": 6,
                },
                prognostic_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                treatment_effect_forest_params={"num_trees": 5, "min_samples_leaf": 2},
                variance_forest_params={"num_trees": 5, "min_samples_leaf": 2},
            )
        assert continued.num_gfr == 0
        assert continued.y_hat_train.shape == (n, 18)
        assert not np.array_equal(continued.y_hat_train[:, :3], fresh.y_hat_train)
        np.testing.assert_allclose(
            continued.y_hat_train[:, :3], continued_1.y_hat_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            continued.sigma2_x_train[:, :3],
            continued_1.sigma2_x_train,
            rtol=0,
            atol=1e-12,
        )

        # leaf-scale-init (#461): 2D tau sigma2_leaf_init is not mutated, and cold multi-chain
        # runs reset both mu and tau leaf scales on each chain. Comparing two 2-chain root-only
        # runs with identical sigma2_leaf_init & sigma2_leaf_shape (hence identical RNG usage)
        # but distinct sigma2_leaf_scale: Chain 0 iter 1 diverges while Chain 1 iter 0 matches
        # to 1e-12 iff Chain 1 resets both mu and tau leaf scales to sigma2_leaf_init.
        init_tau_arr = np.array([[10.0]])
        chain_seed = int(np.random.default_rng().integers(1, 1_000_000))

        def _fit_cold_bcf_chains(b_leaf: float) -> BCFModel:
            m = BCFModel()
            m.sample(
                X_train=np.zeros((20, 1)),
                Z_train=Z[:20],
                y_train=np.linspace(-0.5, 0.5, 20),
                propensity_train=pi[:20],
                num_gfr=0,
                num_burnin=0,
                num_mcmc=2,
                general_params={
                    "standardize": False,
                    "random_seed": chain_seed,
                    "propensity_covariate": "none",
                    "num_chains": 2,
                    "sample_sigma2_global": False,
                    "sigma2_global_init": 1.0,
                    "adaptive_coding": False,
                },
                prognostic_forest_params={
                    "num_trees": 10,
                    "alpha": 1e-12,
                    "min_samples_leaf": 5,
                    "sigma2_leaf_shape": 2.0,
                    "sigma2_leaf_scale": b_leaf,
                    "sigma2_leaf_init": 10.0,
                },
                treatment_effect_forest_params={
                    "num_trees": 10,
                    "alpha": 1e-12,
                    "min_samples_leaf": 5,
                    "sample_intercept": False,
                    "sigma2_leaf_shape": 2.0,
                    "sigma2_leaf_scale": b_leaf,
                    "sample_sigma2_leaf": True,
                    "sigma2_leaf_init": init_tau_arr,
                },
            )
            return m

        m_hi = _fit_cold_bcf_chains(100.0)
        m_lo = _fit_cold_bcf_chains(1e-4)
        assert init_tau_arr[0, 0] == 10.0
        np.testing.assert_allclose(
            m_hi.mu_hat_train[:, 0], m_lo.mu_hat_train[:, 0], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            m_hi.tau_hat_train[:, 0], m_lo.tau_hat_train[:, 0], rtol=0, atol=1e-12
        )
        assert not np.allclose(m_hi.mu_hat_train[:, 1], m_lo.mu_hat_train[:, 1])
        assert not np.allclose(m_hi.tau_hat_train[:, 1], m_lo.tau_hat_train[:, 1])
        np.testing.assert_allclose(
            m_hi.mu_hat_train[:, 2], m_lo.mu_hat_train[:, 2], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            m_hi.tau_hat_train[:, 2], m_lo.tau_hat_train[:, 2], rtol=0, atol=1e-12
        )

    def test_bcf_preprocessing_and_validation(self):
        import warnings
        import pandas as pd

        rng = np.random.default_rng(461)
        n = 100
        idx = np.arange(n)
        x = rng.uniform(size=n)
        Z = (idx % 2).astype(float)
        pi = np.full(n, 0.5)
        colors = np.array(["blue", "green", "red"])[idx % 3]
        y = x + (colors == "red") + 1.5 * Z + 0.05 * rng.standard_normal(n)

        # 1. String (str & object) and 1-level categorical DataFrames
        df_cat = pd.DataFrame({"x": x, "color": pd.Categorical(colors)})
        m_cat = BCFModel()
        m_cat.sample(
            X_train=df_cat,
            Z_train=Z,
            y_train=y,
            propensity_train=pi,
            num_gfr=3,
            num_burnin=0,
            num_mcmc=5,
            general_params={"random_seed": 5},
            prognostic_forest_params={"num_trees": 10},
            treatment_effect_forest_params={"num_trees": 5},
        )
        for dtype in ("str", "object"):
            df_s = pd.DataFrame({"x": x, "color": pd.Series(colors, dtype=dtype)})
            m_s = BCFModel()
            m_s.sample(
                X_train=df_s,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                num_gfr=3,
                num_burnin=0,
                num_mcmc=5,
                general_params={"random_seed": 5},
                prognostic_forest_params={"num_trees": 10},
                treatment_effect_forest_params={"num_trees": 5},
            )
            np.testing.assert_allclose(
                m_s.tau_hat_train, m_cat.tau_hat_train, rtol=0, atol=1e-12
            )
            with pytest.raises(ValueError, match="fit on a dataframe"):
                m_s.predict(X=np.column_stack([x, idx % 3]), Z=Z, propensity=pi)

        df_one = pd.DataFrame({"x": x, "only": pd.Categorical(["same"] * n)})
        m_one = BCFModel()
        m_one.sample(
            X_train=df_one,
            Z_train=Z,
            y_train=y,
            propensity_train=pi,
            num_gfr=3,
            num_burnin=0,
            num_mcmc=5,
            general_params={"random_seed": 6},
            prognostic_forest_params={"num_trees": 10},
            treatment_effect_forest_params={"num_trees": 5},
        )
        assert np.all(np.isfinite(m_one.y_hat_train))

        # 2. Two-valued non-integer/negative covariates in GFR (exact 1-tree cutpoint check)
        for low_val, high_val in ((0.2, 0.7), (-1.6, 0.6)):
            X_two = np.where(idx < n // 2, low_val, high_val).reshape(-1, 1)
            y_two = np.where(idx < n // 2, -5.0, 5.0) * Z
            m_two = BCFModel()
            m_two.sample(
                X_train=X_two,
                Z_train=Z,
                y_train=y_two,
                propensity_train=pi,
                num_gfr=1,
                num_burnin=0,
                num_mcmc=0,
                general_params={
                    "keep_gfr": True,
                    "propensity_covariate": "none",
                },
                prognostic_forest_params={"num_trees": 1, "alpha": 1e-12},
                treatment_effect_forest_params={
                    "num_trees": 1,
                    "max_depth": 1,
                    "min_samples_leaf": 1,
                    "sample_intercept": False,
                },
            )
            assert not m_two.forest_container_tau.is_leaf_node(0, 0, 0)
            assert m_two.forest_container_tau.node_split_threshold(
                0, 0, 0
            ) == pytest.approx(low_val, abs=1e-12)

        # 3. Upfront validation errors (with is_sampled() == False)
        X_num = np.column_stack([x, (idx % 3).astype(float)])
        with pytest.raises(ValueError, match="y_train must be a 1-dimensional"):
            BCFModel().sample(X_train=X_num, Z_train=Z, y_train=np.column_stack([y, y]))
        with pytest.raises(ValueError, match="y_train is constant"):
            BCFModel().sample(X_train=X_num, Z_train=Z, y_train=np.ones(n))

        m_no_z = BCFModel()
        with pytest.raises(ValueError, match="Z_test must be provided"):
            m_no_z.sample(X_train=X_num, Z_train=Z, y_train=y, X_test=X_num[:10])
        assert not m_no_z.is_sampled()

        m_no_rfx = BCFModel()
        with pytest.raises(ValueError, match="rfx_group_ids_test must be provided"):
            m_no_rfx.sample(
                X_train=X_num,
                Z_train=Z,
                y_train=y,
                X_test=X_num[:10],
                Z_test=Z[:10],
                rfx_group_ids_train=idx % 3,
                random_effects_params={"model_spec": "intercept_only"},
            )
        assert not m_no_rfx.is_sampled()

        m_no_pi = BCFModel()
        with pytest.raises(ValueError, match="propensity_test must be provided"):
            m_no_pi.sample(
                X_train=X_num,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                X_test=X_num[:10],
                Z_test=Z[:10],
            )
        assert not m_no_pi.is_sampled()

        # When propensity_covariate == 'none', propensity_test is not required
        m_pi_none = BCFModel()
        m_pi_none.sample(
            X_train=X_num,
            Z_train=Z,
            y_train=y,
            propensity_train=pi,
            X_test=X_num[:10],
            Z_test=Z[:10],
            num_gfr=2,
            num_burnin=0,
            num_mcmc=2,
            general_params={"propensity_covariate": "none"},
            prognostic_forest_params={"num_trees": 5},
            treatment_effect_forest_params={"num_trees": 5},
        )
        assert m_pi_none.is_sampled()

    def test_bcf_probit_tau0_and_cloglog_rejection(self):
        import pytest
        from stochtree import OutcomeModel

        rng = np.random.default_rng(42)
        n = 400
        X = rng.uniform(-1.0, 1.0, size=(n, 2))
        Z = rng.binomial(1, 0.5, size=n).astype(float)
        pi = np.full(n, 0.5)
        # Probit DGP with no treatment effect heterogeneity on the probit scale (tau = +1.4)
        latent = -0.5 + 0.4 * X[:, 0] + 1.4 * Z + rng.standard_normal(n)
        y = (latent > 0.0).astype(float)

        # 1. cloglog-rfx-bcf (#461): BCFModel rejects cloglog link cleanly
        for outcome_type in ("binary", "ordinal"):
            with pytest.raises(ValueError, match="cloglog"):
                BCFModel().sample(
                    X_train=X[:30],
                    Z_train=Z[:30],
                    y_train=y[:30],
                    propensity_train=pi[:30],
                    num_gfr=2,
                    num_mcmc=2,
                    general_params={
                        "outcome_model": OutcomeModel(
                            outcome=outcome_type, link="cloglog"
                        )
                    },
                )

        # 2. bcf-probit-tau0 (#461): exact 1-step equivalence between two warm-start states
        # that carry the same total CATE (c0 = 3.5) either in tau_0 (State A: tau(x)=0, tau_0=c0)
        # or in the tau(x) root (State B: tau(x)=c0, tau_0=0). Iff Z * tau_0 is included in
        # eta_pred, both states produce identical latent probit draws z and identical mu_hat
        # draws (to 1e-12), while their 1-step conjugate tau_0 draws differ by exact
        # c0 * n_treated / (n_treated + 1 / tau_0_prior_var) to 1e-12.
        n_prob = 40
        X_prob = rng.uniform(-1.0, 1.0, size=(n_prob, 2))
        Z_prob = np.tile([0.0, 1.0], n_prob // 2)
        pi_prob = np.full(n_prob, 0.5)
        y_prob = (0.3 * X_prob[:, 0] + 1.2 * Z_prob > 0.0).astype(float)
        c0 = 3.5
        tau0_prior_var = 2.0
        n_treated = float(np.sum(Z_prob))
        probit_pair_seed = int(np.random.default_rng().integers(1, 1_000_000))

        def _make_probit_state(tau_root_val: float, tau0_val: float) -> str:
            m = BCFModel()
            with pytest.warns(UserWarning, match="Global error variance"):
                m.sample(
                    X_train=X_prob,
                    Z_train=Z_prob,
                    y_train=y_prob,
                    propensity_train=pi_prob,
                    num_gfr=0,
                    num_burnin=0,
                    num_mcmc=1,
                    general_params={
                        "propensity_covariate": "none",
                        "adaptive_coding": False,
                        "outcome_model": OutcomeModel(outcome="binary", link="probit"),
                    },
                    prognostic_forest_params={
                        "num_trees": 5,
                        "alpha": 1e-12,
                        "sample_sigma2_leaf": False,
                        "sigma2_leaf_init": 0.2,
                    },
                    treatment_effect_forest_params={
                        "num_trees": 1,
                        "alpha": 1e-12,
                        "sample_intercept": True,
                        "tau_0_prior_var": tau0_prior_var,
                        "sample_sigma2_leaf": False,
                        "sigma2_leaf_init": 0.2,
                    },
                )
            m.forest_container_mu.set_root_leaves(0, 0.0)
            m.forest_container_tau.set_root_leaves(0, tau_root_val)
            m.tau_0_samples[0, 0] = tau0_val
            return m.to_json()

        def _run_probit_step(prev_js: str) -> BCFModel:
            m = BCFModel()
            with pytest.warns(UserWarning, match="Global error variance"):
                m.sample(
                    X_train=X_prob,
                    Z_train=Z_prob,
                    y_train=y_prob,
                    propensity_train=pi_prob,
                    num_gfr=0,
                    num_burnin=0,
                    num_mcmc=1,
                    previous_model_json=prev_js,
                    previous_model_warmstart_sample_num=0,
                    general_params={
                        "random_seed": probit_pair_seed,
                        "propensity_covariate": "none",
                        "adaptive_coding": False,
                        "outcome_model": OutcomeModel(outcome="binary", link="probit"),
                    },
                    prognostic_forest_params={
                        "num_trees": 5,
                        "min_samples_leaf": 2,
                        "sample_sigma2_leaf": False,
                        "sigma2_leaf_init": 0.2,
                    },
                    treatment_effect_forest_params={
                        "num_trees": 1,
                        "min_samples_leaf": 2,
                        "sample_intercept": True,
                        "tau_0_prior_var": tau0_prior_var,
                        "sample_sigma2_leaf": False,
                        "sigma2_leaf_init": 0.2,
                    },
                )
            return m

        step_a = _run_probit_step(_make_probit_state(0.0, c0))
        step_b = _run_probit_step(_make_probit_state(c0, 0.0))
        np.testing.assert_allclose(
            step_a.mu_hat_train, step_b.mu_hat_train, rtol=0, atol=1e-12
        )
        expected_tau0_shift = c0 * n_treated / (n_treated + 1.0 / tau0_prior_var)
        np.testing.assert_allclose(
            step_a.tau_0_samples[0, 0] - step_b.tau_0_samples[0, 0],
            expected_tau0_shift,
            rtol=0,
            atol=1e-12,
        )

    def test_bcf_multichain_keep_burnin_and_json_string_list(self):
        rng = np.random.default_rng(461)
        n = 60
        X = rng.uniform(size=(n, 3))
        pi = np.full(n, 0.5)
        Z = rng.binomial(1, pi).astype(float)
        y = 1.5 * X[:, 0] + 2.0 * Z * X[:, 1] + 0.2 * rng.standard_normal(n)

        # 1. bcf-keep-burnin-chains (#461): num_burnin * num_chains draws retained
        m_kb = BCFModel()
        m_kb.sample(
            X_train=X,
            Z_train=Z,
            y_train=y,
            propensity_train=pi,
            num_gfr=2,
            num_burnin=4,
            num_mcmc=5,
            general_params={
                "random_seed": 1,
                "keep_gfr": False,
                "keep_burnin": True,
                "num_chains": 2,
            },
            prognostic_forest_params={"num_trees": 10},
            treatment_effect_forest_params={"num_trees": 5},
        )
        assert m_kb.num_samples == 18
        assert m_kb.y_hat_train.shape == (n, 18)
        assert m_kb.tau_hat_train.shape == (n, 18)

        # 2. bcf-json-string-list (#461): adaptive_coding + sample_sigma2_leaf on tau forest
        models = []
        for seed in (11, 12):
            m = BCFModel()
            m.sample(
                X_train=X,
                Z_train=Z,
                y_train=y,
                propensity_train=pi,
                num_gfr=0,
                num_burnin=2,
                num_mcmc=5,
                general_params={"random_seed": seed, "adaptive_coding": True},
                prognostic_forest_params={"num_trees": 10},
                treatment_effect_forest_params={
                    "num_trees": 5,
                    "sample_sigma2_leaf": True,
                },
            )
            models.append(m)

        combined = BCFModel()
        combined.from_json_string_list([m.to_json() for m in models])
        assert isinstance(combined.sample_sigma2_leaf_tau, (bool, np.bool_))
        assert bool(combined.sample_sigma2_leaf_tau) is True
        np.testing.assert_allclose(
            combined.extract_parameter("sigma2_leaf_tau"),
            np.concatenate([m.leaf_scale_tau_samples for m in models]),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            combined.extract_parameter("adaptive_coding"),
            np.column_stack([m.extract_parameter("adaptive_coding") for m in models]),
            rtol=1e-12,
            atol=1e-12,
        )
        preds_comb = combined.predict(X=X[:8], Z=Z[:8], propensity=pi[:8])
        preds_parts = [m.predict(X=X[:8], Z=Z[:8], propensity=pi[:8]) for m in models]
        np.testing.assert_allclose(
            preds_comb["tau_hat"],
            np.column_stack([p["tau_hat"] for p in preds_parts]),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            preds_comb["y_hat"],
            np.column_stack([p["y_hat"] for p in preds_parts]),
            rtol=1e-12,
            atol=1e-12,
        )
        reloaded = BCFModel()
        reloaded.from_json(combined.to_json())
        np.testing.assert_allclose(
            reloaded.predict(X=X[:8], Z=Z[:8], propensity=pi[:8])["y_hat"],
            preds_comb["y_hat"],
            rtol=1e-12,
            atol=1e-12,
        )
