import numpy as np
import pytest

from stochtree import BARTModel, BCFModel, OutcomeModel


def make_bart_data(n=100, p=5, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, p))
    y = np.sin(X[:, 0] * np.pi) + rng.normal(0, 0.1, n)
    n_train = int(0.8 * n)
    return X[:n_train], y[:n_train], X[n_train:], n_train, n - n_train


def make_bcf_data(n=100, p=5, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, p))
    pi_X = 0.25 + 0.5 * X[:, 0]
    Z = rng.binomial(1, pi_X, n).astype(float)
    y = pi_X * 5 + X[:, 1] * 2 * Z + rng.normal(0, 1, n)
    n_train = int(0.8 * n)
    return (
        X[:n_train], Z[:n_train], y[:n_train], pi_X[:n_train],
        X[n_train:], Z[n_train:], pi_X[n_train:],
        n_train, n - n_train,
    )


class TestBARTObservationWeights:
    def test_uniform_weights_match_no_weights(self):
        """Uniform weights of 1.0 should produce identical predictions to no weights."""
        X_train, y_train, X_test, n_train, n_test = make_bart_data()
        kwargs = dict(
            X_train=X_train, y_train=y_train, X_test=X_test,
            num_gfr=0, num_burnin=0, num_mcmc=10,
            general_params={"random_seed": 1},
        )
        m1 = BARTModel()
        m1.sample(**kwargs)

        m2 = BARTModel()
        m2.sample(**kwargs, observation_weights=np.ones(n_train))

        np.testing.assert_array_equal(m1.y_hat_train, m2.y_hat_train)
        np.testing.assert_array_equal(m1.y_hat_test, m2.y_hat_test)

    def test_nonuniform_weights_output_shape(self):
        """Non-uniform weights: output shapes are correct."""
        X_train, y_train, X_test, n_train, n_test = make_bart_data()
        rng = np.random.default_rng(0)
        weights = rng.uniform(0.5, 2.0, n_train)
        num_mcmc = 10

        m = BARTModel()
        m.sample(
            X_train=X_train, y_train=y_train, X_test=X_test,
            observation_weights=weights,
            num_gfr=0, num_burnin=0, num_mcmc=num_mcmc,
        )
        assert m.y_hat_train.shape == (n_train, num_mcmc)
        assert m.y_hat_test.shape == (n_test, num_mcmc)

    def test_zero_weights_prior_mode(self):
        """All-zero weights with num_gfr=0 samples finite prior draws (requiring fixed or proper sigma2 prior)."""
        X_train, y_train, _, n_train, _ = make_bart_data()
        num_mcmc = 10

        # Default improper IG(0, 0) prior on sigma2 must raise when all weights are zero
        with pytest.raises(ValueError, match="improper"):
            BARTModel().sample(
                X_train=X_train, y_train=y_train,
                observation_weights=np.zeros(n_train),
                num_gfr=0, num_burnin=0, num_mcmc=num_mcmc,
            )

        # Fixed sigma2 (sample_sigma2_global=False) produces finite prior draws
        m_fixed = BARTModel()
        m_fixed.sample(
            X_train=X_train, y_train=y_train,
            observation_weights=np.zeros(n_train),
            num_gfr=0, num_burnin=0, num_mcmc=num_mcmc,
            general_params={"sample_sigma2_global": False, "random_seed": 1},
        )
        assert m_fixed.y_hat_train.shape == (n_train, num_mcmc)
        assert np.all(np.isfinite(m_fixed.y_hat_train))

        # Proper sigma2 prior samples sigma2 from IG(a, b) without n/2 inflation
        m_proper = BARTModel()
        m_proper.sample(
            X_train=X_train, y_train=y_train,
            observation_weights=np.zeros(n_train),
            num_gfr=0, num_burnin=0, num_mcmc=200,
            general_params={
                "standardize": False,
                "sample_sigma2_global": True,
                "sigma2_global_shape": 4.0,
                "sigma2_global_scale": 8.0,
                "random_seed": 2,
            },
        )
        assert np.all(np.isfinite(m_proper.y_hat_train))
        assert np.all(np.isfinite(m_proper.global_var_samples))
        # Under IG(4, 8), E[1/sigma2] = 4/8 = 0.5 (would be (4 + 40)/8 = 5.5 if n/2 were added)
        assert abs(np.mean(1.0 / m_proper.global_var_samples) - 0.5) < 0.15

    def test_precision_weight_direction_and_constant_scaling(self):
        """Higher weights increase influence (precision weights) and constant weight c rescales sigma2 by c."""
        rng = np.random.default_rng(0)
        n = 120
        X = rng.uniform(0, 1, (n, 2))
        first = np.arange(n) < (n // 2)
        y = np.where(first, 0.0, 10.0) + rng.normal(0, 0.5, n)
        w = np.where(first, 100.0, 1.0)

        m = BARTModel()
        m.sample(
            X_train=X, y_train=y,
            observation_weights=w,
            num_gfr=0, num_burnin=100, num_mcmc=100,
            general_params={"random_seed": 1},
            mean_forest_params={"num_trees": 1, "alpha": 1e-9},
        )
        prec_mean = np.average(y, weights=w)
        assert abs(m.y_hat_train.mean() - prec_mean) < 0.5

        # Constant weights c = 100 rescale global sigma2 by exact c and leave y_hat invariant
        c_scale = 100.0
        f = 5.0 * X[:, 0]
        y_reg = f + rng.normal(0, 1.0, n)
        pair_seed_scale = int(np.random.default_rng().integers(1, 1_000_000))
        m1 = BARTModel()
        m1.sample(
            X_train=X, y_train=y_reg,
            observation_weights=np.ones(n),
            num_gfr=0, num_burnin=0, num_mcmc=5,
            general_params={
                "standardize": False,
                "sigma2_init": 1.5,
                "random_seed": pair_seed_scale,
            },
        )
        m100 = BARTModel()
        m100.sample(
            X_train=X, y_train=y_reg,
            observation_weights=np.full(n, c_scale),
            num_gfr=0, num_burnin=0, num_mcmc=5,
            general_params={
                "standardize": False,
                "sigma2_init": c_scale * 1.5,
                "random_seed": pair_seed_scale,
            },
        )
        np.testing.assert_allclose(m100.y_hat_train, m1.y_hat_train, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            m100.global_var_samples, c_scale * m1.global_var_samples, rtol=0, atol=1e-12
        )

        # Partial-zero weights completely ignore zero-weight outlier rows when priors and mean match
        w_partial = np.ones(n)
        w_partial[:10] = 0.0
        y_base = y_reg.copy()
        y_base[:10] = 0.0
        y_corrupt = y_base.copy()
        y_corrupt[:5] = 1e6
        y_corrupt[5:10] = -1e6
        pair_seed_zero = int(np.random.default_rng().integers(1, 1_000_000))
        m_base = BARTModel()
        m_base.sample(
            X_train=X, y_train=y_base,
            observation_weights=w_partial,
            num_gfr=0, num_burnin=0, num_mcmc=5,
            general_params={
                "standardize": False,
                "sigma2_init": 1.0,
                "random_seed": pair_seed_zero,
            },
            mean_forest_params={"sigma2_leaf_init": 0.05, "sigma2_leaf_scale": 0.05},
        )
        m_partial = BARTModel()
        m_partial.sample(
            X_train=X, y_train=y_corrupt,
            observation_weights=w_partial,
            num_gfr=0, num_burnin=0, num_mcmc=5,
            general_params={
                "standardize": False,
                "sigma2_init": 1.0,
                "random_seed": pair_seed_zero,
            },
            mean_forest_params={"sigma2_leaf_init": 0.05, "sigma2_leaf_scale": 0.05},
        )
        np.testing.assert_allclose(
            m_partial.y_hat_train, m_base.y_hat_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            m_partial.global_var_samples, m_base.global_var_samples, rtol=0, atol=1e-12
        )

    def test_probit_and_rfx_observation_weights(self):
        """Probit latent draws and random effects respect observation_weights."""
        rng = np.random.default_rng(11)
        n = 120
        X = rng.uniform(0, 1, (n, 2))
        first = np.arange(n) < (n // 2)
        y_bin = np.where(first, 1.0, 0.0)

        # Under z_i ~ N(eta, 1/w_i), exact posterior mode for w=(25, 1) has Phi(eta*) ≈ 0.604
        # and for w=(1, 25) has Phi(eta*) ≈ 0.396 (vs 0.500 unweighted).
        m_prob_hi = BARTModel()
        m_prob_hi.sample(
            X_train=X, y_train=y_bin,
            observation_weights=np.where(first, 25.0, 1.0),
            num_gfr=0, num_burnin=100, num_mcmc=100,
            general_params={
                "outcome_model": OutcomeModel(outcome="binary", link="probit"),
                "sample_sigma2_global": False,
                "random_seed": 5,
            },
            mean_forest_params={"num_trees": 1, "alpha": 1e-9, "sample_sigma2_leaf": False},
        )
        probs_hi = m_prob_hi.predict(X=X, type="mean", scale="probability", terms="y_hat")
        assert abs(np.mean(probs_hi) - 0.604) < 0.04

        m_prob_lo = BARTModel()
        m_prob_lo.sample(
            X_train=X, y_train=y_bin,
            observation_weights=np.where(first, 1.0, 25.0),
            num_gfr=0, num_burnin=100, num_mcmc=100,
            general_params={
                "outcome_model": OutcomeModel(outcome="binary", link="probit"),
                "sample_sigma2_global": False,
                "random_seed": 5,
            },
            mean_forest_params={"num_trees": 1, "alpha": 1e-9, "sample_sigma2_leaf": False},
        )
        probs_lo = m_prob_lo.predict(X=X, type="mean", scale="probability", terms="y_hat")
        assert abs(np.mean(probs_lo) - 0.396) < 0.04

        # Probit all-zero weights works cleanly without explicit sample_sigma2_global=False
        m_prob_zero = BARTModel()
        with pytest.warns(UserWarning, match="Global error variance"):
            m_prob_zero.sample(
                X_train=X, y_train=y_bin,
                observation_weights=np.zeros(n),
                num_gfr=0, num_burnin=0, num_mcmc=10,
                general_params={"outcome_model": OutcomeModel(outcome="binary", link="probit")},
            )
        assert np.all(np.isfinite(m_prob_zero.y_hat_train))

        # Random effects respect observation weights
        group_ids = np.tile([0, 1], n // 2)
        y_rfx = np.where(first, 0.0, 10.0) + rng.normal(0, 0.2, n)
        m_rfx = BARTModel()
        m_rfx.sample(
            X_train=X, y_train=y_rfx,
            rfx_group_ids_train=group_ids,
            observation_weights=np.where(first, 100.0, 1.0),
            num_gfr=0, num_burnin=100, num_mcmc=100,
            general_params={"standardize": False, "random_seed": 6},
            mean_forest_params={"num_trees": 1, "alpha": 1e-9},
            random_effects_params={"model_spec": "intercept_only"},
        )
        preds_rfx = m_rfx.predict(X=X, rfx_group_ids=group_ids, type="mean", terms="y_hat")
        assert np.mean(preds_rfx) < 1.5

    def test_invalid_type_raises(self):
        X_train, y_train, _, n_train, _ = make_bart_data()
        with pytest.raises(ValueError, match="numpy array"):
            BARTModel().sample(
                X_train=X_train, y_train=y_train,
                observation_weights=list(np.ones(n_train)),
                num_gfr=0, num_burnin=0, num_mcmc=5,
            )

    def test_2d_weights_raises(self):
        X_train, y_train, _, n_train, _ = make_bart_data()
        with pytest.raises(ValueError, match="1-dimensional"):
            BARTModel().sample(
                X_train=X_train, y_train=y_train,
                observation_weights=np.ones((n_train, 2)),
                num_gfr=0, num_burnin=0, num_mcmc=5,
            )

    def test_negative_weights_raises(self):
        X_train, y_train, _, n_train, _ = make_bart_data()
        weights = np.ones(n_train)
        weights[0] = -1.0
        with pytest.raises(ValueError, match="negative"):
            BARTModel().sample(
                X_train=X_train, y_train=y_train,
                observation_weights=weights,
                num_gfr=0, num_burnin=0, num_mcmc=5,
            )

    def test_all_zero_with_gfr_raises(self):
        X_train, y_train, _, n_train, _ = make_bart_data()
        with pytest.raises(ValueError, match="num_gfr"):
            BARTModel().sample(
                X_train=X_train, y_train=y_train,
                observation_weights=np.zeros(n_train),
                num_gfr=5, num_burnin=0, num_mcmc=10,
            )

    def test_cloglog_raises(self):
        rng = np.random.default_rng(0)
        n = 50
        X = rng.uniform(0, 1, (n, 3))
        y = rng.choice([1, 2, 3], n).astype(float)
        with pytest.raises(ValueError, match="cloglog"):
            BARTModel().sample(
                X_train=X, y_train=y,
                observation_weights=np.ones(n),
                num_gfr=0, num_burnin=0, num_mcmc=5,
                general_params={"outcome_model": OutcomeModel(outcome="ordinal", link="cloglog")},
            )

    def test_variance_forest_warns(self):
        X_train, y_train, _, n_train, _ = make_bart_data()
        with pytest.warns(UserWarning, match="variance forest"):
            BARTModel().sample(
                X_train=X_train, y_train=y_train,
                observation_weights=np.ones(n_train),
                num_gfr=0, num_burnin=0, num_mcmc=5,
                variance_forest_params={"num_trees": 5},
            )


class TestBCFObservationWeights:
    def test_uniform_weights_match_no_weights(self):
        """Uniform weights of 1.0 should produce identical predictions to no weights."""
        X_train, Z_train, y_train, pi_train, X_test, Z_test, pi_test, n_train, _ = make_bcf_data()
        kwargs = dict(
            X_train=X_train, Z_train=Z_train, y_train=y_train,
            propensity_train=pi_train, X_test=X_test, Z_test=Z_test, propensity_test=pi_test,
            num_gfr=0, num_burnin=0, num_mcmc=10,
            general_params={"random_seed": 1},
        )
        m1 = BCFModel()
        m1.sample(**kwargs)

        m2 = BCFModel()
        m2.sample(**kwargs, observation_weights=np.ones(n_train))

        np.testing.assert_array_equal(m1.y_hat_train, m2.y_hat_train)
        np.testing.assert_array_equal(m1.tau_hat_train, m2.tau_hat_train)

    def test_nonuniform_weights_output_shape(self):
        X_train, Z_train, y_train, pi_train, X_test, Z_test, pi_test, n_train, n_test = make_bcf_data()
        rng = np.random.default_rng(0)
        weights = rng.uniform(0.5, 2.0, n_train)
        num_mcmc = 10

        m = BCFModel()
        m.sample(
            X_train=X_train, Z_train=Z_train, y_train=y_train,
            propensity_train=pi_train, X_test=X_test, Z_test=Z_test, propensity_test=pi_test,
            observation_weights=weights,
            num_gfr=0, num_burnin=0, num_mcmc=num_mcmc,
        )
        assert m.y_hat_train.shape == (n_train, num_mcmc)
        assert m.tau_hat_train.shape == (n_train, num_mcmc)
        assert m.y_hat_test.shape == (n_test, num_mcmc)
        assert m.tau_hat_test.shape == (n_test, num_mcmc)

    def test_negative_weights_raises(self):
        X_train, Z_train, y_train, pi_train, _, _, _, n_train, _ = make_bcf_data()
        weights = np.ones(n_train)
        weights[0] = -1.0
        with pytest.raises(ValueError, match="negative"):
            BCFModel().sample(
                X_train=X_train, Z_train=Z_train, y_train=y_train,
                propensity_train=pi_train,
                observation_weights=weights,
                num_gfr=0, num_burnin=0, num_mcmc=5,
            )

    def test_all_zero_with_gfr_raises(self):
        X_train, Z_train, y_train, pi_train, _, _, _, n_train, _ = make_bcf_data()
        with pytest.raises(ValueError, match="num_gfr"):
            BCFModel().sample(
                X_train=X_train, Z_train=Z_train, y_train=y_train,
                propensity_train=pi_train,
                observation_weights=np.zeros(n_train),
                num_gfr=5, num_burnin=0, num_mcmc=10,
            )

    def test_cloglog_raises(self):
        X_train, Z_train, y_train, pi_train, _, _, _, n_train, _ = make_bcf_data()
        with pytest.raises(ValueError, match="cloglog"):
            BCFModel().sample(
                X_train=X_train, Z_train=Z_train, y_train=y_train,
                propensity_train=pi_train,
                observation_weights=np.ones(n_train),
                num_gfr=0, num_burnin=0, num_mcmc=5,
                general_params={"outcome_model": OutcomeModel(outcome="binary", link="cloglog")},
            )

    def test_constant_weights_and_zero_weights_bcf(self):
        """BCF constant weights rescale global sigma2 by exact c and preserve predictions, and all-zero weights sample prior."""
        X_train, Z_train, y_train, pi_train, _, _, _, n_train, _ = make_bcf_data(n=80, seed=9)
        c_scale = 100.0
        pair_seed = int(np.random.default_rng().integers(1, 1_000_000))
        m1 = BCFModel()
        m1.sample(
            X_train=X_train, Z_train=Z_train, y_train=y_train, propensity_train=pi_train,
            observation_weights=np.ones(n_train),
            num_gfr=0, num_burnin=0, num_mcmc=5,
            general_params={
                "standardize": False,
                "sigma2_global_init": 1.5,
                "adaptive_coding": True,
                "random_seed": pair_seed,
            },
        )
        m100 = BCFModel()
        m100.sample(
            X_train=X_train, Z_train=Z_train, y_train=y_train, propensity_train=pi_train,
            observation_weights=np.full(n_train, c_scale),
            num_gfr=0, num_burnin=0, num_mcmc=5,
            general_params={
                "standardize": False,
                "sigma2_global_init": c_scale * 1.5,
                "adaptive_coding": True,
                "random_seed": pair_seed,
            },
        )
        np.testing.assert_allclose(m100.y_hat_train, m1.y_hat_train, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m100.tau_hat_train, m1.tau_hat_train, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            m100.global_var_samples, c_scale * m1.global_var_samples, rtol=1e-12, atol=1e-12
        )

        m_zero = BCFModel()
        m_zero.sample(
            X_train=X_train, Z_train=Z_train, y_train=y_train, propensity_train=pi_train,
            observation_weights=np.zeros(n_train),
            num_gfr=0, num_burnin=0, num_mcmc=10,
            general_params={"sample_sigma2_global": False, "adaptive_coding": True, "random_seed": 8},
        )
        assert np.all(np.isfinite(m_zero.y_hat_train))
        assert np.all(np.isfinite(m_zero.tau_hat_train))

    def test_noncontiguous_observation_weights_bart_and_bcf(self):
        """Column slices, negative-stride slices, and read-only views match contiguous copies bit-for-bit."""
        X_train, Z_train, y_train, pi_train, _, _, _, n_train, _ = make_bcf_data(n=100, seed=12)
        rng = np.random.default_rng(12)
        w_base = rng.uniform(0.5, 2.5, n_train)

        # Column of a 2-D matrix (non-unit positive stride)
        mat = np.column_stack([X_train, y_train, w_base])
        w_col = mat[:, -1]
        # Reversed slice of reversed array (negative stride)
        w_neg = np.ascontiguousarray(w_base[::-1])[::-1]
        # Read-only view
        w_ro = w_base.copy()
        w_ro.setflags(write=False)
        assert not w_col.flags.c_contiguous
        assert not w_neg.flags.c_contiguous
        assert not w_ro.flags.writeable

        # BART
        bart_ref = BARTModel()
        bart_ref.sample(
            X_train=X_train, y_train=y_train,
            observation_weights=w_base.copy(),
            num_gfr=3, num_burnin=5, num_mcmc=10,
            general_params={"random_seed": 21},
        )
        for w_view in (w_col, w_neg, w_ro):
            m = BARTModel()
            m.sample(
                X_train=X_train, y_train=y_train,
                observation_weights=w_view,
                num_gfr=3, num_burnin=5, num_mcmc=10,
                general_params={"random_seed": 21},
            )
            np.testing.assert_array_equal(m.y_hat_train, bart_ref.y_hat_train)
            np.testing.assert_array_equal(m.global_var_samples, bart_ref.global_var_samples)

        # BCF
        bcf_ref = BCFModel()
        bcf_ref.sample(
            X_train=X_train, Z_train=Z_train, y_train=y_train, propensity_train=pi_train,
            observation_weights=w_base.copy(),
            num_gfr=3, num_burnin=5, num_mcmc=10,
            general_params={"random_seed": 22},
        )
        for w_view in (w_col, w_neg, w_ro):
            m = BCFModel()
            m.sample(
                X_train=X_train, Z_train=Z_train, y_train=y_train, propensity_train=pi_train,
                observation_weights=w_view,
                num_gfr=3, num_burnin=5, num_mcmc=10,
                general_params={"random_seed": 22},
            )
            np.testing.assert_array_equal(m.y_hat_train, bcf_ref.y_hat_train)
            np.testing.assert_array_equal(m.tau_hat_train, bcf_ref.tau_hat_train)
            np.testing.assert_array_equal(m.global_var_samples, bcf_ref.global_var_samples)
