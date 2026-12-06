import pickle
import numpy as np
import pytest
from scipy import sparse
from sklearn.model_selection import cross_val_score

from stochtree import StochTreeBARTRegressor, StochTreeBARTBinaryClassifier


@pytest.fixture
def regression_test_data():
    rng = np.random.default_rng(42)
    n, p = 200, 5
    X = rng.uniform(low=0.,high=1.,size=(n,p))
    y = X[:,0] * 2 + rng.standard_normal(n)
    return X, y


@pytest.fixture
def binary_classification_test_data():
    rng = np.random.default_rng(42)
    n, p = 200, 5
    X = rng.uniform(low=0.,high=1.,size=(n,p))
    Z = X[:,0] * 2 - 1 + rng.standard_normal(n)
    y = 1 * (Z > 0)
    return X, y


@pytest.fixture
def multiclass_classification_test_data():
    rng = np.random.default_rng(42)
    n, p = 200, 5
    X = rng.uniform(low=0.,high=1.,size=(n,p))
    Z = X[:,0] * 2 - 1 + rng.standard_normal(n)
    y = 1 * (Z > -0.333) + 1 * (Z > 0.333)
    return X, y


class TestSklearnRegressor:
    def test_fit_predict(self, regression_test_data):
        X, y = regression_test_data
        est = StochTreeBARTRegressor()
        est.fit(X, y)
        preds = est.predict(X)
        assert preds.shape == y.shape
        with pytest.raises(ValueError):
            est.fit(X, y[:10])
        with pytest.raises(TypeError):
            est.fit(sparse.csr_matrix(X), y)

    def test_cv(self, regression_test_data):
        X, y = regression_test_data
        est = StochTreeBARTRegressor()
        cross_val_score(est, X, y, cv=3)

    def test_serialization(self, regression_test_data):
        X, y = regression_test_data
        est = StochTreeBARTRegressor()
        est.fit(X, y)
        preds = est.predict(X)
        buffer = pickle.dumps(est)
        est_reload = pickle.loads(buffer)
        preds_reload = est_reload.predict(X)
        np.testing.assert_allclose(preds, preds_reload)

    def test_rfx_group_ids(self, regression_test_data):
        X, y = regression_test_data
        n = X.shape[0]
        group_ids = np.repeat(np.arange(4, dtype=int), n // 4)
        rfx_basis = np.column_stack([np.ones(n), X[:, 1]])

        est_int = StochTreeBARTRegressor(
            num_gfr=2,
            num_burnin=0,
            num_mcmc=5,
            general_params={"random_seed": 11},
            rfx_params={"model_spec": "intercept_only"},
        )
        est_int.fit(X, y, rfx_group_ids=group_ids)
        assert est_int.rfx_group_ids_.shape == (n,)
        preds_1d = est_int.predict(X, rfx_group_ids=group_ids)
        preds_2d = est_int.predict(X, rfx_group_ids=group_ids.reshape(-1, 1))
        assert preds_1d.shape == (n,)
        np.testing.assert_allclose(preds_1d, preds_2d)
        r2 = est_int.score(X, y, rfx_group_ids=group_ids)
        assert np.isfinite(r2)

        est_custom = StochTreeBARTRegressor(
            num_gfr=2,
            num_burnin=0,
            num_mcmc=5,
            general_params={"random_seed": 11},
            rfx_params={"model_spec": "custom"},
        )
        est_custom.fit(X, y, rfx_group_ids=group_ids, rfx_basis=rfx_basis)
        preds_custom = est_custom.predict(
            X, rfx_group_ids=group_ids, rfx_basis=rfx_basis
        )
        est_reload = pickle.loads(pickle.dumps(est_custom))
        np.testing.assert_allclose(
            preds_custom,
            est_reload.predict(X, rfx_group_ids=group_ids, rfx_basis=rfx_basis),
        )


class TestSklearnClassifier:
    def test_fit_predict(self, binary_classification_test_data, multiclass_classification_test_data):
        X_bin, y_bin = binary_classification_test_data
        X_mult, y_mult = multiclass_classification_test_data
        est = StochTreeBARTBinaryClassifier()
        est.fit(X_bin, y_bin)
        dec = est.decision_function(X_bin)
        probs = est.predict_proba(X_bin)
        preds = est.predict(X_bin)
        assert dec.shape == y_bin.shape
        assert probs.shape == (y_bin.shape[0], 2)
        assert preds.shape == y_bin.shape
        with pytest.raises(ValueError):
            est.fit(X_mult, y_mult)
        with pytest.raises(TypeError):
            est.fit(sparse.csr_matrix(X_bin), y_bin)

    def test_cv(self, binary_classification_test_data):
        X, y = binary_classification_test_data
        est = StochTreeBARTBinaryClassifier()
        cross_val_score(est, X, y, cv=3)

    def test_serialization(self, binary_classification_test_data):
        X, y = binary_classification_test_data
        est = StochTreeBARTBinaryClassifier()
        est.fit(X, y)
        preds = est.predict(X)
        buffer = pickle.dumps(est)
        est_reload = pickle.loads(buffer)
        preds_reload = est_reload.predict(X)
        np.testing.assert_allclose(preds, preds_reload)

    def test_rfx_group_ids(self, binary_classification_test_data):
        X, y = binary_classification_test_data
        n = X.shape[0]
        group_ids = np.repeat(np.arange(4, dtype=int), n // 4)
        rfx_basis = np.column_stack([np.ones(n), X[:, 1]])

        clf = StochTreeBARTBinaryClassifier(
            num_gfr=2,
            num_burnin=0,
            num_mcmc=5,
            general_params={"random_seed": 13},
            rfx_params={"model_spec": "intercept_only"},
        )
        clf.fit(X, y, rfx_group_ids=group_ids)
        assert clf.rfx_group_ids_.shape == (n,)
        dec = clf.decision_function(X, rfx_group_ids=group_ids)
        probs = clf.predict_proba(X, rfx_group_ids=group_ids)
        preds = clf.predict(X, rfx_group_ids=group_ids)
        acc = clf.score(X, y, rfx_group_ids=group_ids)
        assert dec.shape == (n,)
        assert probs.shape == (n, 2)
        assert preds.shape == (n,)
        assert 0.0 <= acc <= 1.0

        clf_custom = StochTreeBARTBinaryClassifier(
            num_gfr=2,
            num_burnin=0,
            num_mcmc=5,
            general_params={"random_seed": 13},
            rfx_params={"model_spec": "custom"},
        )
        clf_custom.fit(X, y, rfx_group_ids=group_ids, rfx_basis=rfx_basis)
        probs_custom = clf_custom.predict_proba(
            X, rfx_group_ids=group_ids, rfx_basis=rfx_basis
        )
        clf_reload = pickle.loads(pickle.dumps(clf_custom))
        np.testing.assert_allclose(
            probs_custom,
            clf_reload.predict_proba(X, rfx_group_ids=group_ids, rfx_basis=rfx_basis),
        )

        reg_1cov_1draw = StochTreeBARTRegressor(
            num_gfr=0,
            num_burnin=0,
            num_mcmc=1,
            general_params={"random_seed": 17},
            mean_forest_params={"num_trees": 10},
        )
        reg_1cov_1draw.fit(X[:, :1], X[:, 0] * 2.0 + 0.1)
        reg_reload = pickle.loads(pickle.dumps(reg_1cov_1draw))
        np.testing.assert_allclose(
            reg_1cov_1draw.predict(X[:, :1]), reg_reload.predict(X[:, :1])
        )
