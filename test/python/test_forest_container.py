import numpy as np
import pytest

from stochtree import (
    Dataset,
    Forest,
    ForestContainer,
    BARTModel,
    compute_forest_leaf_indices,
)
from sklearn.model_selection import train_test_split


class TestPredict:
    def test_constant_leaf_forest_container(self):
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
        num_trees = 10
        output_dim = 1
        forest_dataset = Dataset()
        forest_dataset.add_covariates(X)
        forest_samples = ForestContainer(num_trees, output_dim, True, False)

        # Initialize a forest with constant root predictions
        forest_samples.add_sample(0.0)

        # Split the root of the first tree in the ensemble at X[,1] > 4.0
        # and then split the left leaf of the first tree in the ensemble at X[,2] > 4.0
        forest_samples.add_numeric_split(0, 0, 0, 0, 4.0, -5.0, 5.0)
        forest_samples.add_numeric_split(0, 0, 1, 1, 4.0, -7.5, -2.5)

        # Store the predictions of the "original" forest before modifications
        pred_orig = forest_samples.predict(forest_dataset)

        # Multiply first forest by 2.0
        forest_samples.multiply_forest(0, 2.0)

        # Check that predictions are all double
        pred = forest_samples.predict(forest_dataset)
        pred_expected = pred_orig * 2.0

        # Assertion
        np.testing.assert_almost_equal(pred, pred_expected)

        # Add 1.0 to every tree in first forest
        forest_samples.add_to_forest(0, 1.0)

        # Check that predictions are += num_trees
        pred_expected = pred + num_trees
        pred = forest_samples.predict(forest_dataset)

        # Assertion
        np.testing.assert_almost_equal(pred, pred_expected)

        # Initialize a new forest with constant root predictions
        forest_samples.add_sample(0.0)

        # Split the second forest as the first forest was split
        forest_samples.add_numeric_split(1, 0, 0, 0, 4.0, -5.0, 5.0)
        forest_samples.add_numeric_split(1, 0, 1, 1, 4.0, -7.5, -2.5)

        # Check that predictions are as expected
        pred_expected_new = np.c_[pred_expected, pred_orig]
        pred = forest_samples.predict(forest_dataset)

        # Assertion
        np.testing.assert_almost_equal(pred, pred_expected_new)

        # Combine second forest with the first forest
        forest_samples.combine_forests(np.array([0, 1]))

        # Check that predictions are as expected
        pred_expected_new = np.c_[pred_expected + pred_orig, pred_orig]
        pred = forest_samples.predict(forest_dataset)

        # Assertion
        np.testing.assert_almost_equal(pred, pred_expected_new)

    def test_collapse_forest_container(self):
        # RNG
        rng = np.random.default_rng()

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

        # Create forest dataset
        forest_dataset_test = Dataset()
        forest_dataset_test.add_covariates(X_test)

        # Run BART with 50 MCMC
        num_mcmc = 50
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=0,
            num_burnin=0,
            num_mcmc=num_mcmc,
        )

        # Extract the mean forest container
        mean_forest_container = bart_model.forest_container_mean

        # Predict from the original container
        pred_orig = mean_forest_container.predict(forest_dataset_test)

        # Collapse the container in batches of 5
        batch_size = 5
        mean_forest_container.collapse(batch_size)

        # Predict from the modified container
        pred_new = mean_forest_container.predict(forest_dataset_test)

        # Check that corresponding (sums of) predictions match
        container_inds = np.linspace(start=1, stop=num_mcmc, num=num_mcmc)
        batch_inds = (
            container_inds
            - (
                num_mcmc
                - ((num_mcmc // (num_mcmc // batch_size)) * (num_mcmc // batch_size))
            )
            - 1
        ) // batch_size
        batch_inds = batch_inds.astype(int)
        num_batches = np.max(batch_inds) + 1
        pred_orig_collapsed = np.empty((n_test, num_batches))
        for i in range(num_batches):
            pred_orig_collapsed[:, i] = np.sum(
                pred_orig[:, batch_inds == i], axis=1
            ) / np.sum(batch_inds == i)

        # Assertion
        np.testing.assert_almost_equal(pred_orig_collapsed, pred_new)

        # Run BART with 52 MCMC
        num_mcmc = 52
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=0,
            num_burnin=0,
            num_mcmc=num_mcmc,
        )

        # Extract the mean forest container
        mean_forest_container = bart_model.forest_container_mean

        # Predict from the original container
        pred_orig = mean_forest_container.predict(forest_dataset_test)

        # Collapse the container in batches of 5
        batch_size = 5
        mean_forest_container.collapse(batch_size)

        # Predict from the modified container
        pred_new = mean_forest_container.predict(forest_dataset_test)

        # Check that corresponding (sums of) predictions match
        container_inds = np.linspace(start=1, stop=num_mcmc, num=num_mcmc)
        batch_inds = (
            container_inds
            - (
                num_mcmc
                - ((num_mcmc // (num_mcmc // batch_size)) * (num_mcmc // batch_size))
            )
            - 1
        ) // batch_size
        batch_inds = batch_inds.astype(int)
        num_batches = np.max(batch_inds) + 1
        pred_orig_collapsed = np.empty((n_test, num_batches))
        for i in range(num_batches):
            pred_orig_collapsed[:, i] = np.sum(
                pred_orig[:, batch_inds == i], axis=1
            ) / np.sum(batch_inds == i)

        # Assertion
        np.testing.assert_almost_equal(pred_orig_collapsed, pred_new)

        # Run BART with 5 MCMC
        num_mcmc = 5
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=0,
            num_burnin=0,
            num_mcmc=num_mcmc,
        )

        # Extract the mean forest container
        mean_forest_container = bart_model.forest_container_mean

        # Predict from the original container
        pred_orig = mean_forest_container.predict(forest_dataset_test)

        # Collapse the container in batches of 5
        batch_size = 5
        mean_forest_container.collapse(batch_size)

        # Predict from the modified container
        pred_new = mean_forest_container.predict(forest_dataset_test)

        # Check that corresponding (sums of) predictions match
        num_batches = 1
        pred_orig_collapsed = np.empty((n_test, num_batches))
        pred_orig_collapsed[:, 0] = np.sum(pred_orig, axis=1) / batch_size

        # Assertion
        np.testing.assert_almost_equal(pred_orig_collapsed, pred_new)

        # Run BART with 4 MCMC
        num_mcmc = 4
        bart_model = BARTModel()
        bart_model.sample(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            num_gfr=0,
            num_burnin=0,
            num_mcmc=num_mcmc,
        )

        # Extract the mean forest container
        mean_forest_container = bart_model.forest_container_mean

        # Predict from the original container
        pred_orig = mean_forest_container.predict(forest_dataset_test)

        # Collapse the container in batches of 5
        batch_size = 5
        mean_forest_container.collapse(batch_size)

        # Predict from the modified container
        pred_new = mean_forest_container.predict(forest_dataset_test)

        # Check that corresponding (sums of) predictions match
        pred_orig_collapsed = pred_orig

        # Assertion
        np.testing.assert_almost_equal(pred_orig_collapsed, pred_new)

        # Test print
        s = str(mean_forest_container)
        assert f"Forest container with {mean_forest_container.num_samples():<d}" in s
        assert "constant leaf model" in s

    def test_forest_container_metadata_sync_and_accessors(self):
        X = np.array(
            [
                [0.1, 0.2, 0.3],
                [0.2, 0.8, 0.4],
                [0.7, 0.1, 0.5],
                [0.9, 0.9, 0.6],
            ],
            dtype=float,
        )
        y = np.array([-1.0, -0.5, 0.5, 1.0], dtype=float)

        # 1. BARTModel JSON round-trip preserves ForestContainer properties and leaf indices
        bart_orig = BARTModel()
        bart_orig.sample(
            X_train=X,
            y_train=y,
            num_gfr=2,
            num_burnin=0,
            num_mcmc=2,
            mean_forest_params={"num_trees": 5, "min_samples_leaf": 1},
            general_params={"random_seed": 42},
        )
        bart_reloaded = BARTModel()
        bart_reloaded.from_json(bart_orig.to_json())
        fc_reloaded = bart_reloaded.forest_container_mean
        assert fc_reloaded.num_trees == 5
        assert fc_reloaded.output_dimension == 1
        assert fc_reloaded.leaf_constant is True
        assert fc_reloaded.is_exponentiated is False
        assert "5 trees" in str(fc_reloaded)
        leaves_orig = compute_forest_leaf_indices(bart_orig, X, forest_type="mean")
        leaves_reloaded = compute_forest_leaf_indices(
            bart_reloaded, X, forest_type="mean"
        )
        assert leaves_reloaded.shape == (X.shape[0] * 5, 2)
        np.testing.assert_array_equal(leaves_reloaded, leaves_orig)

        # 2. combine_forests / collapse metadata, split counts, and leaf indices
        fc = ForestContainer(2, 1, True, False)
        fc.add_sample(0.0)
        fc.add_sample(0.0)
        fc.add_numeric_split(0, 0, 0, 0, 0.5, -1.0, 1.0)
        fc.add_numeric_split(0, 1, 0, 1, 0.5, -2.0, 2.0)
        fc.add_numeric_split(1, 0, 0, 0, 0.5, -3.0, 3.0)
        fc.add_numeric_split(1, 1, 0, 1, 0.5, -4.0, 4.0)

        assert fc.num_trees == 2
        np.testing.assert_array_equal(fc.get_overall_split_counts(3), [2, 2, 0])
        assert fc.get_granular_split_counts(3).shape == (2, 2, 3)

        # Heterogeneous state after combine_forests without deleting sample 1
        fc.combine_forests(np.array([0, 1]))
        assert fc.num_trees == -1
        assert "varying numbers of trees" in str(fc)
        np.testing.assert_array_equal(fc.get_overall_split_counts(3), [3, 3, 0])
        single_combined_leaves = compute_forest_leaf_indices(fc, X, forest_inds=0)
        assert single_combined_leaves.shape == (X.shape[0] * 4, 1)
        with pytest.raises(RuntimeError):
            compute_forest_leaf_indices(fc, X)
        with pytest.raises(RuntimeError):
            fc.get_granular_split_counts(3)

        # Deleting sample 1 restores uniform 4-tree container state
        fc.delete_sample(1)
        assert fc.num_trees == 4
        assert "4 trees" in str(fc)
        np.testing.assert_array_equal(fc.get_overall_split_counts(3), [2, 2, 0])
        granular = fc.get_granular_split_counts(3)
        assert granular.shape == (1, 4, 3)
        np.testing.assert_array_equal(granular.sum(axis=(0, 1)), [2, 2, 0])
        collapsed_leaves = compute_forest_leaf_indices(fc, X)
        np.testing.assert_array_equal(collapsed_leaves, single_combined_leaves)

        # 3. Single Forest merge_forest, sum_leaves_squared, get_granular_split_counts, and np.inf
        f1 = Forest(2, 1, True, False)
        f1.set_root_leaves(1.5)
        f2 = Forest(3, 1, True, False)
        f2.set_root_leaves(2.0)
        f2.add_numeric_split(2, 0, 1, 0.5, -1.0, 3.0)
        f1.merge_forest(f2)
        assert f1.num_trees == 5
        # 2 trees with 1.5^2=2.25, 2 trees with 2.0^2=4.0, 1 split tree with (-1)^2 + 3^2 = 10.0 -> 4.5 + 8.0 + 10.0 = 22.5
        assert f1.sum_leaves_squared() == pytest.approx(22.5, abs=1e-12)
        f1_granular = f1.get_granular_split_counts(3)
        assert f1_granular.shape == (5, 3)
        assert f1_granular[4, 1] == 1
        assert f1_granular.sum() == 1
        assert f1.node_split_threshold(0, 0) == np.inf
        assert f1.node_split_threshold(4, 0) == pytest.approx(0.5, abs=1e-12)
        np.testing.assert_array_equal(f1.node_split_categories(0, 0), np.array([np.inf]))
        np.testing.assert_array_equal(f1.node_split_categories(4, 0), np.array([np.inf]))

        # 4. set_root_leaves(forest_num, ...) and predict_raw_single_tree on univariate & multivariate containers
        ds = Dataset()
        ds.add_covariates(X)
        fc_uni = ForestContainer(2, 1, True, False)
        fc_uni.add_sample(0.0)
        fc_uni.add_sample(0.0)
        fc_uni.set_root_leaves(0, 1.25)
        fc_uni.set_root_leaves(1, -2.5)
        np.testing.assert_allclose(
            fc_uni.predict_raw_single_forest(ds, 0), np.full((X.shape[0], 1), 2.5)
        )
        np.testing.assert_allclose(
            fc_uni.predict_raw_single_forest(ds, 1), np.full((X.shape[0], 1), -5.0)
        )
        np.testing.assert_allclose(
            fc_uni.predict_raw_single_tree(ds, 0, 1), np.full((X.shape[0], 1), 1.25)
        )
        np.testing.assert_allclose(
            fc_uni.predict_raw_single_tree(ds, 1, 0), np.full((X.shape[0], 1), -2.5)
        )
        assert fc_uni.node_split_threshold(0, 0, 0) == np.inf
        np.testing.assert_array_equal(
            fc_uni.node_split_categories(0, 0, 0), np.array([np.inf])
        )

        fc_mv = ForestContainer(2, 2, False, False)
        fc_mv.add_sample(np.array([0.0, 0.0]))
        fc_mv.add_sample(np.array([0.0, 0.0]))
        fc_mv.set_root_leaves(0, np.array([1.0, 2.0]))
        fc_mv.set_root_leaves(1, np.array([-3.0, 4.0]))
        np.testing.assert_allclose(
            fc_mv.predict_raw_single_tree(ds, 0, 0),
            np.tile([1.0, 2.0], (X.shape[0], 1)),
        )
        np.testing.assert_allclose(
            fc_mv.predict_raw_single_tree(ds, 1, 1),
            np.tile([-3.0, 4.0], (X.shape[0], 1)),
        )

        # 5. Bounds checks on out-of-range forest_num, tree_num, and node_id
        for bad_forest in (-1, 2):
            with pytest.raises(RuntimeError):
                fc_uni.num_nodes(bad_forest, 0)
            with pytest.raises(RuntimeError):
                fc_uni.is_leaf_node(bad_forest, 0, 0)
            with pytest.raises(RuntimeError):
                fc_uni.predict_raw_single_tree(ds, bad_forest, 0)
            with pytest.raises(RuntimeError):
                fc_uni.delete_sample(bad_forest)
        for bad_tree in (-1, 2):
            with pytest.raises(RuntimeError):
                fc_uni.num_nodes(0, bad_tree)
            with pytest.raises(RuntimeError):
                fc_uni.is_leaf_node(0, bad_tree, 0)
            with pytest.raises(RuntimeError):
                fc_uni.predict_raw_single_tree(ds, 0, bad_tree)
        for bad_node in (-1, 1, 99):
            with pytest.raises(RuntimeError):
                fc_uni.is_leaf_node(0, 0, bad_node)
            with pytest.raises(RuntimeError):
                fc_uni.node_leaf_values(0, 0, bad_node)
            with pytest.raises(RuntimeError):
                f1.is_leaf_node(0, bad_node)
