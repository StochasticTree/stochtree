import numpy as np

from stochtree import Dataset, RandomEffectsDataset, Residual


class TestDataset:
    def test_dataset_update(self):
        # Generate data
        n = 20
        num_covariates = 10
        num_basis = 5
        rng = np.random.default_rng()
        covariates = rng.uniform(0, 1, size=(n, num_covariates))
        basis = rng.uniform(0, 1, size=(n, num_basis))
        variance_weights = rng.uniform(0, 1, size=n)

        # Construct dataset
        forest_dataset = Dataset()
        forest_dataset.add_covariates(covariates)
        forest_dataset.add_basis(basis)
        forest_dataset.add_variance_weights(variance_weights)
        assert forest_dataset.num_observations() == n
        assert forest_dataset.num_covariates() == num_covariates
        assert forest_dataset.num_basis() == num_basis
        assert forest_dataset.has_variance_weights()

        # Update dataset
        new_basis = rng.uniform(0, 1, size=(n, num_basis))
        new_variance_weights = rng.uniform(0, 1, size=n)
        with np.testing.assert_no_warnings():
            forest_dataset.update_basis(new_basis)
            forest_dataset.update_variance_weights(new_variance_weights)

        # Check that we recover the correct data through get_covariates, get_basis, and get_variance_weights
        np.testing.assert_array_equal(forest_dataset.get_covariates(), covariates)
        np.testing.assert_array_equal(forest_dataset.get_basis(), new_basis)
        np.testing.assert_array_equal(
            forest_dataset.get_variance_weights(), new_variance_weights
        )


class TestRFXDataset:
    def test_rfx_dataset_update(self):
        # Generate data
        n = 20
        num_groups = 4
        num_basis = 5
        rng = np.random.default_rng()
        group_labels = rng.choice(num_groups, size=n)
        basis = np.empty((n, num_basis))
        basis[:, 0] = 1.0
        if num_basis > 1:
            basis[:, 1:] = rng.uniform(-1, 1, (n, num_basis - 1))
        variance_weights = rng.uniform(0, 1, size=n)

        # Construct dataset
        rfx_dataset = RandomEffectsDataset()
        rfx_dataset.add_group_labels(group_labels)
        rfx_dataset.add_basis(basis)
        rfx_dataset.add_variance_weights(variance_weights)
        assert rfx_dataset.num_observations() == n
        assert rfx_dataset.num_basis() == num_basis
        assert rfx_dataset.has_variance_weights()

        # Update dataset
        new_basis = rng.uniform(0, 1, size=(n, num_basis))
        new_variance_weights = rng.uniform(0, 1, size=n)
        with np.testing.assert_no_warnings():
            rfx_dataset.update_basis(new_basis)
            rfx_dataset.update_variance_weights(new_variance_weights)

        # Check that we recover the correct data through get_group_labels, get_basis, and get_variance_weights
        np.testing.assert_array_equal(rfx_dataset.get_group_labels(), group_labels)
        np.testing.assert_array_equal(rfx_dataset.get_basis(), new_basis)
        np.testing.assert_array_equal(
            rfx_dataset.get_variance_weights(), new_variance_weights
        )

    def test_noncontiguous_and_readonly_inputs(self):
        table = np.arange(1.0, 25.0).reshape(6, 4)
        col_slice = table[:, 1]       # positive non-unit stride
        rev_slice = col_slice[::-1]   # negative stride
        ro_view = np.broadcast_to(2.5, 6)  # zero stride + read-only
        assert not col_slice.flags.c_contiguous
        assert not rev_slice.flags.c_contiguous
        assert not ro_view.flags.writeable

        # ForestDataset
        ds = Dataset()
        ds.add_covariates(table[:, ::2])
        ds.add_basis(table[:, 1::2])
        ds.add_variance_weights(col_slice)
        np.testing.assert_array_equal(ds.get_covariates(), table[:, ::2])
        np.testing.assert_array_equal(ds.get_basis(), table[:, 1::2])
        np.testing.assert_array_equal(ds.get_variance_weights(), col_slice)

        ds.update_variance_weights(rev_slice)
        np.testing.assert_array_equal(ds.get_variance_weights(), rev_slice)
        ds.update_variance_weights(ro_view)
        np.testing.assert_array_equal(ds.get_variance_weights(), ro_view)

        # RandomEffectsDataset
        grp_table = np.column_stack([np.arange(6, dtype=int), np.array([0, 1, 0, 1, 2, 2])])
        grp_slice = grp_table[:, 1]
        assert not grp_slice.flags.c_contiguous

        rfx_ds = RandomEffectsDataset()
        rfx_ds.add_group_labels(grp_slice)
        rfx_ds.add_basis(table[:, ::2])
        rfx_ds.add_variance_weights(col_slice)
        np.testing.assert_array_equal(rfx_ds.get_group_labels(), grp_slice)
        np.testing.assert_array_equal(rfx_ds.get_basis(), table[:, ::2])
        np.testing.assert_array_equal(rfx_ds.get_variance_weights(), col_slice)

        rfx_ds.update_group_labels(grp_slice[::-1])
        rfx_ds.update_variance_weights(rev_slice)
        np.testing.assert_array_equal(rfx_ds.get_group_labels(), grp_slice[::-1])
        np.testing.assert_array_equal(rfx_ds.get_variance_weights(), rev_slice)

        # Residual
        res = Residual(col_slice)
        np.testing.assert_array_equal(res.get_residual().ravel(), col_slice)
        res.update_data(rev_slice)
        np.testing.assert_array_equal(res.get_residual().ravel(), rev_slice)
        res.add_vector(col_slice)
        np.testing.assert_array_equal(res.get_residual().ravel(), rev_slice + col_slice)
        res.subtract_vector(ro_view)
        np.testing.assert_array_equal(
            res.get_residual().ravel(), rev_slice + col_slice - ro_view
        )
