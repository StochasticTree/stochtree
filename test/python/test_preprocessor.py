import warnings

import numpy as np
import pandas as pd
import pytest

from stochtree import CovariatePreprocessor


class TestPreprocessor:
    def test_numpy(self):
        cov_transformer = CovariatePreprocessor()
        np_1 = np.array([
            [1.5, 8.7, 1.2],
            [2.7, 3.4, 5.4],
            [3.6, 1.2, 9.3],
            [4.4, 5.4, 10.4],
            [5.3, 9.3, 3.6],
            [6.1, 10.4, 4.4],
        ])
        np_1_transformed = cov_transformer.fit_transform(np_1)
        np.testing.assert_array_equal(np_1, np_1_transformed)
        np.testing.assert_array_equal(
            cov_transformer._processed_feature_types, np.array([0, 0, 0])
        )

    def test_pandas(self):
        df_1 = pd.DataFrame({
            "x1": [1.5, 2.7, 3.6, 4.4, 5.3, 6.1],
            "x2": [8.7, 3.4, 1.2, 5.4, 9.3, 10.4],
            "x3": [1.2, 5.4, 9.3, 10.4, 3.6, 4.4],
        })
        np_1 = np.array([
            [1.5, 8.7, 1.2],
            [2.7, 3.4, 5.4],
            [3.6, 1.2, 9.3],
            [4.4, 5.4, 10.4],
            [5.3, 9.3, 3.6],
            [6.1, 10.4, 4.4],
        ])
        cov_transformer = CovariatePreprocessor()
        df_1_transformed = cov_transformer.fit_transform(df_1)
        np.testing.assert_array_equal(np_1, df_1_transformed)
        np.testing.assert_array_equal(
            cov_transformer._processed_feature_types, np.array([0, 0, 0])
        )

        df_2 = pd.DataFrame({
            "x1": [1.5, 2.7, 3.6, 4.4, 5.3, 6.1],
            "x2": pd.Categorical(
                ["a", "b", "c", "a", "b", "c"],
                ordered=True,
                categories=["c", "b", "a"],
            ),
            "x3": [1.2, 5.4, 9.3, 10.4, 3.6, 4.4],
        })
        np_2 = np.array([
            [1.5, 2, 1.2],
            [2.7, 1, 5.4],
            [3.6, 0, 9.3],
            [4.4, 2, 10.4],
            [5.3, 1, 3.6],
            [6.1, 0, 4.4],
        ])
        cov_transformer = CovariatePreprocessor()
        df_2_transformed = cov_transformer.fit_transform(df_2)
        np.testing.assert_array_equal(np_2, df_2_transformed)
        np.testing.assert_array_equal(
            cov_transformer._processed_feature_types, np.array([0, 1, 0])
        )

        df_3 = pd.DataFrame({
            "x1": [1.5, 2.7, 3.6, 4.4, 5.3, 6.1],
            "x2": pd.Categorical(
                ["a", "b", "c", "a", "b", "c"],
                ordered=False,
                categories=["c", "b", "a"],
            ),
            "x3": [1.2, 5.4, 9.3, 10.4, 3.6, 4.4],
        })
        np_3 = np.array([
            [1.5, 0, 0, 1, 1.2],
            [2.7, 0, 1, 0, 5.4],
            [3.6, 1, 0, 0, 9.3],
            [4.4, 0, 0, 1, 10.4],
            [5.3, 0, 1, 0, 3.6],
            [6.1, 1, 0, 0, 4.4],
        ])
        cov_transformer = CovariatePreprocessor()
        df_3_transformed = cov_transformer.fit_transform(df_3)
        np.testing.assert_array_equal(np_3, df_3_transformed)
        np.testing.assert_array_equal(
            cov_transformer._processed_feature_types, np.array([0, 1, 1, 1, 0])
        )

        df_4 = pd.DataFrame({
            "x1": [1.5, 2.7, 3.6, 4.4, 5.3, 6.1, 7.6],
            "x2": pd.Categorical(
                ["a", "b", "c", "a", "b", "c", "c"],
                ordered=False,
                categories=["c", "b", "a", "d"],
            ),
            "x3": [1.2, 5.4, 9.3, 10.4, 3.6, 4.4, 3.4],
        })
        np_4 = np.array([
            [1.5, 0, 0, 1, 0, 1.2],
            [2.7, 0, 1, 0, 0, 5.4],
            [3.6, 1, 0, 0, 0, 9.3],
            [4.4, 0, 0, 1, 0, 10.4],
            [5.3, 0, 1, 0, 0, 3.6],
            [6.1, 1, 0, 0, 0, 4.4],
            [7.6, 1, 0, 0, 0, 3.4],
        ])
        cov_transformer = CovariatePreprocessor()
        df_4_transformed = cov_transformer.fit_transform(df_4)
        np.testing.assert_array_equal(np_4, df_4_transformed)
        np.testing.assert_array_equal(
            cov_transformer._processed_feature_types, np.array([0, 1, 1, 1, 1, 0])
        )

    def test_string_single_level_sparse_and_numpy_guard(self):
        # 1. String columns (str and object dtypes) match unordered category without warnings
        df_cat = pd.DataFrame({
            "x": [0.1, 0.2, 0.3, 0.4],
            "color": pd.Categorical(["blue", "green", "red", "blue"]),
        })
        cp_cat = CovariatePreprocessor()
        expected = cp_cat.fit_transform(df_cat)

        for str_dtype in ("str", "object"):
            df_str = pd.DataFrame({
                "x": [0.1, 0.2, 0.3, 0.4],
                "color": pd.Series(["blue", "green", "red", "blue"], dtype=str_dtype),
            })
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cp_str = CovariatePreprocessor()
                actual = cp_str.fit_transform(df_str)
            assert len(caught) == 0
            np.testing.assert_array_equal(actual, expected)
            assert cp_str._num_onehot_features == 1

            # JSON round-trip preserves transform and NumPy guard
            cp_rt = CovariatePreprocessor()
            cp_rt.from_json(cp_str.to_json())
            np.testing.assert_array_equal(cp_rt.transform(df_str), expected)
            with pytest.raises(ValueError, match="fit on a dataframe"):
                cp_rt.transform(np.zeros((4, 2)))

        # Non-string object column still emits warning and is ignored
        df_obj = pd.DataFrame({
            "x": [0.1, 0.2, 0.3],
            "misc": pd.Series([{"a": 1}, {"a": 2}, {"a": 3}], dtype="object"),
        })
        with pytest.warns(UserWarning, match="unsupported by stochtree \\(object\\)"):
            cp_obj = CovariatePreprocessor()
            out_obj = cp_obj.fit_transform(df_obj)
        np.testing.assert_array_equal(out_obj, np.array([[0.1], [0.2], [0.3]]))
        with pytest.raises(ValueError, match="fit on a dataframe"):
            cp_obj.transform(np.zeros((3, 2)))

        # 2. Single-level categorical and string columns (including 1-row transform)
        for col in (
            pd.Categorical(["red"] * 5),
            pd.Series(["red"] * 5, dtype="str"),
        ):
            df_one = pd.DataFrame({"x": np.arange(5, dtype=float), "c": col})
            cp_one = CovariatePreprocessor()
            out_one = cp_one.fit_transform(df_one)
            np.testing.assert_array_equal(
                out_one, np.column_stack([np.arange(5, dtype=float), np.ones(5)])
            )
            out_single_row = cp_one.transform(df_one.iloc[:1])
            np.testing.assert_array_equal(out_single_row, np.array([[0.0, 1.0]]))

        # 3. Sparse numeric and boolean columns emit no warning and match dense DataFrame
        df_dense = pd.DataFrame({
            "f": np.array([0.0, 1.5, 0.0, 2.5]),
            "i": np.array([0, 3, 0, 1], dtype=np.int64),
            "b": np.array([False, True, False, True]),
        })
        df_sparse = pd.DataFrame({
            "f": pd.arrays.SparseArray(df_dense["f"].to_numpy(), fill_value=0.0),
            "i": pd.arrays.SparseArray(df_dense["i"].to_numpy(), fill_value=0),
            "b": pd.arrays.SparseArray(df_dense["b"].to_numpy(), fill_value=False),
        })
        with warnings.catch_warnings(record=True) as caught_sparse:
            warnings.simplefilter("always")
            cp_sparse = CovariatePreprocessor()
            out_sparse = cp_sparse.fit_transform(df_sparse)
        assert len(caught_sparse) == 0
        cp_dense = CovariatePreprocessor()
        np.testing.assert_array_equal(out_sparse, cp_dense.fit_transform(df_dense))
        # Pure numeric/boolean DataFrame still allows equivalent NumPy array transform
        np.testing.assert_array_equal(
            cp_dense.transform(df_dense.to_numpy(dtype=float)),
            df_dense.to_numpy(dtype=float),
        )
