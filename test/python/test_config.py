import numpy as np
import pytest

from stochtree.config import ForestModelConfig, GlobalModelConfig


class TestConfig:
    def test_forest_config(self):
        with pytest.warns(UserWarning):
            _ = ForestModelConfig(num_trees=10, num_features=5, num_observations=100)
        with pytest.warns(UserWarning):
            _ = ForestModelConfig(num_trees=1, num_features=1, num_observations=1)
        with pytest.warns(UserWarning):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=5,
                num_observations=100,
                feature_types=[0, 0, 0, 0, 1],
            )
        with pytest.warns(UserWarning):
            _ = ForestModelConfig(
                num_trees=1, num_features=1, num_observations=1, feature_types=[2]
            )
        with pytest.warns(UserWarning):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=5,
                num_observations=100,
                variable_weights=[0.2, 0.2, 0.2, 0.2, 0.2],
            )
        with pytest.warns(UserWarning):
            _ = ForestModelConfig(
                num_trees=1, num_features=1, num_observations=1, variable_weights=[1.0]
            )

        # Valid cloglog leaf_model_type = 4
        cfg_cloglog = ForestModelConfig(
            num_trees=10,
            num_features=1,
            num_observations=100,
            feature_types=[0],
            variable_weights=[1.0],
            leaf_model_type=4,
        )
        assert cfg_cloglog.leaf_model_type == 4

        with pytest.raises(ValueError):
            _ = ForestModelConfig()
        with pytest.raises(ValueError):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=6,
                num_observations=100,
                feature_types=[0, 0, 0, 0, 1],
                variable_weights=[1.0 / 6.0] * 6,
            )
        with pytest.raises(ValueError):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=1,
                num_observations=100,
                feature_types=[0, 0, 0, 0, 1],
                variable_weights=[1.0],
            )
        with pytest.raises(ValueError):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=6,
                num_observations=100,
                feature_types=[0] * 6,
                variable_weights=[0.2, 0.2, 0.2, 0.2, 0.2],
            )
        with pytest.raises(ValueError):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=1,
                num_observations=100,
                feature_types=[0],
                variable_weights=[0.2, 0.2, 0.2, 0.2, 0.2],
            )
        with pytest.raises(ValueError):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=1,
                num_observations=100,
                feature_types=[0],
                variable_weights=[1.0],
                leaf_dimension=2,
                leaf_model_scale=np.array([[2, 3], [3, 4], [5, 6]]),
            )
        with pytest.raises(ValueError):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=1,
                num_observations=100,
                feature_types=[0],
                variable_weights=[1.0],
                leaf_model_type=5,
            )
        with pytest.raises(ValueError):
            _ = ForestModelConfig(
                num_trees=10,
                num_features=1,
                num_observations=100,
                feature_types=[0],
                variable_weights=[1.0],
                leaf_model_type=-1,
            )

    def test_global_config(self):
        with pytest.raises(ValueError):
            _ = GlobalModelConfig(global_error_variance=0.0)
        with pytest.raises(ValueError):
            _ = GlobalModelConfig(global_error_variance=-1.0)
