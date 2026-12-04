from typing import Optional, Union, Tuple
import json
import math

import numpy as np


def _get_stochtree_version() -> str:
    """Return the current stochtree package version, or 'dev' for editable installs."""
    try:
        from importlib.metadata import version, PackageNotFoundError

        return version("stochtree")
    except Exception:
        return "dev"


def _infer_stochtree_version(json_string: str) -> str:
    """Infer the stochtree version bracket from the fields present in a JSON string.

    When a JSON was serialized before version stamping was introduced, the version
    can be approximated by checking which fields are present. The returned string is
    intended for use in warning messages only, not to gate deserialization behavior.

    Parameters
    ----------
    json_string : str
        Raw JSON string as produced by ``to_json()`` / ``saveBARTModelToJsonString()``.

    Returns
    -------
    str
        The stamp value if ``stochtree_version`` is present, otherwise a bracket
        string such as ``"<0.4.1"`` indicating the latest version known to be
        missing the observed fields.
    """
    try:
        d = json.loads(json_string)
    except Exception:
        return "unknown"

    if "stochtree_version" in d:
        return d["stochtree_version"]

    # outcome/link were added in ~0.4.1
    outcome_model = d.get("outcome_model", {})
    if "outcome" not in outcome_model or "link" not in outcome_model:
        return "<0.4.1"

    # has_rfx_basis / num_rfx_basis were added in ~0.4.0
    if "has_rfx_basis" not in d or "num_rfx_basis" not in d:
        return "<0.4.0"

    # internal_propensity_model was added in ~0.3.2 (BCF only; absent in BART JSON)
    # Only flag this if we can confirm it's a BCF JSON by checking a BCF-only field
    if "propensity_covariate" in d and "internal_propensity_model" not in d:
        return "<0.3.2"

    # rfx_model_spec and covariate_preprocessor were added in ~0.3.0
    if "rfx_model_spec" not in d or "covariate_preprocessor" not in d:
        return "<0.3.0"

    return "unknown"


def _set_output_defaults(
    outcome: str = "continuous", link: str = None
) -> Tuple[str, str]:
    if outcome is None:
        raise ValueError("Outcome must be specified")
    if link is None:
        if outcome == "continuous":
            link = "identity"
        elif outcome == "binary":
            link = "probit"
        elif outcome == "ordinal":
            link = "cloglog"
    return outcome, link


def _validate_outcome_model(outcome: str, link: str):
    if outcome not in ["continuous", "binary", "ordinal"]:
        raise ValueError(
            "Outcome type must be one of 'continuous', 'binary', or 'ordinal'"
        )
    if link not in ["identity", "probit", "cloglog"]:
        raise ValueError(
            "Link function must be one of 'identity', 'probit', or 'cloglog'"
        )
    if outcome == "continuous" and link != "identity":
        raise ValueError("Link function must be 'identity' for continuous models")
    if outcome == "binary" and link not in ["probit", "cloglog"]:
        raise ValueError(
            "Link function must be 'probit' or 'cloglog' for binary models"
        )
    if outcome == "ordinal" and link != "cloglog":
        raise ValueError("Link function must be 'cloglog' for ordinal models")


class OutcomeModel:
    def __init__(self, outcome: str = "continuous", link: str = None):
        outcome, link = _set_output_defaults(outcome, link)
        _validate_outcome_model(outcome, link)
        self.outcome = outcome
        self.link = link


class NotSampledError(ValueError, AttributeError):
    """Exception class to raise if attempting to predict from a model before it has been sampled.

    This class inherits from both ValueError and AttributeError to help with
    exception handling and backward compatibility.

    Renamed from scikit-learn's "NotFittedError"
    https://github.com/scikit-learn/scikit-learn/blob/8721245511de2f225ff5f9aa5f5fadce663cd4a3/sklearn/exceptions.py#L45C7-L45C21
    """


def _standardize_array_to_list(input: Union[list, np.ndarray]) -> list:
    """
    Standarize an array (either a python list or numpy array) to a python list

    Parameters
    ----------
    input : list or np.array
        Array to be standardized

    Returns
    -------
    list
        Input array, standardized into a simple python list
    """
    if isinstance(input, list):
        return input
    elif isinstance(input, np.ndarray):
        if input.ndim > 1:
            if np.squeeze(input).ndim > 1:
                raise ValueError(
                    "`input` is not a one-dimensional numpy array, cannot be flattened into a python list"
                )
            return np.squeeze(input).tolist()
        else:
            return input.tolist()
    else:
        raise ValueError("`input` must be either a list or numpy array")


def _standardize_array_to_np(input: Union[list, np.ndarray]) -> np.ndarray:
    """
    Standarize an array (either a python list or numpy array) to a 1d numpy array

    Parameters
    ----------
    input : list or np.array
        Array to be standardized

    Returns
    -------
    np.array
        Input array, standardized into a 1d numpy array
    """
    if isinstance(input, list):
        return np.array(input)
    elif isinstance(input, np.ndarray):
        if input.ndim > 1:
            if np.squeeze(input).ndim > 1:
                raise ValueError(
                    "`input` is not a one-dimensional numpy array, cannot be flattened into a 1d numpy array"
                )
            return np.squeeze(input)
        else:
            return input
    else:
        raise ValueError("`input` must be either a list or numpy array")


def _check_is_int(input: Union[int, float]) -> bool:
    """
    Checks whether a scalar input is or is convertible to an integer

    Parameters
    ----------
    input : int or float
        Input to be checked for integer status

    Returns
    -------
    bool
        True if integer, False otherwise
    """
    if not isinstance(input, (int, float)):
        return False
    elif isinstance(input, float):
        return int(input) == input
    else:
        return True


def _check_is_numeric(input: Union[int, float]) -> bool:
    """
    Checks whether a scalar input is numeric

    Parameters
    ----------
    input : int or float
        Input to be checked for numeric status

    Returns
    -------
    bool
        True if integer, False otherwise
    """
    if not isinstance(input, (int, float, np.floating)):
        return False
    else:
        return True


def _check_array_numeric(input: Union[list, np.ndarray]) -> bool:
    """
    Checks whether an array is populated with numeric values

    Parameters
    ----------
    input : list or np.ndarray
        Input array to be checked for numeric values

    Returns
    -------
    bool
        True if the array is all numeric values, False otherwise
    """
    if isinstance(input, list):
        return all([isinstance(item, (int, float)) for item in input])
    elif isinstance(input, np.ndarray):
        return np.issubdtype(input.dtype, np.number)
    else:
        return False


def _check_array_integer(input: Union[list, np.ndarray]) -> bool:
    """
    Checks whether an array is populated with integer values

    Parameters
    ----------
    input : list or np.ndarray
        Input array to be checked for integer values

    Returns
    -------
    bool
        True if the array is all integer values, False otherwise
    """
    if isinstance(input, list):
        return all([isinstance(item, (int)) for item in input])
    elif isinstance(input, np.ndarray):
        return np.issubdtype(input.dtype, np.integer)
    else:
        return False


def _check_matrix_square(input: np.ndarray) -> bool:
    """
    Checks whether a numpy array is a 2d square matrix

    Parameters
    ----------
    input : np.ndarray
        Input array to be checked

    Returns
    -------
    bool
        True if the array is a square matrix, False otherwise
    """
    if isinstance(input, np.ndarray):
        if input.ndim == 2:
            nrow, ncol = input.shape
            return nrow == ncol
        elif input.ndim > 2:
            if np.squeeze(input).ndim == 2:
                nrow, ncol = np.squeeze(input).shape
                return nrow == ncol
            else:
                return False
        else:
            return False
    else:
        return False


def _expand_dims_1d(input: Union[int, float, np.array], output_size: int) -> np.array:
    """
    Convert scalar input to 1D numpy array of dimension `output_size`,
    or check that input array is equivalent to a 1D array of dimension `output_size`.
    Single element numpy arrays (i.e. `np.array([2.5])`) are treated as scalars.

    Parameters
    ----------
    input : int, float, np.array
        Input to be converted to a 1D array (or passed through as-is)
    output_size : int
        Intended size of the output vector

    Returns
    -------
    np.array
        A 1D numpy array of length `output_size`
    """
    if isinstance(input, np.ndarray):
        input = np.squeeze(input)
        if input.ndim > 1:
            raise ValueError(
                "`input` must be convertible to a 1D numpy array or scalar"
            )
        if input.ndim == 0:
            output = np.repeat(input, output_size)
        else:
            if input.shape[0] != output_size:
                raise ValueError(
                    "`input` must be a 1D numpy array with `output_size` elements"
                )
            output = input
    elif isinstance(input, (int, float)):
        output = np.repeat(input, output_size)
    else:
        raise ValueError(
            "`input` must be either a 1D numpy array or a scalar that can be repeated `output_size` times"
        )
    return output


def _expand_dims_2d(
    input: Union[int, float, np.array], output_rows: int, output_cols: int
) -> np.array:
    """
    Ensures that input is propagated appropriately to a 2D numpy array of dimension `output_rows` x `output_cols`.
    Handles the following cases:
        1. `input` is a scalar: output is simply a (`output_rows`, `output_cols`) array with `input` repeated for each element
        2. `input` is a 1D array of length `output_rows`: output is a (`output_rows`, `output_cols`) array with `input` broadcast across each of `output_cols` columns
        3. `input` is a 1D array of length `output_cols`: output is a (`output_rows`, `output_cols`) array with `input` broadcast across each of `output_rows` rows
        4. `input` is a 2D array of dimension (`output_rows`, `output_cols`): input is passed through as-is
    All other cases raise a `ValueError`. Single element numpy arrays (i.e. `np.array([2.5])`) are treated as scalars.

    Parameters
    ----------
    input : int, float, np.array
        Input to be converted to a 2D array (or passed through as-is)
    output_rows : int
        Intended number of rows in the output array
    output_cols : int
        Intended number of columns in the output array

    Returns
    -------
    np.array
        A 2D numpy array of dimension `output_rows` x `output_cols`
    """
    if isinstance(input, np.ndarray):
        input = np.squeeze(input)
        if input.ndim > 2:
            raise ValueError("`input` must be a 1D or 2D numpy array")
        elif input.ndim == 2:
            if input.shape[0] != output_rows:
                raise ValueError(
                    "If `input` is passed as a 2D numpy array, it must contain `output_rows` rows"
                )
            if input.shape[1] != output_cols:
                raise ValueError(
                    "If `input` is passed as a 2D numpy array, it must contain `output_cols` columns"
                )
            output = input
        elif input.ndim == 1:
            if input.shape[0] == output_cols:
                output = np.tile(input, (output_rows, 1))
            elif input.shape[0] == output_rows:
                output = np.tile(input, (output_cols, 1)).T
            else:
                raise ValueError(
                    "If `input` is a 1D numpy array, it must either contain `output_rows` or `output_cols` elements"
                )
        elif input.ndim == 0:
            output = np.tile(input, (output_rows, output_cols))
    elif isinstance(input, (int, float)):
        output = np.tile(input, (output_rows, output_cols))
    else:
        raise ValueError("`input` must be either a 1D or 2D numpy array or a scalar")
    return output


def _expand_dims_2d_diag(
    input: Union[int, float, np.array], output_size: int
) -> np.array:
    """
    Convert scalar input to 2D square numpy array of dimension `output_size` x `output_size` with `input` along the diagonal,
    or check that input array is equivalent to a 2D square array of dimension `output_size` x `output_size`.
    Single element numpy arrays (i.e. `np.array([2.5])`) are treated as scalars.

    Parameters
    ----------
    input : int, float, np.array
        Input to be converted to a 2D square array (or passed through as-is)
    output_size : int
        Intended row and column dimension of the square output matrix

    Returns
    -------
    np.array
        A 2D square numpy array of dimension `output_size` x `output_size`
    """
    if isinstance(input, np.ndarray):
        input = np.squeeze(input)
        if (input.ndim != 2) and (input.ndim != 0):
            raise ValueError(
                "`input` must be convertible to a 2D numpy array or scalar"
            )
        if input.ndim == 0:
            output = np.zeros((output_size, output_size), dtype=float)
            np.fill_diagonal(output, input)
        else:
            if input.shape[0] != input.shape[1]:
                raise ValueError("`input` must be a 2D square numpy array")
            if input.shape[0] != output_size:
                raise ValueError(
                    "`input` must be a 2D square numpy array with exactly `output_size` rows and columns"
                )
            output = input
    elif isinstance(input, (int, float)):
        output = np.zeros((output_size, output_size), dtype=float)
        np.fill_diagonal(output, input)
    else:
        raise ValueError(
            "`input` must be either a 2D square numpy array or a scalar that can be propagated along the diagonal of a square matrix"
        )
    return output


def _posterior_predictive_heuristic_multiplier(
    num_samples: int, num_observations: int
) -> int:
    if num_samples >= 1000:
        return 1
    else:
        return math.ceil(1000 / num_samples)


def _summarize_interval(
    array: np.ndarray, sample_dim: int = 2, level: float = 0.95
) -> dict:
    # Check that the array is numeric and at least 2 dimensional
    if not isinstance(array, np.ndarray):
        raise ValueError("`array` must be a numpy array")
    if not _check_array_numeric(array):
        raise ValueError("`array` must be a numeric numpy array")
    if not len(array.shape) >= 2:
        raise ValueError("`array` must be at least a 2-dimensional numpy array")
    if (
        not _check_is_int(sample_dim)
        or (sample_dim < 0)
        or (sample_dim >= len(array.shape))
    ):
        raise ValueError(
            "`sample_dim` must be an integer between 0 and the number of dimensions of `array` - 1"
        )
    if not isinstance(level, float) or (level <= 0) or (level >= 1):
        raise ValueError("`level` must be a float between 0 and 1")

    # Compute lower and upper quantiles based on the requested interval
    quantile_lb = (1 - level) / 2
    quantile_ub = 1 - quantile_lb

    # Calculate the interval
    result_lb = np.quantile(array, q=quantile_lb, axis=sample_dim)
    result_ub = np.quantile(array, q=quantile_ub, axis=sample_dim)

    # Return results as a dictionary
    return {"lower": result_lb, "upper": result_ub}


def _class_probs_to_survival_probs(
    probs: np.ndarray, num_categories: int
) -> np.ndarray:
    """Convert class probabilities to survival probabilities P(Y > k).

    Parameters
    ----------
    probs : np.ndarray
        A 3D array of shape (n_obs, num_categories, num_samples) containing
        class probabilities.
    num_categories : int
        The total number of categories.

    Returns
    -------
    np.ndarray
        A 3D array of shape (n_obs, num_categories - 1, num_samples) containing
        survival probabilities P(Y > k) for k = 1, ..., K-1.
    """
    output = np.full((probs.shape[0], probs.shape[1] - 1, probs.shape[2]), np.nan)
    for i in range(1, num_categories):
        output[:, i - 1, :] = np.sum(probs[:, i:num_categories, :], axis=1)
    return output


def _compute_sample_dim(predictions: np.ndarray, num_samples: int) -> int:
    """Determine which axis of a prediction array corresponds to posterior samples.

    Parameters
    ----------
    predictions : np.ndarray
        Array of predictions (at least 2D).
    num_samples : int
        The number of posterior samples in the model.

    Returns
    -------
    int
        The axis index corresponding to the sample dimension.
    """
    term_shape = predictions.shape
    if len(term_shape) <= 1:
        return 0
    matches = [i for i, s in enumerate(term_shape) if s == num_samples]
    if len(matches) > 1:
        import warnings

        warnings.warn(
            "Multiple posterior dimensions matching the number of posterior draws "
            "found in the array, using the last one as the MCMC index"
        )
        return matches[-1]
    elif len(matches) == 0:
        raise ValueError(
            "No posterior dimension was found that matches the number of posterior draws"
        )
    return matches[0]


def _standardize_keep_drop_vars(
    X_train,
    keep_vars,
    drop_vars,
    keep_name: str,
    drop_name: str,
) -> list:
    """Resolve ``keep_vars`` / ``drop_vars`` (lists or 1D NumPy arrays of column names or 0-based indices) into a list of kept 0-based column indices."""
    num_cols = X_train.shape[1]

    def _to_elements(spec, param_name: str) -> list:
        if isinstance(spec, list):
            return spec
        if isinstance(spec, np.ndarray):
            if spec.ndim != 1:
                raise ValueError(f"{param_name} must be a 1-dimensional np.array")
            return spec.tolist()
        raise ValueError(f"{param_name} must be a list or np.array")

    def _is_int_index(val) -> bool:
        return isinstance(val, (int, np.integer)) and not isinstance(
            val, (bool, np.bool_)
        )

    if keep_vars is not None:
        items = _to_elements(keep_vars, keep_name)
        if len(items) > 0 and all(isinstance(x, (str, np.str_)) for x in items):
            if not hasattr(X_train, "columns"):
                raise ValueError(
                    f"{keep_name} specifies variable names, which requires X_train to be a pandas DataFrame"
                )
            col_names = list(X_train.columns)
            if not np.all(np.isin(items, col_names)):
                raise ValueError(
                    f"{keep_name} includes some variable names that are not in X_train"
                )
            keep_set = set(items)
            return [i for i in range(num_cols) if col_names[i] in keep_set]
        elif len(items) > 0 and all(_is_int_index(x) for x in items):
            if any(x >= num_cols for x in items):
                raise ValueError(
                    f"{keep_name} includes some variable indices that exceed the number of columns in X_train"
                )
            if any(x < 0 for x in items):
                raise ValueError(
                    f"{keep_name} includes some negative variable indices"
                )
            return [int(x) for x in items]
        else:
            raise ValueError(
                f"{keep_name} must be a list or np.array of variable names (str) or column indices (int)"
            )
    elif drop_vars is not None:
        items = _to_elements(drop_vars, drop_name)
        if len(items) == 0:
            return list(range(num_cols))
        if all(isinstance(x, (str, np.str_)) for x in items):
            if not hasattr(X_train, "columns"):
                raise ValueError(
                    f"{drop_name} specifies variable names, which requires X_train to be a pandas DataFrame"
                )
            col_names = list(X_train.columns)
            if not np.all(np.isin(items, col_names)):
                raise ValueError(
                    f"{drop_name} includes some variable names that are not in X_train"
                )
            drop_set = set(items)
            return [i for i in range(num_cols) if col_names[i] not in drop_set]
        elif all(_is_int_index(x) for x in items):
            if any(x >= num_cols for x in items):
                raise ValueError(
                    f"{drop_name} includes some variable indices that exceed the number of columns in X_train"
                )
            if any(x < 0 for x in items):
                raise ValueError(
                    f"{drop_name} includes some negative variable indices"
                )
            drop_set = {int(x) for x in items}
            return [i for i in range(num_cols) if i not in drop_set]
        else:
            raise ValueError(
                f"{drop_name} must be a list or np.array of variable names (str) or column indices (int)"
            )
    else:
        return list(range(num_cols))


def _sample_probit_latent(
    y: np.ndarray,
    eta: np.ndarray,
    rng: np.random.Generator,
    observation_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample Albert-Chib latent probit outcomes z | y, eta in log-probability space."""
    from scipy.special import log_ndtr, ndtri_exp

    y_flat = np.asarray(y).reshape(-1)
    eta_flat = np.asarray(eta, dtype=float).reshape(-1)
    z = np.empty_like(eta_flat)
    u_min = np.finfo(float).tiny

    if observation_weights is not None:
        w = np.asarray(observation_weights, dtype=float).reshape(-1)
        w_pos = w > 0
        y0_mask = (y_flat == 0) & w_pos
        y1_mask = (y_flat == 1) & w_pos
        mu0 = eta_flat[y0_mask]
        mu1 = eta_flat[y1_mask]
        sqrt_w0 = np.sqrt(w[y0_mask])
        sqrt_w1 = np.sqrt(w[y1_mask])
        u0 = rng.uniform(low=u_min, high=1.0, size=mu0.size)
        u1 = rng.uniform(low=u_min, high=1.0, size=mu1.size)
        z[y0_mask] = mu0 + ndtri_exp(log_ndtr(-mu0 * sqrt_w0) + np.log(u0)) / sqrt_w0
        z[y1_mask] = mu1 - ndtri_exp(log_ndtr(mu1 * sqrt_w1) + np.log(u1)) / sqrt_w1
        if not np.all(w_pos):
            z[~w_pos] = eta_flat[~w_pos]
    else:
        y0_mask = y_flat == 0
        y1_mask = y_flat == 1
        mu0 = eta_flat[y0_mask]
        mu1 = eta_flat[y1_mask]
        u0 = rng.uniform(low=u_min, high=1.0, size=mu0.size)
        u1 = rng.uniform(low=u_min, high=1.0, size=mu1.size)
        z[y0_mask] = mu0 + ndtri_exp(log_ndtr(-mu0) + np.log(u0))
        z[y1_mask] = mu1 - ndtri_exp(log_ndtr(mu1) + np.log(u1))

    return z
