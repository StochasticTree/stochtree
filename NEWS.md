# stochtree 0.4.6.9000

## Bug Fixes

* Fix the covariate range used to propose MCMC split points, which was computed incorrectly when all of a node's values for a feature were negative or when the node's first observation held its largest value, causing grow proposals to be rejected or drawn from the wrong range [#425](https://github.com/StochasticTree/stochtree/pull/425)
* Fix the move-type and node-selection probabilities in the MCMC grow / prune Metropolis-Hastings acceptance ratios, so that the tree sampler targets the correct posterior over trees [#426](https://github.com/StochasticTree/stochtree/pull/426)
* Fix ordering of missing (`NaN`) covariate values when presorting features for the grow-from-root (GFR) sampler, which now sorts `NaN`s last, consistent with how numeric splits route them [#427](https://github.com/StochasticTree/stochtree/pull/427)
* Fix the conditional posterior of the random effects variance components, which was missing factors of one half in its inverse gamma shape and scale [#428](https://github.com/StochasticTree/stochtree/pull/428)
* Fix an uninitialized starting value when initializing cloglog forests in R, which could crash or corrupt the outcome data for binary and ordinal models with a cloglog link [#420](https://github.com/StochasticTree/stochtree/pull/420)
* Fix cumulative residual and cached-prediction corruption in `UpdateResidualEntireForest` (and duplicate initial residual subtraction in R `bcf()`), which caused unstandardized (`standardize = FALSE`) models with nonzero outcome means to diverge [#437](https://github.com/StochasticTree/stochtree/issues/437)
* Cast treatment (`Z_train`, `Z_test`, `Z`) and propensity arrays to `float64` in Python `BCFModel`, fixing boolean matrix multiplication in the `tau_0` update when `Z_train` has `bool` dtype [#436](https://github.com/StochasticTree/stochtree/issues/436)
* Fix observation ordering in Python `BARTModel.sample_posterior_predictive` for binary outcomes (`probit` and `cloglog`) when `num_draws_per_sample > 1`, using `np.repeat` instead of `np.tile` so reshaped `(n, num_samples, num_draws_per_sample)` draws align with each observation [#435](https://github.com/StochasticTree/stochtree/issues/435)
* Remove the deprecated `probit_outcome_model` flag from `general_params` (raising an error directing users to `OutcomeModel(outcome = 'binary', link = 'probit')`), update Python `BARTModel` and `BCFModel` string/summary methods to inspect `outcome_model`, and preserve backward-compatible deserialization of legacy JSON models containing `probit_outcome_model` [#434](https://github.com/StochasticTree/stochtree/issues/434)
* Fix the leaf scale variance conditional in `LeafNodeHomoskedasticVarianceModel`, which previously halved the inverse-gamma prior shape and scale (sampling under `IG(a/2, b/2)` instead of the documented `IG(a, b)`), and align Python `BARTModel`'s continuous default `sigma2_leaf_scale` to `var(resid) / (2 * num_trees)` to match R `bart()` [#429](https://github.com/StochasticTree/stochtree/issues/429)
* Fix `observation_weights` handling across BART and BCF (R, Python, and C++): convert user-supplied precision weights `w_i` to variance multipliers `1 / w_i` (with `w_i = 0` mapped to `+inf` for zero-precision / prior-sampling mode), pass dataset weights to Python's global `sigma^2` update and exclude zero-weight observations from `n / 2`, and apply observation weights to probit latent draws, random effects, and BCF `tau_0` / `adaptive_coding` updates [#433](https://github.com/StochasticTree/stochtree/issues/433)
* Fix non-contiguous and read-only NumPy array handling in Python `Dataset`, `RandomEffectsDataset`, `Residual`, `BARTModel`, and `BCFModel` (such as column slices `data[:, j]` or reversed slices `w[::-1]`), enforcing contiguous buffers in both the Python wrappers and `pybind11` bindings [#450](https://github.com/StochasticTree/stochtree/issues/450)
* Fix `keep_vars` and `drop_vars` handling across Python `BARTModel` and `BCFModel` (supporting lists and 1D NumPy arrays of column names or indices across all forests) and copy per-forest `variable_weights` arrays so masks do not leak between forests or mutate caller inputs [#448](https://github.com/StochasticTree/stochtree/issues/448)
* Rescale fixed `sigma2_init` by `y_std^2` (`outcome_scale^2` in R) in `sample_posterior_predictive` / `sampleBARTPosteriorPredictive` / `sampleBCFPosteriorPredictive` when `sample_sigma2_global = FALSE` without a variance forest [#451](https://github.com/StochasticTree/stochtree/issues/451)
* Route missing (`NaN`) covariate values to the right child in `Tree::DefaultChild` (used by `EvaluateTree` during prediction and forest tracker reconstitution) and guard `SplitTrueCategorical` against `NaN` values, matching the tree sampler and GFR feature presorting [#449](https://github.com/StochasticTree/stochtree/issues/449)
* Fix GFR numeric cutpoint thinning in `FeatureCutpointGrid::ScanNumericCutpoints`, which previously never closed the current bin (or any subsequent bin in the node) whenever the observation at `stride_length == step_size` was tied with the next observation [#447](https://github.com/StochasticTree/stochtree/issues/447)
* Fix `NaN` predictions and unbounded positive drift in binary and ordinal complementary log-log (`cloglog`) BART models by sampling truncated-exponential latent variables before each GFR and MCMC forest sweep, synchronizing full forest predictions in C++ after each tree update, hardening truncated-exponential sampling and split evaluation against underflow/overflow, fixing binary `previous_model_json` warm-starts and low-level `kCloglogOrdinal` initialization, rejecting unsupported `rfx` + `cloglog` combinations, and forwarding `cloglog_forest_shape` and `cloglog_forest_rate` by name in R `createForestModelConfig` [#445](https://github.com/StochasticTree/stochtree/issues/445)
* Remove multi-threaded chunking from `AccumulateSuffStatProposed`, fixing a bug where MCMC grow proposals with `num_threads > 1` skipped the last `size % num_threads` observations in nodes of size `>= 100 * num_threads` [#459](https://github.com/StochasticTree/stochtree/issues/459)
* Reject unseen random effects group labels in Python `BARTModel.predict`, `BCFModel.predict`, and `RandomEffectsContainer` (matching R `predict`), and replace mutating `std::map::operator[]` lookups with `const` bounds-checked lookups in `LabelMapper` and `CategorySampleTracker` so missing labels raise an error instead of returning index `0` and mutating serialized label maps [#458](https://github.com/StochasticTree/stochtree/issues/458)
* Propagate variance-forest weights $\exp(f(x_i))$ into `rfx_dataset_train` across BART and BCF (Python and R) and into BCF's `tau_0` and adaptive coding (`b_0`, `b_1`) updates, preserve existing dataset variance weights when initializing `kLogLinearVariance` forests, run MCMC rather than GFR on Python `BCFModel`'s variance forest during MCMC iterations, and forward calibrated `variance_forest_shape`, `variance_forest_scale`, and `var_forest_leaf_init` (with `variance_forest_init` accepted as a backward-compatible alias) in R `bcf()` [#457](https://github.com/StochasticTree/stochtree/issues/457)
* Fix `previous_model_json` warm-starts and multi-chain resets across BART and BCF: set `num_gfr = 0` when `previous_model_json` is supplied (Python and R), default Python `BCFModel`'s `previous_model_warmstart_sample_num` to `prev_num_samples - 1`, pass `is_mean_model = False` when restoring variance forests in Python, traverse trees parents-first in `FeatureUnsortedPartition::ReconstituteFromTree` (and clear `deleted_nodes_` in `Tree::Reset` / `Tree::Init`), reset leaf scales at the start of each cold chain (`num_gfr = 0`, `num_chains > 1`) without mutating 2D `sigma2_leaf_init` arrays in Python, and update `forest_model_config_tau` rather than `forest_model_config_mu` during GFR in R `bcf()` [#460](https://github.com/StochasticTree/stochtree/issues/460), [#461](https://github.com/StochasticTree/stochtree/issues/461)
* Fix GFR cutpoint enumeration, DataFrame/data.frame covariate preprocessing, and upfront input validation across BART and BCF: compare ordered categorical cutpoint edge cases as `double` rather than `uint32_t` in `FeatureCutpointGrid::CalculateStridesOrderedCategorical` (fixing missing GFR splits on two-valued non-integer or negative covariates), default Python `BARTModel`'s `num_features_subsample` to `X_train_processed.shape[1]` rather than `X_train.shape[1]` (fixing under-sampled one-hot categorical splits in GFR and crashes when unsupported columns are dropped), fix pandas string (`str` and `object`), single-level categorical, and numeric/boolean `Sparse` column handling in `CovariatePreprocessor`, support `logical` columns and single-level `factor`/`character` columns in R preprocessing, reject NumPy prediction/test arrays when `CovariatePreprocessor` was fit on a DataFrame with categorical/string/dropped columns, and raise clear upfront errors for multi-column or constant `y_train` and missing test-set companion inputs (`rfx_group_ids_test`, `propensity_test`, `leaf_basis_test`, `Z_test`) [#461](https://github.com/StochasticTree/stochtree/issues/461)
* Fix binary and ordinal link-model bugs across BART and BCF: include the `tau_0` treatment intercept in probit BCF's latent-variable draws during GFR and MCMC (Python and R), persist the caller's minimum class label (`cloglog_min_label`) across BART cloglog models and JSON serialization so `predict(..., scale = "class")` and posterior predictive draws preserve `0`- or `1`-based training labels, reject unsupported `link = "cloglog"` in `BCFModel` and `bcf()`, and sample probit latent variables in log-probability space (`log_ndtr` / `ndtri_exp` in Python, `pnorm` / `qnorm(..., log.p = TRUE)` in R) so extreme linear predictors never round to `0` or `1` or produce infinite or wrong-sign draws [#461](https://github.com/StochasticTree/stochtree/issues/461)
* Fix random-effects validation, basis construction, prior initialization, and scikit-learn forwarding across BART and BCF: reject out-of-range 64-bit integer `rfx_group_ids` outside signed 32-bit bounds (`[-2^31, 2^31 - 1]`) in Python wrappers and `pybind11` bindings instead of truncating or segfaulting, enforce internal basis construction (ignoring user-supplied `rfx_basis_train` / `rfx_basis_test` / `rfx_basis` with a warning) when `model_spec` is `"intercept_only"` or `"intercept_plus_treatment"` across Python and R, initialize group parameters `xi_init` at zero so initial random effects match the tracker and residuals, reject non-diagonal `group_parameter_prior_cov` matrices across high- and low-level APIs, clarify `random_effects_params` documentation (and fix the `group_parameter_prior_mean` spelling in R docs), and pass `ensure_2d = False` when validating 1D `rfx_group_ids` in `StochTreeBARTRegressor` and `StochTreeBARTBinaryClassifier` [#461](https://github.com/StochasticTree/stochtree/issues/461)
* Fix JSON serialization, single-draw / single-row / single-group output shapes, multi-chain `keep_burnin`, mean-forest-disabled BART models, and posterior predictive RNG seeding across BART and BCF: preserve 1D vector shapes and support read-only NumPy arrays in Python `JSONSerializer` (fixing `to_json()` / `pickle` on 1-covariate models, 1-draw models, and pandas `float64`/`int32` categoricals), avoid dropping singleton observation, group, or posterior-draw axes in `predict`, `sample`, and `RandomEffectsContainer.extract_parameter_samples`, allocate `num_burnin * num_chains` retained samples when `keep_burnin = TRUE` across multi-chain runs, fix Python `BCFModel.from_json_string_list` when `sample_sigma2_leaf` or `adaptive_coding` is enabled, disable leaf-scale sampling and retain `y_bar` in `BARTModel` / `bart()` when `mean_forest_params = list(num_trees = 0)`, and use `self.rng` (plus an optional `random_seed` argument in Python and R) for posterior predictive sampling [#461](https://github.com/StochasticTree/stochtree/issues/461)
* Fix `ForestContainer` / `ForestSamples` / `Forest` metadata synchronization, bounds checking, and BCF kernel propensity evaluation across C++, Python, and R: keep `num_trees` and container properties synchronized across JSON deserialization, `collapse`, `combine_forests`, and `merge_forest`, validate forest, tree, and node indices across `ForestContainer`, `TreeEnsemble`, and `Tree` accessors, expose `PredictRawSingleTree` and replace deprecated `np.Inf` with `np.inf` in Python `ForestContainer` and `Forest`, fix `set_root_leaves(forest_num, leaf_value)` in Python and R (and `Forest.sum_leaves_squared` / `Forest.get_granular_split_counts` in Python), and evaluate BCF's internal `bart_propensity_model` on preprocessed covariates with `terms = "y_hat"` and `type = "mean"` in `compute_forest_leaf_indices` / `computeForestLeafIndices` [#461](https://github.com/StochasticTree/stochtree/issues/461)
* Guard post-fit methods on unfitted models and uninitialized containers across Python and R: warn and exit gracefully in Python `BARTModel.summary()` and `BCFModel.summary()` when called before `sample()`, return descriptive empty-container strings from `print()` / `str()` / `repr()` on uninitialized `RandomEffectsContainer` (Python) and `RandomEffectSamples` (R) objects instead of crashing, and raise `NotSampledError` upfront across unfitted `BARTModel` / `BCFModel` methods (`predict`, `compute_contrast`, `compute_posterior_interval`, `sample_posterior_predictive`, `to_json`, `has_term`, `extract_parameter`), `plot_parameter_trace`, `compute_forest_leaf_indices`, `compute_forest_max_leaf_index`, `RandomEffectsContainer`, and `CovariatePreprocessor` [#474](https://github.com/StochasticTree/stochtree/issues/474)

Fixes in [#425](https://github.com/StochasticTree/stochtree/pull/425), [#426](https://github.com/StochasticTree/stochtree/pull/426), [#428](https://github.com/StochasticTree/stochtree/pull/428), and [#429](https://github.com/StochasticTree/stochtree/issues/429) change sampler output, as do [#427](https://github.com/StochasticTree/stochtree/pull/427) and [#449](https://github.com/StochasticTree/stochtree/issues/449) for covariates with missing values, [#447](https://github.com/StochasticTree/stochtree/issues/447) for numeric covariates with tied values under GFR, [#445](https://github.com/StochasticTree/stochtree/issues/445) for cloglog models (and R models passing non-default `cutpoint_grid_size` or `num_features_subsample` via `createForestModelConfig`), [#459](https://github.com/StochasticTree/stochtree/issues/459) for MCMC models run with `num_threads > 1`, [#457](https://github.com/StochasticTree/stochtree/issues/457) for models fit with a variance forest, and [#460](https://github.com/StochasticTree/stochtree/issues/460) / [#461](https://github.com/StochasticTree/stochtree/issues/461) for models warm-started from `previous_model_json`, Python multi-chain runs with `num_gfr = 0`, R `bcf()` runs with `sample_sigma2_leaf = TRUE` on the treatment forest during GFR, Python `BARTModel` GFR runs on DataFrames with unordered categorical or string columns, GFR runs on two-valued non-integer or negative covariates, and probit BART and BCF runs, as well as BCF random-effects runs with non-zero `working_parameter_prior_mean` or `group_parameter_prior_mean` and Python `sample_posterior_predictive` calls (which now draw from the model's `random_seed`-initialized `Generator` rather than legacy global `np.random`), so results for a given random seed will differ from previous versions.

## Documentation and Other Maintenance

* Remove unused variables flagged by compiler warnings [#417](https://github.com/StochasticTree/stochtree/pull/417)
* Mark `Log::Fatal` as `[[noreturn]]`, which silences "may be used uninitialized" compiler warnings [#418](https://github.com/StochasticTree/stochtree/pull/418)
* Explicitly initialize variables in the R forest initialization and sampling code [#421](https://github.com/StochasticTree/stochtree/pull/421)
* Use shallow clones and canonical `.git` URLs for git submodules [#422](https://github.com/StochasticTree/stochtree/pull/422)
* Updated Eigen version to 5.0.1, which also fixes builds on PowerPC without VSX support [#424](https://github.com/StochasticTree/stochtree/pull/424)
* Add absolute tolerance to several python floating point comparison tests [#430](https://github.com/StochasticTree/stochtree/pull/430).
* Add exact-posterior tests of the MCMC tree sampler in R and Python, which check that a long chain on a small problem reproduces the analytically enumerated posterior over trees [#431](https://github.com/StochasticTree/stochtree/pull/431)
* Add wheel builds and package metadata support for Python 3.15 and migrate Apple Silicon wheel CI off deprecated `macos-14` to `macos-15` [#432](https://github.com/StochasticTree/stochtree/issues/432)

# stochtree 0.4.5

## Bug Fixes

* Fix `IndexError` when sampling a mean-only Python BART model with categorical covariates; the excluded-variable weight zero-out is now guarded by the forest-inclusion flags, matching the R implementation [#411](https://github.com/StochasticTree/stochtree/pull/411)
* Fix ordinal class prediction bug in R BART [#399](https://github.com/StochasticTree/stochtree/issues/399)

# stochtree 0.4.4

## Documentation and Other Maintenance

* Switch sampling default to single-threaded execution (`num_threads = 1`) in both R and Python [#396](https://github.com/StochasticTree/stochtree/pull/396). This prevents CRAN pre-checks from failing due to limitations on core usage and also avoid unintentional default interaction with users' own multi-core setups.

# stochtree 0.4.3

## Bug Fixes

* Fix serialization / deserialization roundtrip bugs in BART and BCF [#393](https://github.com/StochasticTree/stochtree/issues/393)
* Safely handle / cast `float32` inputs in python BART / BCF [#389](https://github.com/StochasticTree/stochtree/issues/389)
* Fix ordinal cloglog probability transform for K>=4 categories [#382](https://github.com/StochasticTree/stochtree/pull/382)
* Fixed bug that separated homogeneous parametric treatment effect term (`tau_0`) from treatment effect forest predictions (`tau(x)`), only including the latter in `tau` for BCF predictions when a parametric term is included in the model [#377](https://github.com/StochasticTree/stochtree/pull/377)
* Fixed BCF prediction bug for prognostic function and mu(X) when adaptive coding is used and the tau(x) forest is not also requested by a prediction call [#377](https://github.com/StochasticTree/stochtree/pull/377)
* Fixed R BCF prediction bug when covariates are passed as dataframes and an internal propensity is sampled [#374](https://github.com/StochasticTree/stochtree/issues/374)

# stochtree 0.4.2

## New Features

* Added support for parametric treatment effect term in BCF [#309](https://github.com/StochasticTree/stochtree/pull/309/)
* Added support for observation-level weights passed as data arguments to BART and BCF [#333](https://github.com/StochasticTree/stochtree/pull/333)

## Bug Fixes

* Include boost headers in `sdist` for Python package [#362](https://github.com/StochasticTree/stochtree/pull/362)
* Fixed prediction bug for cloglog BART in R [#361](https://github.com/StochasticTree/stochtree/pull/361)
* Fixed assignment bug in RFX category tracker data structure [#360](https://github.com/StochasticTree/stochtree/pull/360)
* Fixed prediction bugs in binary classification sklearn wrapper [#359](https://github.com/StochasticTree/stochtree/pull/359)
* Fixed several initialization, sampling and prediction bugs for cloglog [#357](https://github.com/StochasticTree/stochtree/pull/357)
* Fixed num_threads pass-through bug in R BART [#339](https://github.com/StochasticTree/stochtree/pull/339)
* Fixed probit offset bug in R and Python [#337](https://github.com/StochasticTree/stochtree/pull/337)
* Standardized multi-chain BCF handling of internal propensity models [#334](https://github.com/StochasticTree/stochtree/pull/334)
* Fixed multi-chain BCF bugs with the parametric intercept term in R and Python [#326](https://github.com/StochasticTree/stochtree/pull/326)
* Fixed indexing bugs for multivariate treatment BCF in Python [#326](https://github.com/StochasticTree/stochtree/pull/326)
* Convert binary factor-valued treatments to 0/1 binary numeric treatment in `bcf()` R function [#332](https://github.com/StochasticTree/stochtree/pull/332)

## Documentation and Other Maintenance

* Add support for python 3.14 and drop 3.8 and 3.9 [#363](https://github.com/StochasticTree/stochtree/pull/363)

# stochtree 0.4.1

## Documentation and Other Maintenance

* Converted all R man page titles to title case [#310](https://github.com/StochasticTree/stochtree/pull/310)
* Updated Python `summary()` methods to print directly to console rather than return a summary string [#310](https://github.com/StochasticTree/stochtree/pull/310)
* Updated vendored pybind11 dependency to version 3.0.2 [#310](https://github.com/StochasticTree/stochtree/pull/310)

# stochtree 0.4.0

## New Features

* Added support for ordinal outcome modeling through complementary log-log link function in the BART models ([#196](https://github.com/StochasticTree/stochtree/pull/196))
* Added `__str__`, `__repr__`, `summary`, and `extract_parameter` methods in Python for the `BARTModel` and `BCFModel` classes ([#298](https://github.com/StochasticTree/stochtree/pull/298))
* Added plotting utility function (`plot_parameter_trace`) in Python that operates on both the `BARTModel` and `BCFModel` classes ([#298](https://github.com/StochasticTree/stochtree/pull/298))
* Added vignettes for summary / model inspection utilities in both R and Python ([#298](https://github.com/StochasticTree/stochtree/pull/298))
* Added `print` methods in R and `__str__` methods in Python for the forest container and random effects container objects ([#298](https://github.com/StochasticTree/stochtree/pull/298))
* Updated R documentation to group related functions into topics ([#302](https://github.com/StochasticTree/stochtree/pull/302)):
  * `BARTSerialization`
  * `BCFSerialization`
  * `ForestSamplesSerialization`
  * `RandomEffectSamplesSerialization`
  * `DataPreprocessing`
  * `ForestKernelComputation`
  * `ForestStateManagement`
  * `RandomEffectStateManagement`
* Converted the following R function names from snake case to camel case ([#302](https://github.com/StochasticTree/stochtree/pull/302)):
  * `compute_bart_posterior_interval` -> `computeBARTPosteriorInterval`
  * `compute_bcf_posterior_interval` -> `computeBCFPosteriorInterval`
  * `compute_contrast_bart_model` -> `computeContrastBARTModel`
  * `compute_contrast_bcf_model` -> `computeContrastBCFModel`
  * `extract_parameter` -> `extractParameter`
  * `sample_bart_posterior_predictive` -> `sampleBARTPosteriorPredictive`
  * `sample_bcf_posterior_predictive` -> `sampleBCFPosteriorPredictive`

## Bug Fixes

* Fixed status logging bugs for multi-chain R MCMC loops ([#298](https://github.com/StochasticTree/stochtree/pull/298))

# stochtree 0.3.1

## New Features

* Replaced C++ standard library distributions (`discrete_distribution`, `uniform_real_distribution`, `normal_distribution`, and `gamma_distribution`) with custom implementations for cross-platform reproducibility.
* Substituted custom implementations for base R `mean()`, `var()`, and `sd()` in the preprocessing logic of the R `bart()` and `bcf()` functions for enhanced numeric stability across platforms.

# stochtree 0.3.0

## New Features

* Added `print`, `summary`, `plot`, and `extract_parameter` generic functions in R for the `bartmodel` and `bcfmodel` classes ([#271](https://github.com/StochasticTree/stochtree/pull/271))
* Added sklearn-compatible estimator wrapper for `BARTModel` in Python ([#270](https://github.com/StochasticTree/stochtree/pull/270))

## Bug Fixes

* Fix R bug where our approach to temporarily modifying users' RNG state failed if `.Random.seed` did not exist (i.e. if the R RNG hadn't yet been accessed by an R session) ([#258](https://github.com/StochasticTree/stochtree/issues/258))
* Fix prediction bug for R BART models with random effects with labels that aren't straightforward `1:num_groups` integers when only `y_hat` is requested ([#256](https://github.com/StochasticTree/stochtree/pull/256))
* Fix issue with C++ standard specification in Windows R package config ([#276](https://github.com/StochasticTree/stochtree/pull/276))

# stochtree 0.2.1

## Bug Fixes

* Fix prediction bug for univariate random effects models in R ([#248](https://github.com/StochasticTree/stochtree/pull/248))
* Fix prediction bug for Python BART and BCF models with random effects with labels that aren't straightforward `0:(num_groups-1)` integers ([#256](https://github.com/StochasticTree/stochtree/pull/256))

## Other Changes

* Encode expectations about which combinations of BART / BCF features work together and ensure warning ([#250](https://github.com/StochasticTree/stochtree/pull/250))

# stochtree 0.2.0

## New Features

* Support for multithreading in various elements of the GFR and MCMC algorithms ([#182](https://github.com/StochasticTree/stochtree/pull/182))
* Support for binary outcomes in BART and BCF with a probit link ([#164](https://github.com/StochasticTree/stochtree/pull/164))
* Enable "restricted sweep" of tree algorithms over a handful of trees ([#173](https://github.com/StochasticTree/stochtree/pull/173))
* Support for multivariate treatment in R ([#183](https://github.com/StochasticTree/stochtree/pull/183))
* Enable modification of dataset variables (weights, etc...) via low-level interface ([#194](https://github.com/StochasticTree/stochtree/pull/194))

## Computational Improvements

* Modified default random effects initialization ([#190](https://github.com/StochasticTree/stochtree/pull/190))
* Avoid double prediction on training set ([#178](https://github.com/StochasticTree/stochtree/pull/178))

## Bug Fixes

* Fixed indexing bug in cleanup of grow-from-root (GFR) samples in BART and BCF models
* Avoid using covariate preprocessor in `computeForestLeafIndices` function when a `ForestSamples` object is provided (rather than a `bartmodel` or `bcfmodel` object)
* Correctly compute feature-specific split counts in R and Python ([#220](https://github.com/StochasticTree/stochtree/issues/220))
* Avoid override of user-specified `num_burnin` parameter in BCF models with an internal propensity score ([#222](https://github.com/StochasticTree/stochtree/issues/222))
* Outcome predictions correctly incorporate adaptive coding of untreated observations in BCF with binary treatment ([#231](https://github.com/StochasticTree/stochtree/issues/231))

## Documentation Improvements

* Clarify structure / layout of samples when users request multiple chains in BART and BCF models ([#220](https://github.com/StochasticTree/stochtree/issues/220))

## Other Changes

* Standardized naming conventions for data elements of BART and BCF models across R and Python interfaces
    * Covariates / features are always referred to as "`X`"
    * Treatment is always referred to as "`Z`"
    * Propensity scores are referred to as "`propensity`" (rather than "`pi`")
    * Outcomes are referred to as "`y`"
    * Basis vectors for leaf-wise regression models in forest terms are referred to as "`leaf_basis`"
    * Group labels for additive random effects models are referred to as "`rfx_group_ids`"
    * Basis vectors for additive random effects models are referred to as "`rfx_basis`"
* Run-time checks for variables that are treated as continuous but have many "ties" (which presents issues with the current GFR algorithm) when only GFR samples are requested ([#243](https://github.com/StochasticTree/stochtree/pull/243))

# stochtree 0.1.1

* Fixed initialization bug in several R package code examples for random effects models

# stochtree 0.1.0

* Initial release on CRAN.
* Support for sampling stochastic tree ensembles using two algorithms: MCMC and Grow-From-Root (GFR)
* High-level model types supported:
    * Supervised learning with constant leaves or user-specified leaf regression models
    * Causal effect estimation with binary or continuous treatments
* Additional high-level modeling features:
    * Forest-based variance function estimation (heteroskedasticity)
    * Additive (univariate or multivariate) group random effects
    * Multi-chain sampling and support for parallelism
    * "Warm-start" initialization of MCMC forest samplers via the Grow-From-Root (GFR) algorithm
    * Automated preprocessing / handling of categorical variables
* Low-level interface:
    * Ability to combine a forest sampler with other (additive) model terms, without using C++
    * Combine and sample an arbitrary number of forests or random effects terms
