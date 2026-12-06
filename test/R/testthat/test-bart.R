test_that("MCMC BART", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  noise_sd <- 1
  y <- f_XW + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # 1 chain, no thinning
  general_param_list <- list(num_chains = 1, keep_every = 1)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 3 chains, no thinning
  general_param_list <- list(num_chains = 3, keep_every = 1)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 1 chain, thinning
  general_param_list <- list(num_chains = 1, keep_every = 5)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 3 chains, thinning
  general_param_list <- list(num_chains = 3, keep_every = 5)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Generate simulated data with a leaf basis
  n <- 100
  p <- 5
  p_w <- 2
  X <- matrix(runif(n * p), ncol = p)
  W <- matrix(runif(n * p_w), ncol = p_w)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5 * W[, 1]) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5 * W[, 1]) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5 * W[, 1]) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5 * W[, 1]))
  noise_sd <- 1
  y <- f_XW + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  W_test <- W[test_inds, ]
  W_train <- W[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # 3 chains, thinning, leaf regression
  general_param_list <- list(num_chains = 3, keep_every = 5)
  mean_forest_param_list <- list(sample_sigma2_leaf = FALSE)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list,
      mean_forest_params = mean_forest_param_list
    )
  )

  # 3 chains, thinning, leaf regression with a scalar leaf scale
  general_param_list <- list(num_chains = 3, keep_every = 5)
  mean_forest_param_list <- list(
    sample_sigma2_leaf = FALSE,
    sigma2_leaf_init = 0.5
  )
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list,
      mean_forest_params = mean_forest_param_list
    )
  )

  # 3 chains, thinning, leaf regression with a scalar leaf scale, random leaf scale
  general_param_list <- list(num_chains = 3, keep_every = 5)
  mean_forest_param_list <- list(sample_sigma2_leaf = T, sigma2_leaf_init = 0.5)
  expect_warning(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list,
      mean_forest_params = mean_forest_param_list
    )
  )
})

test_that("GFR BART", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  noise_sd <- 1
  y <- f_XW + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # 1 chain, no thinning
  general_param_list <- list(num_chains = 1, keep_every = 1)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 3 chains, no thinning
  general_param_list <- list(num_chains = 3, keep_every = 1)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 1 chain, thinning
  general_param_list <- list(num_chains = 1, keep_every = 5)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 3 chains, thinning
  general_param_list <- list(num_chains = 3, keep_every = 5)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check for error when more chains than GFR forests
  general_param_list <- list(num_chains = 11, keep_every = 1)
  expect_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check for error when more chains than GFR forests
  general_param_list <- list(num_chains = 11, keep_every = 5)
  expect_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )
})

test_that("Warmstart BART", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  noise_sd <- 1
  y <- f_XW + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Run a BART model with only GFR
  general_param_list <- list(num_chains = 1, keep_every = 1)
  bart_model <- bart(
    X_train = X_train,
    y_train = y_train,
    X_test = X_test,
    num_gfr = 10,
    num_burnin = 0,
    num_mcmc = 0,
    general_params = general_param_list
  )

  # Save to JSON string
  bart_model_json_string <- saveBARTModelToJsonString(bart_model)

  # Run a new BART chain from the existing (X)BART model
  general_param_list <- list(num_chains = 3, keep_every = 5)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      previous_model_json = bart_model_json_string,
      previous_model_warmstart_sample_num = 10,
      general_params = general_param_list
    )
  )
  expect_warning(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      previous_model_json = bart_model_json_string,
      previous_model_warmstart_sample_num = 1,
      general_params = general_param_list
    )
  )

  # Generate simulated data with random effects
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  rfx_group_ids <- sample(1:2, size = n, replace = TRUE)
  rfx_basis <- rep(1, n)
  rfx_coefs <- c(-5, 5)
  rfx_term <- rfx_coefs[rfx_group_ids] * rfx_basis
  noise_sd <- 1
  y <- f_XW + rfx_term + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  rfx_group_ids_test <- rfx_group_ids[test_inds]
  rfx_group_ids_train <- rfx_group_ids[train_inds]
  rfx_basis_test <- rfx_basis[test_inds]
  rfx_basis_train <- rfx_basis[train_inds]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Run a BART model with only GFR
  general_param_list <- list(num_chains = 1, keep_every = 1)
  bart_model <- bart(
    X_train = X_train,
    y_train = y_train,
    X_test = X_test,
    rfx_group_ids_train = rfx_group_ids_train,
    rfx_group_ids_test = rfx_group_ids_test,
    rfx_basis_train = rfx_basis_train,
    rfx_basis_test = rfx_basis_test,
    num_gfr = 10,
    num_burnin = 0,
    num_mcmc = 0,
    general_params = general_param_list
  )

  # Save to JSON string
  bart_model_json_string <- saveBARTModelToJsonString(bart_model)

  # Run a new BART chain from the existing (X)BART model
  general_param_list <- list(num_chains = 4, keep_every = 5)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      previous_model_json = bart_model_json_string,
      previous_model_warmstart_sample_num = 10,
      general_params = general_param_list
    )
  )
  expect_warning(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      previous_model_json = bart_model_json_string,
      previous_model_warmstart_sample_num = 1,
      general_params = general_param_list
    )
  )
})

test_that("BART Predictions", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  noise_sd <- 1
  y <- f_XW + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Run a BART model with only GFR
  general_params <- list(num_chains = 1, sample_sigma2_global = FALSE)
  variance_forest_params <- list(num_trees = 50)
  bart_model <- bart(
    X_train = X_train,
    y_train = y_train,
    X_test = X_test,
    num_gfr = 10,
    num_burnin = 0,
    num_mcmc = 10,
    general_params = general_params,
    variance_forest_params = variance_forest_params
  )

  # Check that cached predictions agree with results of predict() function
  train_preds <- predict(bart_model, X = X_train)
  train_preds_mean_cached <- bart_model$y_hat_train
  train_preds_mean_recomputed <- train_preds$mean_forest_predictions
  train_preds_variance_cached <- bart_model$sigma2_x_hat_train
  train_preds_variance_recomputed <- train_preds$variance_forest_predictions

  # Assertion
  expect_equal(train_preds_mean_cached, train_preds_mean_recomputed)
  expect_equal(train_preds_variance_cached, train_preds_variance_recomputed)
})

test_that("Random Effects BART", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  p_w <- 2
  X <- matrix(runif(n * p), ncol = p)
  W <- matrix(runif(n * p_w), ncol = p_w)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5 * W[, 1]) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5 * W[, 1]) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5 * W[, 1]) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5 * W[, 1]))
  rfx_group_ids <- sample(1:2, size = n, replace = TRUE)
  rfx_basis <- cbind(rep(1, n), runif(n))
  num_rfx_components <- ncol(rfx_basis)
  num_rfx_groups <- length(unique(rfx_group_ids))
  rfx_coefs <- matrix(c(-5, 5, 1, -1), ncol = 2, byrow = T)
  rfx_term <- rowSums(rfx_coefs[rfx_group_ids, ] * rfx_basis)
  noise_sd <- 1
  y <- f_XW + rfx_term + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  W_test <- W[test_inds, ]
  W_train <- W[train_inds, ]
  rfx_group_ids_test <- rfx_group_ids[test_inds]
  rfx_group_ids_train <- rfx_group_ids[train_inds]
  rfx_basis_test <- rfx_basis[test_inds, ]
  rfx_basis_train <- rfx_basis[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Specify no rfx parameters
  general_param_list <- list()
  mean_forest_param_list <- list(sample_sigma2_leaf = FALSE)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list,
      mean_forest_params = mean_forest_param_list
    )
  )

  # Specify all rfx parameters as scalars
  rfx_param_list <- list(
    working_parameter_prior_mean = 1.,
    group_parameter_prior_mean = 1.,
    working_parameter_prior_cov = 1.,
    group_parameter_prior_cov = 1.,
    variance_prior_shape = 1,
    variance_prior_scale = 1
  )
  mean_forest_param_list <- list(sample_sigma2_leaf = FALSE)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      mean_forest_params = mean_forest_param_list,
      random_effects_params = rfx_param_list
    )
  )

  # Specify all relevant rfx parameters as vectors
  rfx_param_list <- list(
    working_parameter_prior_mean = c(1., 1.),
    group_parameter_prior_mean = c(1., 1.),
    working_parameter_prior_cov = diag(1., 2),
    group_parameter_prior_cov = diag(1., 2),
    variance_prior_shape = 1,
    variance_prior_scale = 1
  )
  mean_forest_param_list <- list(sample_sigma2_leaf = FALSE)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      mean_forest_params = mean_forest_param_list,
      random_effects_params = rfx_param_list
    )
  )

  # Specify simpler intercept-only RFX model
  rfx_param_list <- list(
    model_spec = "intercept_only"
  )
  mean_forest_param_list <- list(sample_sigma2_leaf = FALSE)
  expect_no_error({
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_group_ids_test = rfx_group_ids_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      mean_forest_params = mean_forest_param_list,
      random_effects_params = rfx_param_list
    )
    preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "rfx"
    )
  })
})

test_that("Probit BART", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  p_w <- 2
  X <- matrix(runif(n * p), ncol = p)
  W <- matrix(runif(n * p_w), ncol = p_w)
  # fmt: skip
  f_XW <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5 * W[, 1]) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5 * W[, 1]) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5 * W[, 1]) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5 * W[, 1]))
  z <- f_XW + rnorm(n, 0, 1)
  y <- as.numeric(z > 0)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  W_test <- W[test_inds, ]
  W_train <- W[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit probit model
  general_param_list <- list(
    outcome_model = OutcomeModel(outcome = "binary", link = "probit"),
    sample_sigma2_global = F
  )
  mean_forest_param_list <- list(sample_sigma2_leaf = FALSE)
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      leaf_basis_train = W_train,
      leaf_basis_test = W_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list,
      mean_forest_params = mean_forest_param_list
    )
  )

  # Predict from model on linear scale
  expect_no_error({
    preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      type = "posterior",
      scale = "linear"
    )
  })

  # Predict from model on probability scale
  expect_no_error({
    preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      type = "posterior",
      scale = "probability"
    )
  })
})

test_that("Cloglog Binary BART", {
  skip_on_cran()

  # Generate simulated data
  n <- 200
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  f_X <- 2 * (X[, 1] > 0.5) - 1
  prob <- 1 - exp(-exp(f_X))
  y <- rbinom(n, 1, prob)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit cloglog binary model (MCMC only)
  general_param_list <- list(
    outcome_model = OutcomeModel(outcome = "binary", link = "cloglog"),
    sample_sigma2_global = FALSE,
    num_chains = 1
  )
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check model outputs
  expect_true(!is.null(bart_model$y_hat_train))
  expect_true(!is.null(bart_model$y_hat_test))
  expect_true(is.null(bart_model$cloglog_cutpoint_samples))
  expect_equal(nrow(bart_model$y_hat_train), n_train)
  expect_equal(ncol(bart_model$y_hat_train), 10)
  expect_equal(nrow(bart_model$y_hat_test), n_test)
  expect_equal(ncol(bart_model$y_hat_test), 10)

  # Predict from model on linear scale (terms = "y_hat" for single matrix return)
  expect_no_error({
    preds_linear <- predict(
      bart_model,
      X = X_test,
      type = "posterior",
      scale = "linear",
      terms = "y_hat"
    )
  })
  expect_equal(nrow(preds_linear), n_test)
  expect_equal(ncol(preds_linear), 10)

  # Predict from model on probability scale
  expect_no_error({
    preds_prob <- predict(
      bart_model,
      X = X_test,
      type = "posterior",
      scale = "probability",
      terms = "y_hat"
    )
  })
  expect_equal(nrow(preds_prob), n_test)
  expect_equal(ncol(preds_prob), 10)

  # Predict posterior mean on linear scale
  expect_no_error({
    preds_mean <- predict(
      bart_model,
      X = X_test,
      type = "mean",
      scale = "linear",
      terms = "y_hat"
    )
  })
  expect_equal(length(preds_mean), n_test)

  # Predict posterior mean on probability scale
  expect_no_error({
    preds_mean_prob <- predict(
      bart_model,
      X = X_test,
      type = "mean",
      scale = "probability",
      terms = "y_hat"
    )
  })
  expect_equal(length(preds_mean_prob), n_test)

  # Predict class labels
  expect_no_error({
    preds_class <- predict(
      bart_model,
      X = X_test,
      type = "posterior",
      scale = "class",
      terms = "y_hat"
    )
  })
  expect_true(all(preds_class >= 0 & preds_class <= 1))
})

test_that("Cloglog Binary BART with GFR", {
  skip_on_cran()

  # Generate simulated data
  n <- 200
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  f_X <- 2 * (X[, 1] > 0.5) - 1
  prob <- 1 - exp(-exp(f_X))
  y <- rbinom(n, 1, prob)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit cloglog binary model with GFR warmstart
  general_param_list <- list(
    outcome_model = OutcomeModel(outcome = "binary", link = "cloglog"),
    sample_sigma2_global = FALSE,
    num_chains = 1
  )
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check model outputs
  expect_true(!is.null(bart_model$y_hat_train))
  expect_true(!is.null(bart_model$y_hat_test))
  expect_true(is.null(bart_model$cloglog_cutpoint_samples))
  expect_equal(nrow(bart_model$y_hat_train), n_train)
  expect_equal(ncol(bart_model$y_hat_train), 10)
})

test_that("Cloglog Ordinal BART", {
  skip_on_cran()

  # Generate simulated ordinal data (3 categories)
  n <- 300
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  f_X <- 2 * (X[, 1] > 0.5) - 1
  gamma_true <- c(-1.0, 0.5)
  n_categories <- 3

  # Compute ordinal class probabilities
  true_probs <- matrix(0, n, n_categories)
  true_probs[, 1] <- 1 - exp(-exp(gamma_true[1] + f_X))
  true_probs[, 2] <- exp(-exp(gamma_true[1] + f_X)) *
    (1 - exp(-exp(gamma_true[2] + f_X)))
  true_probs[, 3] <- 1 - true_probs[, 1] - true_probs[, 2]

  # Generate ordinal outcomes (1-indexed)
  y <- sapply(1:n, function(i) {
    sample(1:n_categories, 1, prob = true_probs[i, ])
  })

  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit cloglog ordinal model (MCMC only)
  general_param_list <- list(
    outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
    sample_sigma2_global = FALSE,
    num_chains = 1
  )
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check model outputs
  expect_true(!is.null(bart_model$y_hat_train))
  expect_true(!is.null(bart_model$y_hat_test))
  expect_true(!is.null(bart_model$cloglog_cutpoint_samples))
  expect_equal(nrow(bart_model$y_hat_train), n_train)
  expect_equal(ncol(bart_model$y_hat_train), 10)
  expect_equal(nrow(bart_model$y_hat_test), n_test)
  expect_equal(ncol(bart_model$y_hat_test), 10)
  # 3 categories means 2 cutpoint rows
  expect_equal(nrow(bart_model$cloglog_cutpoint_samples), 2)
  expect_equal(ncol(bart_model$cloglog_cutpoint_samples), 10)
  expect_equal(bart_model$model_params$cloglog_num_categories, 3)

  # Predict from model on linear scale
  expect_no_error({
    preds_linear <- predict(
      bart_model,
      X = X_test,
      type = "posterior",
      scale = "linear",
      terms = "y_hat"
    )
  })
  expect_equal(nrow(preds_linear), n_test)
  expect_equal(ncol(preds_linear), 10)

  # Predict posterior mean on linear scale
  expect_no_error({
    preds_mean <- predict(
      bart_model,
      X = X_test,
      type = "mean",
      scale = "linear",
      terms = "y_hat"
    )
  })
  expect_equal(length(preds_mean), n_test)

  # Predict class probabilities (posterior mean over samples for each category)
  expect_no_error({
    preds_prob <- predict(
      bart_model,
      X = X_test,
      type = "mean",
      scale = "probability",
      terms = "y_hat"
    )
  })
  expect_equal(nrow(preds_prob), n_test)
  expect_equal(ncol(preds_prob), n_categories)
  # Probabilities for each observation should sum to 1 across categories
  expect_true(all(abs(rowSums(preds_prob) - 1) < 1e-8))

  # Predict class labels (regression test for GH #399)
  expect_no_error({
    preds_class <- predict(
      bart_model,
      X = X_test,
      type = "posterior",
      scale = "class",
      terms = "y_hat"
    )
  })
  # One class label per (observation, posterior sample)
  expect_equal(nrow(preds_class), n_test)
  expect_equal(ncol(preds_class), 10)
  expect_true(all(preds_class >= 1 & preds_class <= n_categories))
})

test_that("Cloglog Ordinal BART with GFR", {
  skip_on_cran()

  # Generate simulated ordinal data (3 categories)
  n <- 300
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  f_X <- 0.5 * (X[, 1] > 0.5) - 0.25
  gamma_true <- c(-0.5, 0.5)
  n_categories <- 3

  # Compute ordinal class probabilities
  true_probs <- matrix(0, n, n_categories)
  true_probs[, 1] <- 1 - exp(-exp(gamma_true[1] + f_X))
  true_probs[, 2] <- exp(-exp(gamma_true[1] + f_X)) *
    (1 - exp(-exp(gamma_true[2] + f_X)))
  true_probs[, 3] <- 1 - true_probs[, 1] - true_probs[, 2]

  # Generate ordinal outcomes (1-indexed)
  y <- sapply(1:n, function(i) {
    sample(1:n_categories, 1, prob = true_probs[i, ])
  })

  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit cloglog ordinal model with GFR warmstart
  general_param_list <- list(
    outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
    sample_sigma2_global = FALSE,
    num_chains = 1
  )
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check model outputs
  expect_true(!is.null(bart_model$y_hat_train))
  expect_true(!is.null(bart_model$y_hat_test))
  expect_true(!is.null(bart_model$cloglog_cutpoint_samples))
  expect_equal(nrow(bart_model$y_hat_train), n_train)
  expect_equal(ncol(bart_model$y_hat_train), 10)
  # 3 categories means 2 cutpoint rows
  expect_equal(nrow(bart_model$cloglog_cutpoint_samples), 2)
  expect_equal(ncol(bart_model$cloglog_cutpoint_samples), 10)
  expect_equal(bart_model$model_params$cloglog_num_categories, 3)
})

test_that("Cloglog BART multi-chain", {
  skip_on_cran()

  # Generate simulated data
  n <- 200
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  f_X <- 2 * (X[, 1] > 0.5) - 1
  prob <- 1 - exp(-exp(f_X))
  y <- rbinom(n, 1, prob)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit cloglog binary model with 2 chains
  general_param_list <- list(
    outcome_model = OutcomeModel(outcome = "binary", link = "cloglog"),
    sample_sigma2_global = FALSE,
    num_chains = 2
  )
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check model outputs: 2 chains x 10 MCMC = 20 total samples
  expect_true(!is.null(bart_model$y_hat_train))
  expect_true(is.null(bart_model$cloglog_cutpoint_samples))
  expect_equal(nrow(bart_model$y_hat_train), n_train)
  expect_equal(ncol(bart_model$y_hat_train), 20)
})

test_that("Cloglog BART JSON round-trip", {
  skip_on_cran()

  # Generate simulated ordinal data (3 categories)
  n <- 200
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  f_X <- 2 * (X[, 1] > 0.5) - 1
  gamma_true <- c(-1.0, 0.5)
  n_categories <- 3
  true_probs <- matrix(0, n, n_categories)
  true_probs[, 1] <- 1 - exp(-exp(gamma_true[1] + f_X))
  true_probs[, 2] <- exp(-exp(gamma_true[1] + f_X)) *
    (1 - exp(-exp(gamma_true[2] + f_X)))
  true_probs[, 3] <- 1 - true_probs[, 1] - true_probs[, 2]
  y <- sapply(1:n, function(i) {
    sample(1:n_categories, 1, prob = true_probs[i, ])
  })

  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit cloglog ordinal model
  general_param_list <- list(
    outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
    sample_sigma2_global = FALSE,
    num_chains = 1
  )
  expect_no_error(
    bart_model <- bart(
      X_train = X_train,
      y_train = y_train,
      X_test = X_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Save to JSON
  json_string <- saveBARTModelToJsonString(bart_model)
  expect_true(nchar(json_string) > 0)

  # Load from JSON
  expect_no_error(
    bart_model_loaded <- createBARTModelFromJsonString(json_string)
  )

  # Check that cloglog parameters survive round-trip
  expect_equal(
    bart_model_loaded$model_params$cloglog_num_categories,
    bart_model$model_params$cloglog_num_categories
  )
  expect_equal(
    bart_model_loaded$cloglog_cutpoint_samples,
    bart_model$cloglog_cutpoint_samples
  )

  # Check that forest predictions survive round-trip
  pred_orig <- predict(
    bart_model,
    X = X_test,
    type = "posterior",
    scale = "linear",
    terms = "y_hat"
  )
  pred_loaded <- predict(
    bart_model_loaded,
    X = X_test,
    type = "posterior",
    scale = "linear",
    terms = "y_hat"
  )
  expect_equal(pred_orig, pred_loaded)
})

test_that("BART with standardize = FALSE handles nonzero outcome mean", {
  skip_on_cran()

  set.seed(123)
  n <- 150
  X <- matrix(runif(n * 2), ncol = 2)
  y_shifted <- 2 * X[, 1] - X[, 2] + rnorm(n, 0, 0.5) + 10.0

  m_std <- bart(
    X_train = X,
    y_train = y_shifted,
    num_gfr = 5,
    num_burnin = 10,
    num_mcmc = 20,
    general_params = list(standardize = TRUE, random_seed = 1)
  )
  m_unstd <- bart(
    X_train = X,
    y_train = y_shifted,
    num_gfr = 5,
    num_burnin = 10,
    num_mcmc = 20,
    general_params = list(standardize = FALSE, random_seed = 1)
  )

  rmse_unstd <- sqrt(mean((rowMeans(m_unstd$y_hat_train) - y_shifted)^2))
  expect_lt(rmse_unstd, 1.0)
  expect_equal(mean(m_unstd$sigma2_global_samples), mean(m_std$sigma2_global_samples), tolerance = 0.35)
})

test_that("Leaf variance conditional deterministically matches IG(a + L/2, b + S/2)", {
  # 1. Exact draw-by-draw match with GlobalHomoskedasticVarianceModel when L == n and sum(leaf^2) == sum(r^2)
  a <- 3.0
  b <- 1.5
  forest <- createForest(3, 1, TRUE, FALSE)
  forest$set_root_leaves(2.0)
  dataset <- createForestDataset(matrix(0.0, nrow = 3, ncol = 1))
  outcome <- createOutcome(rep(2.0, 3))

  rng_leaf <- createCppRNG(12345)
  rng_global <- createCppRNG(12345)
  draws_leaf <- vapply(seq_len(10), function(i) sampleLeafVarianceOneIteration(forest, rng_leaf, a, b), numeric(1))
  draws_global <- vapply(seq_len(10), function(i) sampleGlobalErrorVarianceOneIteration(outcome, dataset, rng_global, a, b), numeric(1))
  expect_equal(draws_leaf, draws_global, tolerance = 0)

  # 2. Exact invariance when trading (a, b) against (0.5 * L, 0.5 * sum(leaf^2)):
  #    (L = 2, leaf = 2.0 -> S = 8.0, a = 3.0, b = 3.5) and
  #    (L = 4, leaf = 1.5 -> S = 9.0, a = 2.0, b = 3.0) both yield IG(4.0, 7.5).
  f1 <- createForest(2, 1, TRUE, FALSE)
  f1$set_root_leaves(2.0)
  f2 <- createForest(4, 1, TRUE, FALSE)
  f2$set_root_leaves(1.5)
  rng1 <- createCppRNG(54321)
  rng2 <- createCppRNG(54321)
  d1 <- vapply(seq_len(10), function(i) sampleLeafVarianceOneIteration(f1, rng1, 3.0, 3.5), numeric(1))
  d2 <- vapply(seq_len(10), function(i) sampleLeafVarianceOneIteration(f2, rng2, 2.0, 3.0), numeric(1))
  expect_equal(d1, d2, tolerance = 0)
})

test_that("BART continuous default sigma2_leaf_scale matches var(resid)/(2*m)", {
  skip_on_cran()

  set.seed(42)
  X <- matrix(runif(80 * 3), ncol = 3)
  y <- 3.0 * X[, 1] + rnorm(80, 0, 1.5)
  m_trees <- 20

  set.seed(7)
  m_def_std <- bart(
    X_train = X,
    y_train = y,
    num_gfr = 0,
    num_burnin = 5,
    num_mcmc = 10,
    general_params = list(standardize = TRUE, random_seed = 7),
    mean_forest_params = list(num_trees = m_trees, sample_sigma2_leaf = TRUE)
  )
  set.seed(7)
  m_exp_std <- bart(
    X_train = X,
    y_train = y,
    num_gfr = 0,
    num_burnin = 5,
    num_mcmc = 10,
    general_params = list(standardize = TRUE, random_seed = 7),
    mean_forest_params = list(
      num_trees = m_trees,
      sample_sigma2_leaf = TRUE,
      sigma2_leaf_scale = 0.5 / m_trees
    )
  )
  expect_equal(m_def_std$sigma2_leaf_samples, m_exp_std$sigma2_leaf_samples, tolerance = 0)

  set.seed(7)
  m_def_unstd <- bart(
    X_train = X,
    y_train = y,
    num_gfr = 0,
    num_burnin = 5,
    num_mcmc = 10,
    general_params = list(standardize = FALSE, random_seed = 7),
    mean_forest_params = list(num_trees = m_trees, sample_sigma2_leaf = TRUE)
  )
  set.seed(7)
  m_exp_unstd <- bart(
    X_train = X,
    y_train = y,
    num_gfr = 0,
    num_burnin = 5,
    num_mcmc = 10,
    general_params = list(standardize = FALSE, random_seed = 7),
    mean_forest_params = list(
      num_trees = m_trees,
      sample_sigma2_leaf = TRUE,
      sigma2_leaf_scale = var(y) / (2 * m_trees)
    )
  )
  expect_equal(m_def_unstd$sigma2_leaf_samples, m_exp_unstd$sigma2_leaf_samples, tolerance = 0)
})

test_that("GFR scans numeric cutpoints across ties on bin boundaries (#447)", {
  # 1. Integer covariate 0..9 repeated 20 times (n = 200 > cutpoint_grid_size = 100)
  x_int <- matrix(rep(0:9, each = 20) * 1.0, ncol = 1)
  y_int <- ifelse(x_int[, 1] > 4.5, 10.0, 0.0)
  m_int <- suppressWarnings(bart(
    X_train = x_int,
    y_train = y_int,
    num_gfr = 1,
    num_burnin = 0,
    num_mcmc = 0,
    general_params = list(
      random_seed = 1,
      keep_gfr = TRUE,
      standardize = FALSE,
      sample_sigma2_global = FALSE,
      sigma2_global_init = 0.01
    ),
    mean_forest_params = list(
      num_trees = 1,
      max_depth = 1,
      sample_sigma2_leaf = FALSE,
      sigma2_leaf_init = 25.0
    )
  ))
  expect_false(m_int$mean_forests$is_leaf_node(0, 0, 0))
  expect_equal(m_int$mean_forests$node_split_threshold(0, 0, 0), 4.0, tolerance = 0)

  # 2. Duplicated continuous covariate with odd step_size = 3 (n = 300, grid = 100)
  # Each bin spans 2 duplicated pairs (4 rows), so bin 37 (1-indexed) ends at unique_vals[74] (~0.4901).
  unique_vals <- seq(0.01, 0.99, length.out = 150)
  x_dup <- matrix(rep(unique_vals, each = 2), ncol = 1)
  y_dup <- ifelse(x_dup[, 1] > 0.493, 10.0, 0.0)
  m_dup <- bart(
    X_train = x_dup,
    y_train = y_dup,
    num_gfr = 1,
    num_burnin = 0,
    num_mcmc = 0,
    general_params = list(
      random_seed = 1,
      keep_gfr = TRUE,
      standardize = FALSE,
      sample_sigma2_global = FALSE,
      sigma2_global_init = 0.01
    ),
    mean_forest_params = list(
      num_trees = 1,
      max_depth = 1,
      sample_sigma2_leaf = FALSE,
      sigma2_leaf_init = 25.0
    )
  )
  expect_false(m_dup$mean_forests$is_leaf_node(0, 0, 0))
  expect_equal(m_dup$mean_forests$node_split_threshold(0, 0, 0), unique_vals[74], tolerance = 0)
})

test_that("Cloglog BART CRAN smoke, validation, and low-level prepare_for_sampler", {
  set.seed(0)
  n <- 80
  p <- 3
  X <- matrix(runif(n * p), ncol = p)
  lam <- 1.5 * sin(2 * pi * X[, 1]) + X[, 2] - 0.5
  s0 <- exp(-exp(lam))
  p0 <- 1 - s0
  s1 <- exp(-exp(lam + 0.5))
  p1 <- s0 * (1 - s1)
  y_bin <- as.numeric(runif(n) > p0)
  u_ord <- runif(n)
  y_ord <- ifelse(u_ord < p0, 0, ifelse(u_ord < p0 + p1, 1, 2))

  # Unskipped lightweight GFR + MCMC smoke checks (binary and 3-category ordinal)
  m_bin_smoke <- bart(
    X_train = X,
    y_train = y_bin,
    num_gfr = 3,
    num_burnin = 0,
    num_mcmc = 5,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "binary", link = "cloglog"),
      random_seed = 1
    ),
    mean_forest_params = list(num_trees = 20)
  )
  expect_true(all(is.finite(m_bin_smoke$y_hat_train)))
  expect_lt(max(abs(m_bin_smoke$y_hat_train)), 15)
  prob_bin_smoke <- predict(
    m_bin_smoke,
    X = X,
    type = "mean",
    terms = "y_hat",
    scale = "probability"
  )
  expect_true(all(is.finite(prob_bin_smoke)))

  m_ord_smoke <- bart(
    X_train = X,
    y_train = y_ord,
    num_gfr = 3,
    num_burnin = 0,
    num_mcmc = 5,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
      random_seed = 1
    ),
    mean_forest_params = list(num_trees = 20)
  )
  expect_true(all(is.finite(m_ord_smoke$y_hat_train)))
  expect_lt(max(abs(m_ord_smoke$y_hat_train)), 15)
  expect_true(all(is.finite(m_ord_smoke$cloglog_cutpoint_samples)))

  # Reject random effects with cloglog (including custom rfx spec without rfx_basis_train)
  groups <- rep(1:4, length.out = n)
  expect_error(
    bart(
      X_train = X,
      y_train = y_bin,
      rfx_group_ids_train = groups,
      num_gfr = 2,
      num_mcmc = 2,
      general_params = list(
        outcome_model = OutcomeModel(outcome = "binary", link = "cloglog")
      ),
      random_effects_params = list(model_spec = "custom")
    ),
    "Random effects with a cloglog link are unsupported"
  )

  # Reject num_trees = 0 with cloglog
  expect_error(
    bart(
      X_train = X,
      y_train = y_bin,
      num_gfr = 0,
      num_mcmc = 2,
      general_params = list(
        outcome_model = OutcomeModel(outcome = "binary", link = "cloglog")
      ),
      mean_forest_params = list(num_trees = 0)
    ),
    "Cloglog link requires a mean forest"
  )

  # Reject single-class outcomes for binary and ordinal cloglog
  y_single <- rep(0, n)
  expect_error(
    bart(
      X_train = X,
      y_train = y_single,
      num_gfr = 2,
      num_mcmc = 2,
      general_params = list(
        outcome_model = OutcomeModel(outcome = "binary", link = "cloglog")
      )
    )
  )
  expect_error(
    bart(
      X_train = X,
      y_train = y_single,
      num_gfr = 2,
      num_mcmc = 2,
      general_params = list(
        outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog")
      )
    )
  )

  # createForestModelConfig named forwarding + leaf_model_type = 4 + low-level prepare_for_sampler
  labels <- c(0, 1, 2, 0, 1, 2)
  X_small <- matrix(runif(12), nrow = 6, ncol = 2)
  f_cfg <- createForestModelConfig(
    feature_types = c(0L, 0L),
    num_trees = 5,
    num_features = 2,
    num_observations = 6,
    variable_weights = c(0.5, 0.5),
    leaf_dimension = 1,
    leaf_model_type = 4,
    cloglog_forest_shape = 3.0,
    cloglog_forest_rate = 4.0,
    cutpoint_grid_size = 50,
    num_features_subsample = 2
  )
  expect_equal(f_cfg$leaf_model_type, 4)
  expect_equal(f_cfg$cloglog_forest_shape, 3.0)
  expect_equal(f_cfg$cloglog_forest_rate, 4.0)
  expect_equal(f_cfg$cutpoint_grid_size, 50)
  expect_equal(f_cfg$num_features_subsample, 2)

  g_cfg <- createGlobalModelConfig(global_error_variance = 1.0)

  # Forest$prepare_for_sampler
  ds_active <- createForestDataset(X_small)
  ds_active$add_auxiliary_dimension(6)
  ds_active$add_auxiliary_dimension(6)
  out_active <- createOutcome(labels)
  fm_active <- createForestModel(ds_active, f_cfg, g_cfg)
  active_forest <- createForest(5, 1, TRUE, FALSE)
  active_forest$prepare_for_sampler(ds_active, out_active, fm_active, 4, 1.5)
  expect_equal(out_active$get_data(), labels, tolerance = 0)
  expect_equal(ds_active$get_auxiliary_data_vector(1), rep(1.5, 6), tolerance = 1e-15)

  # ForestSamples$prepare_for_sampler
  ds_container <- createForestDataset(X_small)
  ds_container$add_auxiliary_dimension(6)
  ds_container$add_auxiliary_dimension(6)
  out_container <- createOutcome(labels)
  fm_container <- createForestModel(ds_container, f_cfg, g_cfg)
  forest_samples <- createForestSamples(5, 1, TRUE, FALSE)
  forest_samples$prepare_for_sampler(ds_container, out_container, fm_container, 4, 1.5)
  expect_equal(out_container$get_data(), labels, tolerance = 0)
  expect_equal(ds_container$get_auxiliary_data_vector(1), rep(1.5, 6), tolerance = 1e-15)
})

test_that("Cloglog BART default GFR+MCMC accuracy, chain resets, and JSON warm-start (#445)", {
  skip_on_cran()

  # 1. Full accuracy reproducer (n = 1000)
  set.seed(0)
  n <- 1000
  p <- 3
  X <- matrix(runif(n * p), ncol = p)
  lam <- 1.5 * sin(2 * pi * X[, 1]) + X[, 2] - 0.5
  s0 <- exp(-exp(lam))
  p0 <- 1 - s0
  s1 <- exp(-exp(lam + 0.5))
  p1 <- s0 * (1 - s1)
  y_bin <- as.numeric(runif(n) > p0)
  u_ord <- runif(n)
  y_ord <- ifelse(u_ord < p0, 0, ifelse(u_ord < p0 + p1, 1, 2))

  m_bin <- bart(
    X_train = X,
    y_train = y_bin,
    num_gfr = 5,
    num_burnin = 0,
    num_mcmc = 20,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "binary", link = "cloglog"),
      random_seed = 1
    )
  )
  expect_true(all(is.finite(m_bin$y_hat_train)))
  expect_lt(max(abs(m_bin$y_hat_train)), 15)
  prob_bin <- predict(
    m_bin,
    X = X,
    type = "mean",
    terms = "y_hat",
    scale = "probability"
  )
  expect_true(all(is.finite(prob_bin)))
  expect_lt(sqrt(mean(((1 - prob_bin) - p0)^2)), 0.16)

  m_ord <- bart(
    X_train = X,
    y_train = y_ord,
    num_gfr = 5,
    num_burnin = 0,
    num_mcmc = 20,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
      random_seed = 1
    )
  )
  expect_true(all(is.finite(m_ord$y_hat_train)))
  expect_lt(max(abs(m_ord$y_hat_train)), 15)
  expect_true(all(is.finite(m_ord$cloglog_cutpoint_samples)))
  prob_ord <- predict(
    m_ord,
    X = X,
    type = "mean",
    terms = "y_hat",
    scale = "probability"
  )
  expect_equal(dim(prob_ord), c(1000, 3))
  expect_true(all(is.finite(prob_ord)))
  expect_lt(sqrt(mean((prob_ord[, 1] - p0)^2)), 0.16)

  # 2. All three MCMC chain-reset paths + JSON warm-start & round-trip (n = 80)
  set.seed(0)
  n_ws <- 80
  X_ws <- matrix(runif(n_ws * p), ncol = p)
  lam_ws <- 1.5 * sin(2 * pi * X_ws[, 1]) + X_ws[, 2] - 0.5
  s0_ws <- exp(-exp(lam_ws))
  p0_ws <- 1 - s0_ws
  s1_ws <- exp(-exp(lam_ws + 0.5))
  p1_ws <- s0_ws * (1 - s1_ws)
  y_bin_ws <- as.numeric(runif(n_ws) > p0_ws)
  u_ord_ws <- runif(n_ws)
  y_ord_ws <- ifelse(u_ord_ws < p0_ws, 0, ifelse(u_ord_ws < p0_ws + p1_ws, 1, 2))

  set.seed(NULL)
  seed_gfr <- sample.int(1000000L, 1L)
  seed_warm_bin <- sample.int(1000000L, 1L)
  seed_warm_ord <- sample.int(1000000L, 1L)
  seed_cold <- sample.int(1000000L, 1L)

  # (a) GFR -> MCMC multi-chain reset with keep_gfr = TRUE
  m_gfr_mcmc_1 <- bart(
    X_train = X_ws,
    y_train = y_ord_ws,
    num_gfr = 3,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
      keep_gfr = TRUE,
      num_chains = 1,
      random_seed = seed_gfr
    ),
    mean_forest_params = list(num_trees = 20)
  )
  m_gfr_mcmc <- bart(
    X_train = X_ws,
    y_train = y_ord_ws,
    num_gfr = 3,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
      keep_gfr = TRUE,
      num_chains = 2,
      random_seed = seed_gfr
    ),
    mean_forest_params = list(num_trees = 20)
  )
  expect_equal(dim(m_gfr_mcmc$y_hat_train), c(n_ws, 11))
  expect_true(all(is.finite(m_gfr_mcmc$y_hat_train)))
  expect_true(all(is.finite(m_gfr_mcmc$cloglog_cutpoint_samples)))
  expect_equal(m_gfr_mcmc$y_hat_train[, 1:7], m_gfr_mcmc_1$y_hat_train, tolerance = 1e-12)

  # (b) previous_model_json warm-start & JSON prediction round-trip (binary & ordinal)
  for (spec in list(
    list(outcome = "binary", y = y_bin_ws, seed = seed_warm_bin),
    list(outcome = "ordinal", y = y_ord_ws, seed = seed_warm_ord)
  )) {
    src <- bart(
      X_train = X_ws,
      y_train = spec$y,
      num_gfr = 3,
      num_burnin = 0,
      num_mcmc = 3,
      general_params = list(
        outcome_model = OutcomeModel(outcome = spec$outcome, link = "cloglog")
      ),
      mean_forest_params = list(num_trees = 20)
    )
    src_json <- saveBARTModelToJsonString(src)
    reloaded <- createBARTModelFromJsonString(src_json)
    expect_equal(
      predict(src, X = X_ws, type = "mean", terms = "y_hat", scale = "probability"),
      predict(reloaded, X = X_ws, type = "mean", terms = "y_hat", scale = "probability"),
      tolerance = 1e-12
    )

    expect_warning(
      warm_1 <- bart(
        X_train = X_ws,
        y_train = spec$y,
        num_gfr = 0,
        num_burnin = 0,
        num_mcmc = 3,
        previous_model_json = src_json,
        general_params = list(
          outcome_model = OutcomeModel(outcome = spec$outcome, link = "cloglog"),
          num_chains = 1,
          random_seed = spec$seed
        ),
        mean_forest_params = list(num_trees = 20)
      ),
      "previous_model_warmstart_sample_num"
    )
    expect_warning(
      warm <- bart(
        X_train = X_ws,
        y_train = spec$y,
        num_gfr = 0,
        num_burnin = 0,
        num_mcmc = 3,
        previous_model_json = src_json,
        general_params = list(
          outcome_model = OutcomeModel(outcome = spec$outcome, link = "cloglog"),
          num_chains = 2,
          random_seed = spec$seed
        ),
        mean_forest_params = list(num_trees = 20)
      ),
      "previous_model_warmstart_sample_num"
    )
    expect_equal(dim(warm$y_hat_train), c(n_ws, 6))
    expect_true(all(is.finite(warm$y_hat_train)))
    expect_equal(warm$y_hat_train[, 1:3], warm_1$y_hat_train, tolerance = 1e-12)
  }

  # (c) Multi-chain cold root reset (num_gfr = 0)
  m_cold_1 <- bart(
    X_train = X_ws,
    y_train = y_ord_ws,
    num_gfr = 0,
    num_burnin = 3,
    num_mcmc = 4,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
      num_chains = 1,
      random_seed = seed_cold
    ),
    mean_forest_params = list(num_trees = 20)
  )
  m_cold <- bart(
    X_train = X_ws,
    y_train = y_ord_ws,
    num_gfr = 0,
    num_burnin = 3,
    num_mcmc = 4,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"),
      num_chains = 2,
      random_seed = seed_cold
    ),
    mean_forest_params = list(num_trees = 20)
  )
  expect_equal(dim(m_cold$y_hat_train), c(n_ws, 8))
  expect_true(all(is.finite(m_cold$y_hat_train)))
  expect_equal(m_cold$y_hat_train[, 1:4], m_cold_1$y_hat_train, tolerance = 1e-12)
})

test_that("MCMC grow proposals include all observations when num_threads > 1", {
  skip_on_cran()

  # Regression test for #459: n = 201 with num_threads = 2 previously processed
  # two chunks of 100 and skipped row 201 during MCMC grow evaluation.
  n <- 201
  X <- matrix(0, nrow = n, ncol = 1)
  X[n, 1] <- 1
  y <- 0.1 * sin(seq_len(n))
  y[n] <- 30

  m1 <- bart(
    X_train = X,
    y_train = y,
    num_gfr = 0,
    num_burnin = 20,
    num_mcmc = 10,
    general_params = list(random_seed = 1, num_threads = 1),
    mean_forest_params = list(num_trees = 50, min_samples_leaf = 1)
  )
  m2 <- bart(
    X_train = X,
    y_train = y,
    num_gfr = 0,
    num_burnin = 20,
    num_mcmc = 10,
    general_params = list(random_seed = 1, num_threads = 2),
    mean_forest_params = list(num_trees = 50, min_samples_leaf = 1)
  )

  expect_gt(m1$mean_forests$get_aggregate_split_counts(1)[1], 0)
  expect_equal(
    m2$mean_forests$get_aggregate_split_counts(1),
    m1$mean_forests$get_aggregate_split_counts(1)
  )
  expect_equal(m2$y_hat_train, m1$y_hat_train, tolerance = 1e-15)
  expect_gt(mean(m2$y_hat_train[n, ]), 20)
})

test_that("Variance forest weights propagate into BART random effects and preserve initial weights", {
  skip_on_cran()

  # 1. Exact scale-invariance identity for #457: with a 1-tree log-linear variance forest,
  # rescaling (sigma2_global_init -> c * sigma2_global_init, var_forest_leaf_init -> v0 / c,
  # var_forest_prior_scale -> b_forest / c) scales exp(f_v(x_i)) by exact 1/c while leaving
  # effective observation variance sigma2_global_init * exp(f_v(x_i)) invariant. Because RFX
  # uses sigma2_global_init * rfx_var_weight[i], y_hat, sigma2_x, and rfx match to 1e-12 iff
  # variance-forest weights exp(f_v(x_i)) are propagated into rfx_dataset_train.
  n <- 40
  group <- rep(1:4, each = n / 4)
  idx <- seq_len(n)
  X <- cbind(sin(idx), cos(idx))
  y <- c(-3.0, -1.0, 1.0, 3.0)[group] + 0.2 * sin(5 * idx)
  c_scale <- 100.0
  set.seed(NULL)
  pair_seed <- sample.int(1000000L, 1L)

  fit_scaled <- function(scale_factor) {
    suppressWarnings(bart(
      X_train = X,
      y_train = y,
      rfx_group_ids_train = group,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 5,
      general_params = list(
        standardize = FALSE,
        sigma2_global_init = scale_factor * 1.5,
        random_seed = pair_seed
      ),
      mean_forest_params = list(
        num_trees = 5,
        min_samples_leaf = 2,
        sigma2_leaf_init = 0.2,
        sigma2_leaf_scale = 0.2
      ),
      variance_forest_params = list(
        num_trees = 1,
        min_samples_leaf = 2,
        var_forest_leaf_init = 0.8 / scale_factor,
        var_forest_prior_shape = 2.5,
        var_forest_prior_scale = 1.2 / scale_factor
      ),
      random_effects_params = list(model_spec = "intercept_only")
    ))
  }

  m1 <- fit_scaled(1.0)
  mc <- fit_scaled(c_scale)
  expect_equal(mc$sigma2_x_hat_train, m1$sigma2_x_hat_train, tolerance = 1e-12)
  expect_equal(mc$y_hat_train, m1$y_hat_train, tolerance = 1e-12)
  expect_equal(
    predict(mc, X = X, rfx_group_ids = group, terms = "rfx"),
    predict(m1, X = X, rfx_group_ids = group, terms = "rfx"),
    tolerance = 1e-12
  )

  # 2. Low-level prepare_for_sampler with leaf_model = 3 preserves existing variance weights
  ds <- createForestDataset(matrix(0, nrow = 3, ncol = 1), variance_weights = c(0.5, 2.0, Inf))
  resid <- createOutcome(c(0, 0, 0))
  f_cfg <- createForestModelConfig(
    feature_types = 0L,
    num_trees = 4,
    num_features = 1,
    num_observations = 3,
    variable_weights = 1.0,
    leaf_dimension = 1,
    leaf_model_type = 3
  )
  g_cfg <- createGlobalModelConfig(global_error_variance = 1.0)
  f_mod <- createForestModel(ds, f_cfg, g_cfg)
  f_act <- createForest(4, 1, TRUE, TRUE)
  f_act$prepare_for_sampler(ds, resid, f_mod, 3, 3.0)
  w_after <- ds$get_variance_weights()
  expect_equal(w_after[1:2], c(1.5, 6.0), tolerance = 1e-14)
  expect_true(is.infinite(w_after[3]))
})

test_that("BART previous_model_json ignores default num_gfr and supports multi-chain warm-start", {
  skip_on_cran()

  n <- 40
  idx <- seq_len(n)
  X <- cbind(sin(idx), cos(idx), idx / n)
  f <- 3.0 * X[, 3] - 1.5
  y <- f + 0.1 * sin(11 * idx)

  prev <- bart(
    X_train = X,
    y_train = y,
    num_gfr = 0,
    num_burnin = 5,
    num_mcmc = 3,
    mean_forest_params = list(num_trees = 5, min_samples_leaf = 2)
  )
  js <- saveBARTModelToJsonString(prev)

  set.seed(NULL)
  pair_seed <- sample.int(1000000L, 1L)
  fresh <- bart(
    X_train = X,
    y_train = y,
    num_mcmc = 3,
    general_params = list(random_seed = pair_seed),
    mean_forest_params = list(num_trees = 5, min_samples_leaf = 2)
  )

  continued_1 <- suppressWarnings(bart(
    X_train = X,
    y_train = y,
    num_mcmc = 3,
    previous_model_json = js,
    previous_model_warmstart_sample_num = 3,
    general_params = list(random_seed = pair_seed, num_chains = 1),
    mean_forest_params = list(num_trees = 5, min_samples_leaf = 2)
  ))

  expect_warning(
    continued <- bart(
      X_train = X,
      y_train = y,
      num_mcmc = 3,
      previous_model_json = js,
      previous_model_warmstart_sample_num = 3,
      general_params = list(random_seed = pair_seed, num_chains = 6),
      mean_forest_params = list(num_trees = 5, min_samples_leaf = 2)
    ),
    "num_gfr will be ignored"
  )
  expect_equal(continued$model_params$num_gfr, 0)
  expect_equal(dim(continued$y_hat_train), c(n, 18))
  expect_false(isTRUE(all.equal(continued$y_hat_train[, 1:3], fresh$y_hat_train)))
  expect_equal(continued$y_hat_train[, 1:3], continued_1$y_hat_train, tolerance = 1e-12)
})

test_that("BART handles logical/1-level categorical columns, non-integer 2-valued GFR covariates, and input checks", {
  skip_on_cran()

  set.seed(461)
  n <- 100
  idx <- seq_len(n)
  df <- data.frame(
    x = runif(n),
    flag = (idx %% 2 == 0),
    const_fac = factor(rep("only", n)),
    const_chr = rep("same", n),
    stringsAsFactors = FALSE
  )
  y <- 2 * df$x + 1.5 * as.numeric(df$flag) + rnorm(n, sd = 0.05)

  m_df <- bart(
    X_train = df,
    y_train = y,
    num_gfr = 3,
    num_burnin = 0,
    num_mcmc = 10,
    general_params = list(random_seed = 7),
    mean_forest_params = list(num_trees = 15)
  )
  expect_true(all(is.finite(m_df$y_hat_train)))
  m_df_rt <- createBARTModelFromJsonString(saveBARTModelToJsonString(m_df))
  expect_equal(
    predict(m_df_rt, X = df, terms = "y_hat", type = "mean"),
    predict(m_df, X = df, terms = "y_hat", type = "mean"),
    tolerance = 1e-10
  )

  # Two-valued non-integer / negative ordered-categorical covariates in GFR (exact 1-tree cutpoint check)
  for (pair in list(c(0.2, 0.7), c(-1.6, 0.6))) {
    X_two <- matrix(ifelse(idx <= n / 2, pair[1], pair[2]), ncol = 1)
    y_two <- ifelse(idx <= n / 2, -5.0, 5.0)
    ds_bin <- createForestDataset(X_two)
    out_bin <- createOutcome(y_two)
    rng_bin <- createCppRNG(-1)
    gcfg_bin <- createGlobalModelConfig(global_error_variance = 0.01)
    fcfg_bin <- createForestModelConfig(
      feature_types = 1L,
      num_trees = 1,
      num_features = 1,
      num_observations = n,
      min_samples_leaf = 1,
      max_depth = 1,
      variable_weights = 1.0,
      leaf_dimension = 1,
      leaf_model_type = 0,
      leaf_model_scale = as.matrix(1.0)
    )
    fm_bin <- createForestModel(ds_bin, fcfg_bin, gcfg_bin)
    fs_bin <- createForestSamples(1, 1, TRUE, FALSE)
    af_bin <- createForest(1, 1, TRUE, FALSE)
    af_bin$set_root_leaves(0.0)
    fm_bin$sample_one_iteration(
      forest_dataset = ds_bin,
      residual = out_bin,
      forest_samples = fs_bin,
      active_forest = af_bin,
      rng = rng_bin,
      forest_model_config = fcfg_bin,
      global_model_config = gcfg_bin,
      keep_forest = TRUE,
      gfr = TRUE,
      num_threads = 1
    )
    expect_false(fs_bin$is_leaf_node(0, 0, 0))
    expect_equal(fs_bin$node_split_threshold(0, 0, 0), pair[1], tolerance = 1e-12)
  }

  # Validation checks
  X_mat <- cbind(df$x, as.numeric(df$flag))
  expect_error(
    bart(X_train = X_mat, y_train = cbind(y[1:(n / 2)], y[1:(n / 2)])),
    "one-column matrix"
  )
  expect_error(
    bart(X_train = X_mat, y_train = rep(3.0, n)),
    "y_train is constant"
  )
  expect_error(
    bart(
      X_train = X_mat,
      y_train = rep(3.0, n),
      general_params = list(standardize = FALSE)
    ),
    "positive scalar"
  )
  expect_error(
    bart(
      X_train = X_mat,
      y_train = y,
      X_test = X_mat[1:10, ],
      rfx_group_ids_train = rep(1:4, length.out = n)
    ),
    "rfx_group_ids_test must be provided"
  )
  expect_error(
    bart(
      X_train = X_mat,
      y_train = y,
      leaf_basis_train = matrix(1, nrow = n, ncol = 1),
      X_test = X_mat[1:10, ]
    ),
    "leaf_basis_test must be provided"
  )
})

test_that("BART cloglog preserves caller class label offset and probit handles extreme eta", {
  skip_on_cran()

  # 1. cloglog-class-label-offset (#461): exact shift invariance between 0-based and 1-based labels
  n <- 30
  x0 <- seq(0.01, 0.99, length.out = n)
  X <- cbind(x0, sin(2 * pi * x0))
  y_ord0 <- ifelse(x0 < 1 / 3, 0, ifelse(x0 < 2 / 3, 1, 2))
  y_bin0 <- as.numeric(y_ord0 > 0)

  set.seed(NULL)
  for (spec in list(
    list(outcome = "ordinal", y0 = y_ord0, vals0 = c(0, 1, 2)),
    list(outcome = "binary", y0 = y_bin0, vals0 = c(0, 1))
  )) {
    pair_seed <- sample.int(1000000L, 1L)
    ppd_seed <- sample.int(1000000L, 1L)
    m0 <- bart(
      X_train = X,
      y_train = spec$y0,
      num_gfr = 2,
      num_burnin = 0,
      num_mcmc = 3,
      general_params = list(
        random_seed = pair_seed,
        outcome_model = OutcomeModel(outcome = spec$outcome, link = "cloglog")
      ),
      mean_forest_params = list(num_trees = 10)
    )
    m1 <- bart(
      X_train = X,
      y_train = spec$y0 + 1,
      num_gfr = 2,
      num_burnin = 0,
      num_mcmc = 3,
      general_params = list(
        random_seed = pair_seed,
        outcome_model = OutcomeModel(outcome = spec$outcome, link = "cloglog")
      ),
      mean_forest_params = list(num_trees = 10)
    )

    expect_equal(m1$y_hat_train, m0$y_hat_train, tolerance = 1e-12)
    expect_equal(
      predict(m1, X = X, terms = "y_hat", scale = "probability"),
      predict(m0, X = X, terms = "y_hat", scale = "probability"),
      tolerance = 1e-12
    )
    classes_0 <- predict(m0, X = X, terms = "y_hat", scale = "class")
    classes_1 <- predict(m1, X = X, terms = "y_hat", scale = "class")
    ppd_0 <- sampleBARTPosteriorPredictive(
      m0,
      X = X,
      num_draws_per_sample = 2,
      random_seed = ppd_seed
    )
    ppd_1 <- sampleBARTPosteriorPredictive(
      m1,
      X = X,
      num_draws_per_sample = 2,
      random_seed = ppd_seed
    )
    expect_true(all(unique(as.vector(classes_0)) %in% spec$vals0))
    expect_equal(classes_1, classes_0 + 1)
    expect_equal(ppd_1, ppd_0 + 1)

    for (pair in list(list(m = m0, cls = classes_0), list(m = m1, cls = classes_1))) {
      js <- saveBARTModelToJsonString(pair$m)
      m_rt <- createBARTModelFromJsonString(js)
      expect_equal(predict(m_rt, X = X, terms = "y_hat", scale = "class"), pair$cls)
      m_comb <- createBARTModelFromCombinedJsonString(list(js))
      expect_equal(predict(m_comb, X = X, terms = "y_hat", scale = "class"), pair$cls)
    }
  }

  # 2. Direct unit tests of sampleProbitLatent on moderate and extreme eta
  set.seed(42)
  m_draws <- 20000
  cases <- list(
    list(y = 1, eta = -1.2, w = NULL),
    list(y = 1, eta = 0.8, w = 2.5),
    list(y = 0, eta = 1.3, w = NULL),
    list(y = 0, eta = -0.6, w = 0.5)
  )
  for (cs in cases) {
    sigma <- if (is.null(cs$w)) 1.0 else 1.0 / sqrt(cs$w)
    alpha <- -cs$eta / sigma
    w_vec <- if (is.null(cs$w)) NULL else rep(cs$w, m_draws)
    z_draws <- sampleProbitLatent(rep(cs$y, m_draws), rep(cs$eta, m_draws), w_vec)
    if (cs$y == 1) {
      expect_true(all(z_draws > 0))
      lam <- dnorm(alpha) / pnorm(alpha, lower.tail = FALSE)
      expected_mean <- cs$eta + sigma * lam
      expected_var <- (sigma^2) * (1 + alpha * lam - lam^2)
    } else {
      expect_true(all(z_draws < 0))
      lam <- dnorm(alpha) / pnorm(alpha)
      expected_mean <- cs$eta - sigma * lam
      expected_var <- (sigma^2) * (1 - alpha * lam - lam^2)
    }
    expect_lt(abs(mean(z_draws) - expected_mean), 0.03)
    expect_lt(abs(var(z_draws) - expected_var), 0.03)
  }

  # Extreme tails (|eta| = 20 and 50) + zero-weight passthrough
  y_ext <- c(rep(1, 1000), rep(0, 1000), rep(1, 1000), rep(0, 1000))
  eta_ext <- c(rep(-20, 1000), rep(20, 1000), rep(-50, 1000), rep(50, 1000))
  z_ext <- sampleProbitLatent(y_ext, eta_ext)
  expect_true(all(is.finite(z_ext)))
  expect_true(all(z_ext[y_ext == 1] > 0))
  expect_true(all(z_ext[y_ext == 0] < 0))
  expect_gt(mean(z_ext[1:1000]), 0.04)
  expect_lt(mean(z_ext[1:1000]), 0.06)
  expect_gt(mean(z_ext[1001:2000]), -0.06)
  expect_lt(mean(z_ext[1001:2000]), -0.04)
  expect_gt(mean(z_ext[2001:3000]), 0.015)
  expect_lt(mean(z_ext[2001:3000]), 0.025)
  expect_gt(mean(z_ext[3001:4000]), -0.025)
  expect_lt(mean(z_ext[3001:4000]), -0.015)
  expect_equal(
    sampleProbitLatent(c(0, 1), c(12.5, -12.5), c(0, 0)),
    c(12.5, -12.5)
  )
})

test_that("BART without mean forest and multi-chain keep_burnin work cleanly (#461)", {
  skip_on_cran()

  set.seed(461)
  n <- 80
  X <- matrix(runif(n * 3), ncol = 3)
  groups <- rep(c(1L, 2L), each = n / 2)
  y_var_only <- 11.0 + rnorm(n, sd = 0.3)
  y_rfx <- 10.0 + 2.0 * (groups == 2L) + rnorm(n, sd = 0.1)

  # 1. Variance-forest-only BART (num_trees = 0 with default sample_sigma2_leaf = TRUE)
  m_var <- bart(
    X_train = X,
    y_train = y_var_only,
    num_gfr = 2,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(random_seed = 1L),
    mean_forest_params = list(num_trees = 0),
    variance_forest_params = list(num_trees = 10)
  )
  expect_false(m_var$model_params$include_mean_forest)
  expect_false(m_var$model_params$sample_sigma2_leaf)
  var_preds <- predict(
    m_var,
    X = X[1:10, , drop = FALSE],
    terms = "variance_forest",
    type = "posterior"
  )
  set.seed(5L)
  z_ref <- array(rnorm(length(var_preds)), dim = dim(var_preds))
  ppd_var <- sampleBARTPosteriorPredictive(
    m_var,
    X = X[1:10, , drop = FALSE],
    num_draws_per_sample = 1,
    random_seed = 5L
  )
  expect_equal(dim(ppd_var), c(10, 4))
  expect_equal(
    ppd_var,
    m_var$model_params$outcome_mean + sqrt(var_preds) * z_ref,
    tolerance = 1e-12
  )

  # 2. Variance-forest + RFX BART without mean forest retains y_bar in y_hat & predict
  m_rfx <- bart(
    X_train = X,
    y_train = y_rfx,
    rfx_group_ids_train = groups,
    X_test = X[1:10, , drop = FALSE],
    rfx_group_ids_test = groups[1:10],
    num_gfr = 2,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(random_seed = 2L),
    mean_forest_params = list(num_trees = 0),
    variance_forest_params = list(num_trees = 10),
    random_effects_params = list(model_spec = "intercept_only")
  )
  expect_equal(dim(m_rfx$y_hat_train), c(n, 4))
  expect_equal(dim(m_rfx$y_hat_test), c(10, 4))
  preds_train <- predict(
    m_rfx,
    X = X,
    rfx_group_ids = groups,
    terms = c("y_hat", "rfx"),
    type = "posterior"
  )
  preds_test <- predict(
    m_rfx,
    X = X[1:10, , drop = FALSE],
    rfx_group_ids = groups[1:10],
    terms = c("y_hat", "rfx"),
    type = "posterior"
  )
  y_bar_rfx <- m_rfx$model_params$outcome_mean
  expect_equal(
    m_rfx$y_hat_train,
    y_bar_rfx + preds_train$rfx_predictions,
    tolerance = 1e-12
  )
  expect_equal(
    m_rfx$y_hat_test,
    y_bar_rfx + preds_test$rfx_predictions,
    tolerance = 1e-12
  )
  expect_equal(
    preds_train$y_hat,
    y_bar_rfx + preds_train$rfx_predictions,
    tolerance = 1e-12
  )
  pred_rfx <- predict(
    m_rfx,
    X = X,
    rfx_group_ids = groups,
    terms = "y_hat",
    type = "mean"
  )
  expect_equal(pred_rfx, rowMeans(m_rfx$y_hat_train), tolerance = 1e-12)

  # 3. Multi-chain keep_burnin = TRUE allocates num_burnin * num_chains draws
  m_kb <- bart(
    X_train = X,
    y_train = y_rfx,
    num_gfr = 2,
    num_burnin = 4,
    num_mcmc = 5,
    general_params = list(
      random_seed = 3L,
      keep_gfr = FALSE,
      keep_burnin = TRUE,
      num_chains = 2
    ),
    mean_forest_params = list(num_trees = 10)
  )
  expect_equal(m_kb$model_params$num_samples, 18)
  expect_equal(dim(m_kb$y_hat_train), c(n, 18))
})
