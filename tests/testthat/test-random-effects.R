test_that("Random Effects BART with Default Numbering", {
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

test_that("Random Effects BART with Default Numbering", {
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

  # Specify no rfx basis directly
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
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      mean_forest_params = mean_forest_param_list
    )
    preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      rfx_group_ids = rfx_group_ids_test,
      rfx_basis = rfx_basis_test,
      type = "posterior",
      terms = "rfx"
    )
  })

  # Intercept-only RFX model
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

test_that("Random Effects BART with Offset Numbering", {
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
  rfx_group_ids <- sample(1:2, size = n, replace = TRUE) + 2
  rfx_basis <- cbind(rep(1, n), runif(n))
  num_rfx_components <- ncol(rfx_basis)
  num_rfx_groups <- length(unique(rfx_group_ids))
  rfx_coefs <- matrix(c(-5, 5, 1, -1), ncol = 2, byrow = T)
  rfx_term <- rowSums(rfx_coefs[rfx_group_ids - 2, ] * rfx_basis)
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

  # Specify no rfx basis directly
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
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      mean_forest_params = mean_forest_param_list
    )
    rfx_preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      rfx_group_ids = rfx_group_ids_test,
      rfx_basis = rfx_basis_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      rfx_group_ids = rfx_group_ids_test,
      rfx_basis = rfx_basis_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Intercept-only RFX model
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
    rfx_preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bart_model,
      X = X_test,
      leaf_basis = W_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Test print method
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
  rfx_output <- capture.output(print(bart_model$rfx_samples))
  expect_true(any(grepl("Random effects container", rfx_output, fixed = TRUE)))
  expect_true(any(grepl(
    bart_model$rfx_samples$num_samples(),
    rfx_output,
    fixed = TRUE
  )))
  expect_true(any(grepl(
    bart_model$rfx_samples$num_components(),
    rfx_output,
    fixed = TRUE
  )))
  expect_true(any(grepl(
    bart_model$rfx_samples$num_groups(),
    rfx_output,
    fixed = TRUE
  )))
})

test_that("Random Effects BCF with Default Numbering", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  # fmt: skip
  mu_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  # fmt: skip
  pi_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (0.2) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (0.4) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (0.6) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (0.8))
  # fmt: skip
  tau_X <- (((0 <= X[, 2]) & (0.25 > X[, 2])) * (0.5) +
    ((0.25 <= X[, 2]) & (0.5 > X[, 2])) * (1.0) +
    ((0.5 <= X[, 2]) & (0.75 > X[, 2])) * (1.5) +
    ((0.75 <= X[, 2]) & (1 > X[, 2])) * (2.0))
  Z <- rbinom(n, 1, pi_X)
  rfx_group_ids <- sample(1:2, size = n, replace = TRUE)
  rfx_basis <- cbind(rep(1, n), runif(n))
  num_rfx_components <- ncol(rfx_basis)
  num_rfx_groups <- length(unique(rfx_group_ids))
  rfx_coefs <- matrix(c(-5, 5, 1, -1), ncol = 2, byrow = T)
  rfx_term <- rowSums(rfx_coefs[rfx_group_ids, ] * rfx_basis)
  noise_sd <- 1
  y <- mu_X + tau_X * Z + rfx_term + rnorm(n, 0, noise_sd)

  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  Z_test <- Z[test_inds]
  Z_train <- Z[train_inds]
  pi_test <- pi_X[test_inds]
  pi_train <- pi_X[train_inds]
  mu_test <- mu_X[test_inds]
  mu_train <- mu_X[train_inds]
  tau_test <- tau_X[test_inds]
  tau_train <- tau_X[train_inds]
  rfx_group_ids_test <- rfx_group_ids[test_inds]
  rfx_group_ids_train <- rfx_group_ids[train_inds]
  rfx_basis_test <- rfx_basis[test_inds, ]
  rfx_basis_train <- rfx_basis[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit a BCF model with random effects by passing the basis directly
  expect_no_error({
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_basis_train = rfx_basis_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10
    )
    rfx_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      rfx_basis = rfx_basis_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      rfx_basis = rfx_basis_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Fit a BCF model with random effects by specifying an "intercept only" model
  expect_no_error({
    rfx_param_list <- list(
      model_spec = "intercept_only"
    )
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      rfx_group_ids_train = rfx_group_ids_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      rfx_group_ids_test = rfx_group_ids_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      random_effects_params = rfx_param_list
    )
    rfx_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Fit a BCF model with random effects by specifying an "intercept plus treatment" model
  expect_no_error({
    rfx_param_list <- list(
      model_spec = "intercept_plus_treatment"
    )
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      rfx_group_ids_train = rfx_group_ids_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      rfx_group_ids_test = rfx_group_ids_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      random_effects_params = rfx_param_list
    )
    rfx_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Test print method
  bcf_model <- bcf(
    X_train = X_train,
    y_train = y_train,
    Z_train = Z_train,
    propensity_train = pi_train,
    rfx_group_ids_train = rfx_group_ids_train,
    X_test = X_test,
    Z_test = Z_test,
    propensity_test = pi_test,
    rfx_group_ids_test = rfx_group_ids_test,
    num_gfr = 10,
    num_burnin = 0,
    num_mcmc = 10,
    random_effects_params = rfx_param_list
  )
  rfx_output <- capture.output(print(bcf_model$rfx_samples))
  expect_true(any(grepl("Random effects container", rfx_output, fixed = TRUE)))
  expect_true(any(grepl(
    bcf_model$rfx_samples$num_samples(),
    rfx_output,
    fixed = TRUE
  )))
  expect_true(any(grepl(
    bcf_model$rfx_samples$num_components(),
    rfx_output,
    fixed = TRUE
  )))
  expect_true(any(grepl(
    bcf_model$rfx_samples$num_groups(),
    rfx_output,
    fixed = TRUE
  )))
})

test_that("Random Effects BCF with Offset Numbering", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  # fmt: skip
  mu_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  # fmt: skip
  pi_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (0.2) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (0.4) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (0.6) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (0.8))
  # fmt: skip
  tau_X <- (((0 <= X[, 2]) & (0.25 > X[, 2])) * (0.5) +
    ((0.25 <= X[, 2]) & (0.5 > X[, 2])) * (1.0) +
    ((0.5 <= X[, 2]) & (0.75 > X[, 2])) * (1.5) +
    ((0.75 <= X[, 2]) & (1 > X[, 2])) * (2.0))
  Z <- rbinom(n, 1, pi_X)
  rfx_group_ids <- sample(1:2, size = n, replace = TRUE) + 2
  rfx_basis <- cbind(rep(1, n), runif(n))
  num_rfx_components <- ncol(rfx_basis)
  num_rfx_groups <- length(unique(rfx_group_ids))
  rfx_coefs <- matrix(c(-5, 5, 1, -1), ncol = 2, byrow = T)
  rfx_term <- rowSums(rfx_coefs[rfx_group_ids - 2, ] * rfx_basis)
  noise_sd <- 1
  y <- mu_X + tau_X * Z + rfx_term + rnorm(n, 0, noise_sd)

  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  Z_test <- Z[test_inds]
  Z_train <- Z[train_inds]
  pi_test <- pi_X[test_inds]
  pi_train <- pi_X[train_inds]
  mu_test <- mu_X[test_inds]
  mu_train <- mu_X[train_inds]
  tau_test <- tau_X[test_inds]
  tau_train <- tau_X[train_inds]
  rfx_group_ids_test <- rfx_group_ids[test_inds]
  rfx_group_ids_train <- rfx_group_ids[train_inds]
  rfx_basis_test <- rfx_basis[test_inds, ]
  rfx_basis_train <- rfx_basis[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Fit a BCF model with random effects by passing the basis directly
  expect_no_error({
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_basis_train = rfx_basis_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_test = rfx_basis_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10
    )
    rfx_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      rfx_basis = rfx_basis_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      rfx_basis = rfx_basis_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Fit a BCF model with random effects by specifying an "intercept only" model
  expect_no_error({
    rfx_param_list <- list(
      model_spec = "intercept_only"
    )
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      rfx_group_ids_train = rfx_group_ids_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      rfx_group_ids_test = rfx_group_ids_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      random_effects_params = rfx_param_list
    )
    rfx_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Fit a BCF model with random effects by specifying an "intercept plus treatment" model
  expect_no_error({
    rfx_param_list <- list(
      model_spec = "intercept_plus_treatment"
    )
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      rfx_group_ids_train = rfx_group_ids_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      rfx_group_ids_test = rfx_group_ids_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      random_effects_params = rfx_param_list
    )
    rfx_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "rfx"
    )
    yhat_preds <- predict(
      bcf_model,
      X = X_test,
      Z = Z_test,
      propensity = pi_test,
      rfx_group_ids = rfx_group_ids_test,
      type = "posterior",
      terms = "y_hat"
    )
  })

  # Test print method
  bcf_model <- bcf(
    X_train = X_train,
    y_train = y_train,
    Z_train = Z_train,
    propensity_train = pi_train,
    rfx_group_ids_train = rfx_group_ids_train,
    X_test = X_test,
    Z_test = Z_test,
    propensity_test = pi_test,
    rfx_group_ids_test = rfx_group_ids_test,
    num_gfr = 10,
    num_burnin = 0,
    num_mcmc = 10,
    random_effects_params = rfx_param_list
  )
  rfx_output <- capture.output(print(bcf_model$rfx_samples))
  expect_true(any(grepl("Random effects container", rfx_output, fixed = TRUE)))
  expect_true(any(grepl(
    bcf_model$rfx_samples$num_samples(),
    rfx_output,
    fixed = TRUE
  )))
  expect_true(any(grepl(
    bcf_model$rfx_samples$num_components(),
    rfx_output,
    fixed = TRUE
  )))
  expect_true(any(grepl(
    bcf_model$rfx_samples$num_groups(),
    rfx_output,
    fixed = TRUE
  )))
})

test_that("Unseen random effects group IDs raise errors without mutating label maps", {
  skip_on_cran()

  n <- 30
  group <- rep(c(3L, 5L, 9L), each = 10)
  idx <- seq_len(n)
  X <- cbind(sin(idx), cos(idx))
  Z <- as.numeric(idx %% 2 == 0)
  pi_vec <- rep(0.5, n)
  y <- rep(c(-5, 0, 5), each = 10) + 0.5 * Z + 0.1 * sin(3 * idx)

  X_new <- matrix(0.5, nrow = 5, ncol = 2)
  Z_new <- c(0, 1, 0, 1, 0)
  pi_new <- rep(0.5, 5)
  unseen_groups <- c(3L, 5L, 9L, 4L, 100L)

  bart_model <- bart(
    X_train = X,
    y_train = y,
    rfx_group_ids_train = group,
    num_gfr = 2,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(random_seed = 1),
    random_effects_params = list(model_spec = "intercept_only")
  )
  bart_map_before <- bart_model$rfx_samples$extract_label_mapping()
  expect_error(
    predict(bart_model, X = X_new, rfx_group_ids = unseen_groups, terms = "rfx"),
    "rfx_group_ids_train"
  )
  expect_error(
    bart_model$rfx_samples$predict(unseen_groups, matrix(1, nrow = 5, ncol = 1))
  )
  expect_equal(bart_model$rfx_samples$extract_label_mapping(), bart_map_before)

  bcf_model <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    rfx_group_ids_train = group,
    num_gfr = 2,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(random_seed = 1, propensity_covariate = "none"),
    random_effects_params = list(model_spec = "intercept_only")
  )
  bcf_map_before <- bcf_model$rfx_samples$extract_label_mapping()
  expect_error(
    predict(
      bcf_model,
      X = X_new,
      Z = Z_new,
      propensity = pi_new,
      rfx_group_ids = unseen_groups,
      terms = "rfx"
    ),
    "sampling time"
  )
  expect_equal(bcf_model$rfx_samples$extract_label_mapping(), bcf_map_before)

  # Low-level RandomEffectsModel$predict also rejects unseen IDs without mutating tracker
  rfx_tracker <- createRandomEffectsTracker(group)
  rfx_model <- createRandomEffectsModel(1, 3)
  rfx_model$set_working_parameter(1.0)
  rfx_model$set_group_parameters(matrix(c(-5.0, 0.0, 5.0), nrow = 1))
  rfx_model$set_working_parameter_cov(matrix(1.0, nrow = 1, ncol = 1))
  rfx_model$set_group_parameter_cov(matrix(1.0, nrow = 1, ncol = 1))
  unseen_ds <- createRandomEffectsDataset(unseen_groups, matrix(1.0, nrow = 5, ncol = 1))
  expect_error(rfx_model$predict(unseen_ds, rfx_tracker))
})

test_that("Model spec intercept_only and intercept_plus_treatment ignore user rfx_basis", {
  skip_on_cran()

  set.seed(12)
  n <- 60
  X <- matrix(runif(n * 3), nrow = n, ncol = 3)
  Z <- as.numeric(seq_len(n) %% 2 == 0)
  pi_vec <- rep(0.5, n)
  group <- rep(1:4, each = n / 4)
  extra_basis <- matrix(rnorm(n * 2), nrow = n, ncol = 2)
  slopes <- c(-2.0, -1.0, 1.0, 2.0)
  y <- X[, 1] + 0.5 * Z + slopes[group] * extra_basis[, 1] + 0.1 * rnorm(n)

  X_tr <- X[1:48, ]
  X_te <- X[49:60, ]
  Z_tr <- Z[1:48]
  Z_te <- Z[49:60]
  pi_tr <- pi_vec[1:48]
  pi_te <- pi_vec[49:60]
  y_tr <- y[1:48]
  g_tr <- group[1:48]
  g_te <- group[49:60]
  b_tr <- extra_basis[1:48, ]
  b_te <- extra_basis[49:60, ]

  # 1. bart() with model_spec = "intercept_only" ignores rfx_basis_train (even without rfx_basis_test)
  bart_ref <- bart(
    X_train = X_tr,
    y_train = y_tr,
    X_test = X_te,
    rfx_group_ids_train = g_tr,
    rfx_group_ids_test = g_te,
    num_gfr = 2,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(random_seed = 21),
    random_effects_params = list(model_spec = "intercept_only")
  )
  expect_warning(
    bart_with_basis <- bart(
      X_train = X_tr,
      y_train = y_tr,
      X_test = X_te,
      rfx_group_ids_train = g_tr,
      rfx_group_ids_test = g_te,
      rfx_basis_train = b_tr,
      num_gfr = 2,
      num_burnin = 0,
      num_mcmc = 4,
      general_params = list(random_seed = 21),
      random_effects_params = list(model_spec = "intercept_only")
    ),
    "rfx_basis_train is ignored"
  )
  expect_equal(bart_with_basis$y_hat_train, bart_ref$y_hat_train)
  expect_equal(bart_with_basis$y_hat_test, bart_ref$y_hat_test)
  expect_equal(
    predict(bart_with_basis, X = X_tr, rfx_group_ids = g_tr, terms = "y_hat"),
    bart_ref$y_hat_train
  )
  expect_warning(
    bart_pred_ignored <- predict(
      bart_with_basis,
      X = X_tr,
      rfx_group_ids = g_tr,
      rfx_basis = b_tr,
      terms = "y_hat"
    ),
    "rfx_basis is ignored"
  )
  expect_equal(bart_pred_ignored, bart_ref$y_hat_train)

  # 2. bcf() with model_spec = "intercept_only" and "intercept_plus_treatment"
  for (spec in c("intercept_only", "intercept_plus_treatment")) {
    bcf_ref <- bcf(
      X_train = X_tr,
      Z_train = Z_tr,
      y_train = y_tr,
      propensity_train = pi_tr,
      X_test = X_te,
      Z_test = Z_te,
      propensity_test = pi_te,
      rfx_group_ids_train = g_tr,
      rfx_group_ids_test = g_te,
      num_gfr = 2,
      num_burnin = 0,
      num_mcmc = 4,
      general_params = list(random_seed = 33, propensity_covariate = "none"),
      random_effects_params = list(model_spec = spec)
    )
    expect_warning(
      bcf_with_basis <- bcf(
        X_train = X_tr,
        Z_train = Z_tr,
        y_train = y_tr,
        propensity_train = pi_tr,
        X_test = X_te,
        Z_test = Z_te,
        propensity_test = pi_te,
        rfx_group_ids_train = g_tr,
        rfx_group_ids_test = g_te,
        rfx_basis_train = b_tr[, 1, drop = FALSE],
        num_gfr = 2,
        num_burnin = 0,
        num_mcmc = 4,
        general_params = list(random_seed = 33, propensity_covariate = "none"),
        random_effects_params = list(model_spec = spec)
      ),
      "rfx_basis_train is ignored"
    )
    expect_equal(bcf_with_basis$y_hat_train, bcf_ref$y_hat_train)
    expect_equal(bcf_with_basis$y_hat_test, bcf_ref$y_hat_test)
    expect_equal(
      predict(
        bcf_with_basis,
        X = X_tr,
        Z = Z_tr,
        propensity = pi_tr,
        rfx_group_ids = g_tr,
        terms = "y_hat"
      ),
      bcf_ref$y_hat_train
    )
    expect_warning(
      bcf_pred_ignored <- predict(
        bcf_with_basis,
        X = X_tr,
        Z = Z_tr,
        propensity = pi_tr,
        rfx_group_ids = g_tr,
        rfx_basis = b_tr,
        terms = "y_hat"
      ),
      "rfx_basis is ignored"
    )
    expect_equal(bcf_pred_ignored, bcf_ref$y_hat_train)
    expect_no_error(
      computeContrastBCFModel(
        bcf_with_basis,
        X_0 = X_te,
        X_1 = X_te,
        Z_0 = rep(0, nrow(X_te)),
        Z_1 = rep(1, nrow(X_te)),
        propensity_0 = pi_te,
        propensity_1 = pi_te,
        rfx_group_ids_0 = g_te,
        rfx_group_ids_1 = g_te
      )
    )
  }
})

test_that("Random effects prior parameter validation and zero group initialization", {
  skip_on_cran()

  set.seed(19)
  n <- 60
  X <- matrix(runif(n * 2), nrow = n, ncol = 2)
  Z <- as.numeric(seq_len(n) %% 2 == 0)
  pi_vec <- rep(0.5, n)
  group <- rep(1:3, each = n / 3)
  basis <- cbind(1, rnorm(n))
  y <- 0.5 * X[, 1] + 1.2 * Z + 0.2 * rnorm(n)

  non_diag_cov <- matrix(c(2.0, 0.5, 0.5, 3.0), nrow = 2, ncol = 2)
  diag_cov <- diag(c(2.0, 3.0))

  expect_error(
    bart(
      X_train = X,
      y_train = y,
      rfx_group_ids_train = group,
      rfx_basis_train = basis,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 2,
      random_effects_params = list(group_parameter_prior_cov = non_diag_cov)
    ),
    "diagonal"
  )
  expect_error(
    bcf(
      X_train = X,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      rfx_group_ids_train = group,
      rfx_basis_train = basis,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 2,
      general_params = list(propensity_covariate = "none"),
      random_effects_params = list(
        model_spec = "custom",
        group_parameter_prior_cov = non_diag_cov
      )
    ),
    "diagonal"
  )
  expect_error(
    bcf(
      X_train = X,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      rfx_group_ids_train = group,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 2,
      general_params = list(propensity_covariate = "none"),
      random_effects_params = list(
        model_spec = "intercept_plus_treatment",
        group_parameter_prior_cov = non_diag_cov
      )
    ),
    "diagonal"
  )

  low_level_2 <- createRandomEffectsModel(2, 3)
  expect_error(low_level_2$set_group_parameter_cov(non_diag_cov), "diagonal")
  expect_no_error(low_level_2$set_group_parameter_cov(diag_cov))

  # 1x1 matrix with non-unit variance (tests R 1x1 diag edge case)
  low_level_1 <- createRandomEffectsModel(1, 3)
  expect_no_error(low_level_1$set_group_parameter_cov(matrix(3.0, 1, 1)))

  # Deprecated group_parameter_prior_mean warns and has no effect
  bcf_base <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    rfx_group_ids_train = group,
    rfx_basis_train = basis,
    num_gfr = 0,
    num_burnin = 0,
    num_mcmc = 4,
    general_params = list(random_seed = 41, propensity_covariate = "none"),
    random_effects_params = list(
      working_parameter_prior_mean = c(5.0, 5.0),
      group_parameter_prior_cov = diag_cov
    )
  )
  expect_warning(
    bcf_depr <- bcf(
      X_train = X,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      rfx_group_ids_train = group,
      rfx_basis_train = basis,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 4,
      general_params = list(random_seed = 41, propensity_covariate = "none"),
      random_effects_params = list(
        working_parameter_prior_mean = c(5.0, 5.0),
        group_parameter_prior_mean = c(10.0, -10.0),
        group_parameter_prior_cov = diag_cov
      )
    ),
    "group_parameter_prior_mean"
  )
  expect_equal(bcf_depr$y_hat_train, bcf_base$y_hat_train)
  expect_equal(bcf_depr$tau_hat_train, bcf_base$tau_hat_train)

  # NA and length-mismatched rfx_group_ids are rejected across high- and low-level R APIs
  group_with_na <- group
  group_with_na[3] <- NA_integer_
  expect_error(
    bart(
      X_train = X,
      y_train = y,
      rfx_group_ids_train = group_with_na,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 2,
      random_effects_params = list(model_spec = "intercept_only")
    ),
    "cannot contain any NA"
  )
  expect_error(
    bart(
      X_train = X,
      y_train = y,
      rfx_group_ids_train = group[-1],
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 2,
      random_effects_params = list(model_spec = "intercept_only")
    ),
    "same number of observations"
  )
  expect_error(
    bcf(
      X_train = X,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      rfx_group_ids_train = group_with_na,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 2,
      general_params = list(propensity_covariate = "none"),
      random_effects_params = list(model_spec = "intercept_only")
    ),
    "cannot contain any NA"
  )
  expect_error(
    predict(
      bcf_base,
      X = X,
      Z = Z,
      propensity = pi_vec,
      rfx_group_ids = group_with_na,
      rfx_basis = basis,
      terms = "rfx"
    ),
    "cannot contain any NA"
  )
  expect_error(
    createRandomEffectsDataset(group_with_na, basis),
    "cannot contain any NA"
  )
  expect_error(
    createRandomEffectsTracker(group_with_na),
    "cannot contain any NA"
  )
  expect_error(
    bcf_base$rfx_samples$predict(group_with_na, basis),
    "cannot contain any NA"
  )
})
