test_that("MCMC BCF", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  mu_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) *
    (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  pi_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) *
    (0.2) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (0.4) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (0.6) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (0.8))
  tau_X <- (((0 <= X[, 2]) & (0.25 > X[, 2])) *
    (0.5) +
    ((0.25 <= X[, 2]) & (0.5 > X[, 2])) * (1.0) +
    ((0.5 <= X[, 2]) & (0.75 > X[, 2])) * (1.5) +
    ((0.75 <= X[, 2]) & (1 > X[, 2])) * (2.0))
  Z <- rbinom(n, 1, pi_X)
  noise_sd <- 1
  y <- mu_X + tau_X * Z + rnorm(n, 0, noise_sd)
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
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # 1 chain, no thinning
  general_param_list <- list(num_chains = 1, keep_every = 1)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 1 chain, no thinning, matrix leaf scale parameter provided
  general_param_list <- list(num_chains = 1, keep_every = 1)
  mu_forest_param_list <- list(sigma2_leaf_init = as.matrix(0.5))
  tau_forest_param_list <- list(sigma2_leaf_init = as.matrix(0.5))
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list,
      prognostic_forest_params = mu_forest_param_list,
      treatment_effect_forest_params = tau_forest_param_list
    )
  )

  # 1 chain, no thinning, scalar leaf scale parameter provided
  general_param_list <- list(num_chains = 1, keep_every = 1)
  mu_forest_param_list <- list(sigma2_leaf_init = 0.5)
  tau_forest_param_list <- list(sigma2_leaf_init = 0.5)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list,
      prognostic_forest_params = mu_forest_param_list,
      treatment_effect_forest_params = tau_forest_param_list
    )
  )

  # 3 chains, no thinning
  general_param_list <- list(num_chains = 3, keep_every = 1)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 1 chain, thinning
  general_param_list <- list(num_chains = 1, keep_every = 5)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 3 chains, thinning
  general_param_list <- list(num_chains = 3, keep_every = 5)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )
})

test_that("GFR BCF", {
  skip_on_cran()

  # Generate simulated data
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  mu_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) *
    (-7.5) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (-2.5) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (2.5) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (7.5))
  pi_X <- (((0 <= X[, 1]) & (0.25 > X[, 1])) *
    (0.2) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (0.4) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (0.6) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (0.8))
  tau_X <- (((0 <= X[, 2]) & (0.25 > X[, 2])) *
    (0.5) +
    ((0.25 <= X[, 2]) & (0.5 > X[, 2])) * (1.0) +
    ((0.5 <= X[, 2]) & (0.75 > X[, 2])) * (1.5) +
    ((0.75 <= X[, 2]) & (1 > X[, 2])) * (2.0))
  Z <- rbinom(n, 1, pi_X)
  noise_sd <- 1
  y <- mu_X + tau_X * Z + rnorm(n, 0, noise_sd)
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
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # 1 chain, no thinning
  general_param_list <- list(num_chains = 1, keep_every = 1)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 3 chains, no thinning
  general_param_list <- list(num_chains = 3, keep_every = 1)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 1 chain, thinning
  general_param_list <- list(num_chains = 1, keep_every = 5)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # 3 chains, thinning
  general_param_list <- list(num_chains = 3, keep_every = 5)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check for error when more chains than GFR forests
  general_param_list <- list(num_chains = 11, keep_every = 1)
  expect_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )

  # Check for error when more chains than GFR forests
  general_param_list <- list(num_chains = 11, keep_every = 5)
  expect_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 10,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
  )
})

test_that("Warmstart BCF", {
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
  noise_sd <- 1
  y <- mu_X + tau_X * Z + rnorm(n, 0, noise_sd)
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
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Run a BCF model with only GFR
  general_param_list <- list(num_chains = 1, keep_every = 1)
  bcf_model <- bcf(
    X_train = X_train,
    y_train = y_train,
    Z_train = Z_train,
    propensity_train = pi_train,
    X_test = X_test,
    Z_test = Z_test,
    propensity_test = pi_test,
    num_gfr = 10,
    num_burnin = 0,
    num_mcmc = 0,
    general_params = general_param_list
  )

  # Save to JSON string
  bcf_model_json_string <- saveBCFModelToJsonString(bcf_model)

  # Run a new BCF chain from the existing (X)BCF model
  general_param_list <- list(num_chains = 3, keep_every = 5)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      previous_model_json = bcf_model_json_string,
      previous_model_warmstart_sample_num = 10,
      general_params = general_param_list
    )
  )
  expect_warning(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      previous_model_json = bcf_model_json_string,
      previous_model_warmstart_sample_num = 1,
      general_params = general_param_list
    )
  )

  # Generate simulated data with random effects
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
  rfx_basis <- rep(1, n)
  rfx_coefs <- c(-5, 5)
  rfx_term <- rfx_coefs[rfx_group_ids] * rfx_basis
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
  rfx_basis_test <- rfx_basis[test_inds]
  rfx_basis_train <- rfx_basis[train_inds]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Run a BCF model with only GFR
  general_param_list <- list(num_chains = 1, keep_every = 1)
  bcf_model <- bcf(
    X_train = X_train,
    y_train = y_train,
    Z_train = Z_train,
    propensity_train = pi_train,
    X_test = X_test,
    Z_test = Z_test,
    rfx_group_ids_train = rfx_group_ids_train,
    rfx_group_ids_test = rfx_group_ids_test,
    rfx_basis_train = rfx_basis_train,
    rfx_basis_test = rfx_basis_test,
    propensity_test = pi_test,
    num_gfr = 10,
    num_burnin = 0,
    num_mcmc = 0,
    general_params = general_param_list
  )

  # Save to JSON string
  bcf_model_json_string <- saveBCFModelToJsonString(bcf_model)

  # Run a new BCF chain from the existing (X)BCF model
  general_param_list <- list(num_chains = 3, keep_every = 5)
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      rfx_group_ids_train = rfx_group_ids_train,
      rfx_group_ids_test = rfx_group_ids_test,
      rfx_basis_train = rfx_basis_train,
      rfx_basis_test = rfx_basis_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      previous_model_json = bcf_model_json_string,
      previous_model_warmstart_sample_num = 10,
      general_params = general_param_list
    )
  )
})

test_that("Multivariate Treatment MCMC BCF", {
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
  pi_X_1 <- (((0 <= X[, 1]) & (0.25 > X[, 1])) * (0.2) +
    ((0.25 <= X[, 1]) & (0.5 > X[, 1])) * (0.4) +
    ((0.5 <= X[, 1]) & (0.75 > X[, 1])) * (0.6) +
    ((0.75 <= X[, 1]) & (1 > X[, 1])) * (0.8))
  # fmt: skip
  pi_X_2 <- (((0 <= X[, 2]) & (0.25 > X[, 2])) * (0.8) +
    ((0.25 <= X[, 2]) & (0.5 > X[, 2])) * (0.4) +
    ((0.5 <= X[, 2]) & (0.75 > X[, 2])) * (0.6) +
    ((0.75 <= X[, 2]) & (1 > X[, 2])) * (0.2))
  pi_X <- cbind(pi_X_1, pi_X_2)
  # fmt: skip
  tau_X_1 <- (((0 <= X[, 2]) & (0.25 > X[, 2])) * (0.5) +
    ((0.25 <= X[, 2]) & (0.5 > X[, 2])) * (1.0) +
    ((0.5 <= X[, 2]) & (0.75 > X[, 2])) * (1.5) +
    ((0.75 <= X[, 2]) & (1 > X[, 2])) * (2.0))
  # fmt: skip
  tau_X_2 <- (((0 <= X[, 3]) & (0.25 > X[, 3])) * (-0.5) +
    ((0.25 <= X[, 3]) & (0.5 > X[, 3])) * (-1.5) +
    ((0.5 <= X[, 3]) & (0.75 > X[, 3])) * (-1.0) +
    ((0.75 <= X[, 3]) & (1 > X[, 3])) * (0.0))
  tau_X <- cbind(tau_X_1, tau_X_2)
  Z_1 <- as.numeric(rbinom(n, 1, pi_X_1))
  Z_2 <- as.numeric(rbinom(n, 1, pi_X_2))
  Z <- cbind(Z_1, Z_2)
  noise_sd <- 1
  y <- mu_X + rowSums(tau_X * Z) + rnorm(n, 0, noise_sd)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  n_train <- n - n_test
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  Z_test <- Z[test_inds, ]
  Z_train <- Z[train_inds, ]
  pi_test <- pi_X[test_inds, ]
  pi_train <- pi_X[train_inds, ]
  mu_test <- mu_X[test_inds]
  mu_train <- mu_X[train_inds]
  tau_test <- tau_X[test_inds, ]
  tau_train <- tau_X[train_inds, ]
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # 1 chain, no thinning
  general_param_list <- list(
    num_chains = 1,
    keep_every = 1,
    adaptive_coding = F
  )
  expect_no_error({
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 0,
      num_burnin = 10,
      num_mcmc = 10,
      general_params = general_param_list
    )
    predict(bcf_model, X = X_test, Z = Z_test, propensity = pi_test)
  })
})

test_that("BCF Predictions", {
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
  noise_sd <- 1
  y <- mu_X + tau_X * Z + rnorm(n, 0, noise_sd)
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
  y_test <- y[test_inds]
  y_train <- y[train_inds]

  # Run a BCF model with only GFR
  general_params <- list(num_chains = 1, keep_every = 1)
  variance_forest_params <- list(num_trees = 50)
  expect_warning(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      propensity_train = pi_train,
      X_test = X_test,
      Z_test = Z_test,
      propensity_test = pi_test,
      num_gfr = 10,
      num_burnin = 0,
      num_mcmc = 10,
      general_params = general_params,
      variance_forest_params = variance_forest_params
    )
  )

  # Check that cached predictions agree with results of predict() function
  train_preds <- predict(
    bcf_model,
    X = X_train,
    Z = Z_train,
    propensity = pi_train
  )
  train_preds_mean_cached <- bcf_model$y_hat_train
  train_preds_mean_recomputed <- train_preds$y_hat
  train_preds_variance_cached <- bcf_model$sigma2_x_hat_train
  train_preds_variance_recomputed <- train_preds$variance_forest_predictions

  # Assertion
  expect_equal(train_preds_mean_cached, train_preds_mean_recomputed)
  expect_equal(train_preds_variance_cached, train_preds_variance_recomputed)
})

test_that("Random Effects BCF", {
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

  # Specify no rfx parameters
  general_param_list <- list()
  expect_no_error(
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
      num_mcmc = 10,
      general_params = general_param_list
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
  expect_no_error(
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
      num_mcmc = 10,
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
  expect_no_error(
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
      num_mcmc = 10,
      random_effects_params = rfx_param_list
    )
  )
})

test_that("BCF internal propensity model works with data frame covariates", {
  skip_on_cran()

  # X_test_raw was incorrectly passed to the internal BART propensity model instead of the preprocessed X_test,
  # causing "undefined columns selected" when X contained factor columns.
  set.seed(42)
  n <- 100
  p <- 4
  X_num <- matrix(runif(n * p), ncol = p)
  # Add a factor column — triggers preprocessTrainData to one-hot encode,
  # changing the column structure and exposing the raw/processed mismatch
  X_cat <- factor(sample(c("a", "b", "c"), n, replace = TRUE))
  X <- data.frame(X_num, cat = X_cat)

  pi_X <- 0.25 + 0.5 * X_num[, 1]
  Z <- rbinom(n, 1, pi_X)
  mu_X <- X_num[, 1] * 2
  tau_X <- X_num[, 2]
  y <- mu_X + tau_X * Z + rnorm(n)

  test_inds <- 1:20
  train_inds <- 21:n
  X_train <- X[train_inds, ]
  X_test <- X[test_inds, ]
  Z_train <- Z[train_inds]
  Z_test <- Z[test_inds]
  y_train <- y[train_inds]

  # No propensity_train provided — triggers internal BART propensity model.
  # Before the fix, this raised "undefined columns selected" because X_test_raw
  # (unprocessed) was passed instead of preprocessed X_test.
  expect_no_error(
    bcf_model <- bcf(
      X_train = X_train,
      y_train = y_train,
      Z_train = Z_train,
      X_test = X_test,
      Z_test = Z_test,
      num_gfr = 5,
      num_burnin = 0,
      num_mcmc = 5
    )
  )
  expect_true(!is.null(bcf_model$tau_hat_train))
  expect_true(!is.null(bcf_model$tau_hat_test))
})

test_that("BCF JSON serialization roundtrip covers all deserialization paths", {
  skip_on_cran()

  # Generate simulated data
  set.seed(42)
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  pi_x <- 0.25 + 0.5 * X[, 1]
  mu_x <- pi_x * 5
  tau_x <- X[, 2] * 2
  Z <- rbinom(n, 1, pi_x)
  y <- mu_x + Z * tau_x + rnorm(n, 0, 1)
  test_set_pct <- 0.2
  n_test <- round(test_set_pct * n)
  test_inds <- sort(sample(1:n, n_test, replace = FALSE))
  train_inds <- (1:n)[!((1:n) %in% test_inds)]
  X_test <- X[test_inds, ]
  X_train <- X[train_inds, ]
  pi_test <- pi_x[test_inds]
  pi_train <- pi_x[train_inds]
  Z_test <- Z[test_inds]
  Z_train <- Z[train_inds]
  y_train <- y[train_inds]

  # Fit model
  bcf_model <- bcf(
    X_train = X_train,
    Z_train = Z_train,
    y_train = y_train,
    propensity_train = pi_train,
    num_gfr = 0,
    num_burnin = 0,
    num_mcmc = 10
  )
  preds_orig <- predict(bcf_model, X_test, Z_test, pi_test)
  y_hat_orig <- rowMeans(preds_orig[["y_hat"]])
  tau_hat_orig <- rowMeans(preds_orig[["tau_hat"]])

  # Path 1: in-memory JSON object
  bcf_json <- saveBCFModelToJson(bcf_model)
  bcf_rt <- createBCFModelFromJson(bcf_json)
  preds_rt <- predict(bcf_rt, X_test, Z_test, pi_test)
  expect_equal(rowMeans(preds_rt[["y_hat"]]), y_hat_orig)
  expect_equal(rowMeans(preds_rt[["tau_hat"]]), tau_hat_orig)

  # Path 2: JSON string
  bcf_json_string <- saveBCFModelToJsonString(bcf_model)
  bcf_rt <- createBCFModelFromJsonString(bcf_json_string)
  preds_rt <- predict(bcf_rt, X_test, Z_test, pi_test)
  expect_equal(rowMeans(preds_rt[["y_hat"]]), y_hat_orig)
  expect_equal(rowMeans(preds_rt[["tau_hat"]]), tau_hat_orig)

  # Path 3: JSON file
  tmpjson <- tempfile(fileext = ".json")
  saveBCFModelToJsonFile(bcf_model, tmpjson)
  bcf_rt <- createBCFModelFromJsonFile(tmpjson)
  unlink(tmpjson)
  preds_rt <- predict(bcf_rt, X_test, Z_test, pi_test)
  expect_equal(rowMeans(preds_rt[["y_hat"]]), y_hat_orig)
  expect_equal(rowMeans(preds_rt[["tau_hat"]]), tau_hat_orig)

  # Path 4: list of in-memory JSON objects (combined)
  bcf_rt <- createBCFModelFromCombinedJson(list(bcf_json))
  preds_rt <- predict(bcf_rt, X_test, Z_test, pi_test)
  expect_equal(rowMeans(preds_rt[["y_hat"]]), y_hat_orig)
  expect_equal(rowMeans(preds_rt[["tau_hat"]]), tau_hat_orig)

  # Path 5: list of JSON strings (combined)
  bcf_rt <- createBCFModelFromCombinedJsonString(list(bcf_json_string))
  preds_rt <- predict(bcf_rt, X_test, Z_test, pi_test)
  expect_equal(rowMeans(preds_rt[["y_hat"]]), y_hat_orig)
  expect_equal(rowMeans(preds_rt[["tau_hat"]]), tau_hat_orig)
})

test_that("BCF factor-valued treatment handling", {
  skip_on_cran()

  # Shared data: binary treatment DGP
  n <- 100
  p <- 5
  set.seed(42)
  X <- matrix(runif(n * p), ncol = p)
  pi_X <- 0.4 + 0.2 * X[, 1]
  Z_numeric <- rbinom(n, 1, pi_X)
  tau_X <- 1 + X[, 2]
  mu_X <- 2 * X[, 3]
  y <- mu_X + tau_X * Z_numeric + rnorm(n, 0, 1)

  # Binary factor treatment: levels "0" and "1"
  # Verify the conversion produces 0/1 values identical to the original
  Z_factor_binary <- factor(Z_numeric)
  expect_equal(levels(Z_factor_binary), c("0", "1"))
  expect_equal(as.integer(Z_factor_binary) - 1L, as.integer(Z_numeric))

  # Factor treatment should run without error and emit an informative message
  expect_message(
    suppressWarnings(bcf(
      X_train = X, y_train = y, Z_train = Z_factor_binary,
      propensity_train = pi_X, num_gfr = 0, num_burnin = 5, num_mcmc = 5
    )),
    regexp = "Z_train is a factor"
  )

  # Logical treatment converted to factor: levels "FALSE" and "TRUE"
  # as.factor(logical) sorts alphabetically: "FALSE" = 0, "TRUE" = 1
  Z_logical <- as.logical(Z_numeric)
  Z_factor_logical <- as.factor(Z_logical)
  expect_equal(levels(Z_factor_logical), c("FALSE", "TRUE"))
  expect_equal(as.integer(Z_factor_logical) - 1L, as.integer(Z_numeric))

  expect_message(
    suppressWarnings(bcf(
      X_train = X, y_train = y, Z_train = Z_factor_logical,
      propensity_train = pi_X, num_gfr = 0, num_burnin = 5, num_mcmc = 5
    )),
    regexp = "Z_train is a factor"
  )

  # Factor treatment with more than 2 levels should error immediately
  Z_factor_categorical <- factor(sample(c("A", "B", "C"), n, replace = TRUE))
  expect_error(
    bcf(
      X_train = X, y_train = y, Z_train = Z_factor_categorical,
      propensity_train = pi_X, num_gfr = 0, num_burnin = 5, num_mcmc = 5
    ),
    regexp = "exactly 2 levels"
  )

  # predict.bcfmodel should also handle factor Z, raising a warning
  suppressMessages(
    bcf_model <- bcf(
      X_train = X, y_train = y, Z_train = Z_numeric,
      propensity_train = pi_X, num_gfr = 0, num_burnin = 5, num_mcmc = 5
    )
  )
  expect_warning(
    predict(bcf_model, X, Z_factor_binary, pi_X),
    regexp = "Z is a factor"
  )
  expect_warning(
    predict(bcf_model, X, Z_factor_logical, pi_X),
    regexp = "Z is a factor"
  )
  expect_error(
    predict(bcf_model, X, Z_factor_categorical, pi_X),
    regexp = "exactly 2 levels"
  )
})

test_that("Warmstart BCF reuses internal propensity model", {
  skip_on_cran()

  set.seed(42)
  n <- 100
  p <- 5
  X <- matrix(runif(n * p), ncol = p)
  pi_X <- 0.25 + 0.5 * X[, 1]
  Z <- rbinom(n, 1, pi_X)
  y <- pi_X * 3 + X[, 2] * Z + rnorm(n, 0, 1)
  n_test <- 20
  n_train <- n - n_test
  train_inds <- 1:n_train
  test_inds <- (n_train + 1):n

  X_train <- X[train_inds, ]
  X_test  <- X[test_inds, ]
  Z_train <- Z[train_inds]
  Z_test  <- Z[test_inds]
  y_train <- y[train_inds]

  # Fit first model without propensity — triggers internal propensity BART
  m1 <- bcf(
    X_train = X_train, Z_train = Z_train, y_train = y_train,
    X_test = X_test, Z_test = Z_test,
    num_gfr = 5, num_burnin = 0, num_mcmc = 10
  )
  expect_true(m1$model_params$internal_propensity_model)

  # Propensity predictions from the first model's propensity BART
  pi_train_m1 <- predict(m1$bart_propensity_model, X = X_train, terms = "y_hat", type = "mean")

  # Warm-start second model from first — propensity model should be reused
  m1_json <- saveBCFModelToJsonString(m1)
  m2 <- bcf(
    X_train = X_train, Z_train = Z_train, y_train = y_train,
    X_test = X_test, Z_test = Z_test,
    num_gfr = 0, num_burnin = 0, num_mcmc = 10,
    previous_model_json = m1_json,
    previous_model_warmstart_sample_num = 10L
  )
  expect_true(m2$model_params$internal_propensity_model)

  # Propensity model reused: predictions on train set should be identical
  pi_train_m2 <- predict(m2$bart_propensity_model, X = X_train, terms = "y_hat", type = "mean")
  expect_equal(pi_train_m1, pi_train_m2)

  # Output shapes should be correct
  expect_equal(dim(m2$y_hat_train), c(n_train, 10))
  expect_equal(dim(m2$y_hat_test),  c(n_test, 10))
})

test_that("predict.bcfmodel works with data frame X when internal propensity model is used", {
  skip_on_cran()

  # Regression test for GitHub issue #374: predict.bcfmodel raised
  # "undefined columns selected" when X was a data frame and the model used
  # an internal BART propensity. The propensity BART was trained on a
  # preprocessed matrix (column names x1, x2, ...), but predict was called
  # with the raw data frame (column names V1, V2, ...) before preprocessing.
  set.seed(42)
  n <- 200
  p_x <- 3
  X <- matrix(runif(n * p_x, -1, 1), ncol = p_x)
  Z <- X[, 1] + rnorm(n)
  y <- 2 * X[, 1] + 0.5 * Z + rnorm(n)

  test_inds <- 1:40
  train_inds <- 41:n
  X_train <- as.data.frame(X[train_inds, ])
  X_test  <- as.data.frame(X[test_inds, ])
  Z_train <- Z[train_inds]
  Z_test  <- Z[test_inds]
  y_train <- y[train_inds]

  # No propensity_train provided — internal propensity model is fitted
  bcf_model <- bcf(
    X_train = X_train,
    y_train = y_train,
    Z_train = Z_train,
    num_gfr = 5,
    num_burnin = 0,
    num_mcmc = 10
  )

  # Before the fix this raised "undefined columns selected"
  expect_no_error(
    result <- predict(bcf_model, X = X_test, Z = Z_test)
  )
  expect_equal(nrow(result$y_hat), length(test_inds))
})

test_that("predict(terms='tau') == tau_hat_test, tau==cate without treatment RFX, y_hat decomposition holds", {
  skip_on_cran()

  set.seed(42)
  n <- 200
  p <- 5
  X <- matrix(runif(n * p), nrow = n)
  pi_x <- 0.4 + 0.2 * X[, 1]
  Z <- rbinom(n, 1, pi_x)
  mu_x <- 1 + 2 * X[, 1]
  tau_x <- 0.5 + X[, 2]
  y <- mu_x + tau_x * Z + rnorm(n)

  n_train <- 160
  train_inds <- seq_len(n_train)
  test_inds  <- seq(n_train + 1, n)
  X_train <- X[train_inds, ]; X_test <- X[test_inds, ]
  Z_train <- Z[train_inds];   Z_test <- Z[test_inds]
  y_train <- y[train_inds]
  pi_train <- pi_x[train_inds]; pi_test <- pi_x[test_inds]

  # Fit BCF with sample_intercept = TRUE (default)
  bcf_model <- bcf(
    X_train = X_train, Z_train = Z_train, y_train = y_train,
    propensity_train = pi_train, X_test = X_test, Z_test = Z_test,
    propensity_test = pi_test, num_gfr = 5, num_burnin = 0, num_mcmc = 10
  )

  # predict(terms = "tau") must match tau_hat_test exactly
  tau_from_predict <- predict(bcf_model, X = X_test, Z = Z_test,
                              propensity = pi_test, terms = "tau")
  expect_equal(tau_from_predict, bcf_model$tau_hat_test)

  # predict(terms = "tau") == predict(terms = "cate") when no treatment RFX
  cate_from_predict <- predict(bcf_model, X = X_test, Z = Z_test,
                               propensity = pi_test, terms = "cate")
  expect_equal(tau_from_predict, cate_from_predict)

  # y_hat_test = mu_hat_test + Z_test * tau_hat_test (stored attributes decompose)
  expected_y <- bcf_model$mu_hat_test + sweep(bcf_model$tau_hat_test, 1, as.numeric(Z_test), "*")
  expect_equal(bcf_model$y_hat_test, expected_y)

  # y_hat_train = mu_hat_train + Z_train * tau_hat_train
  expected_y_train <- bcf_model$mu_hat_train + sweep(bcf_model$tau_hat_train, 1, as.numeric(Z_train), "*")
  expect_equal(bcf_model$y_hat_train, expected_y_train)

  # With sample_intercept = FALSE, tau includes only the forest; decomposition still holds
  bcf_no_int <- bcf(
    X_train = X_train, Z_train = Z_train, y_train = y_train,
    propensity_train = pi_train, X_test = X_test, Z_test = Z_test,
    propensity_test = pi_test, num_gfr = 5, num_burnin = 0, num_mcmc = 10,
    treatment_effect_forest_params = list(sample_intercept = FALSE)
  )
  tau_no_int <- predict(bcf_no_int, X = X_test, Z = Z_test,
                        propensity = pi_test, terms = "tau")
  expect_equal(tau_no_int, bcf_no_int$tau_hat_test)
  expected_y_no_int <- bcf_no_int$mu_hat_test +
    sweep(bcf_no_int$tau_hat_test, 1, as.numeric(Z_test), "*")
  expect_equal(bcf_no_int$y_hat_test, expected_y_no_int)
})

test_that("BCF with standardize = FALSE handles nonzero outcome mean", {
  skip_on_cran()

  set.seed(123)
  n <- 150
  X <- matrix(runif(n * 2), ncol = 2)
  pi_x <- 0.3 + 0.4 * X[, 1]
  Z <- rbinom(n, 1, pi_x)
  y_shifted <- 2 * X[, 2] + Z + rnorm(n, 0, 0.5) + 10.0

  m_std <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y_shifted,
    propensity_train = pi_x,
    num_gfr = 5,
    num_burnin = 10,
    num_mcmc = 20,
    general_params = list(standardize = TRUE, random_seed = 1)
  )
  m_unstd <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y_shifted,
    propensity_train = pi_x,
    num_gfr = 5,
    num_burnin = 10,
    num_mcmc = 20,
    general_params = list(standardize = FALSE, random_seed = 1)
  )

  rmse_unstd <- sqrt(mean((rowMeans(m_unstd$y_hat_train) - y_shifted)^2))
  expect_lt(rmse_unstd, 0.75)
  expect_equal(mean(m_unstd$tau_hat_train), mean(m_std$tau_hat_train), tolerance = 0.25)
  expect_equal(mean(m_unstd$sigma2_global_samples), mean(m_std$sigma2_global_samples), tolerance = 0.35)
})

test_that("Variance forest weights propagate into BCF random effects, tau_0, and adaptive coding", {
  skip_on_cran()

  # 1. Exact scale-invariance identity for BCF RFX + variance forest (#457):
  # warm-starting from a heteroskedastic 1-tree variance forest v(x)/c with
  # sigma2_global_init = c * s0 and var_forest_prior_scale = b_forest / c leaves
  # effective observation variance s0 * v(x) invariant, so mu_hat, tau_hat, sigma2_x,
  # and rfx match to 1e-12 across MCMC steps iff exp(f_v(x_i)) is propagated to RFX.
  n <- 40
  group <- rep(1:4, each = n / 4)
  idx <- seq_len(n)
  X <- cbind(ifelse(idx <= n / 2, 0.0, 1.0), sin(idx))
  Z <- rep(c(0, 1), length.out = n)
  pi_vec <- rep(0.5, n)
  y <- c(-3.0, -1.0, 1.0, 3.0)[group] + 1.5 * Z + 0.2 * cos(3 * idx)
  c_scale <- 100.0
  set.seed(NULL)
  rfx_step_seed <- sample.int(1000000L, 1L)

  init_m <- suppressWarnings(bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    rfx_group_ids_train = group,
    num_gfr = 0,
    num_burnin = 0,
    num_mcmc = 1,
    general_params = list(
      standardize = FALSE,
      sigma2_global_init = 1.5,
      propensity_covariate = "none",
      adaptive_coding = FALSE
    ),
    prognostic_forest_params = list(
      num_trees = 5,
      alpha = 0.0,
      sample_sigma2_leaf = FALSE,
      sigma2_leaf_init = 0.2
    ),
    treatment_effect_forest_params = list(
      num_trees = 5,
      alpha = 0.0,
      sample_intercept = FALSE,
      sample_sigma2_leaf = FALSE,
      sigma2_leaf_init = 0.2
    ),
    variance_forest_params = list(num_trees = 1, alpha = 0.0),
    random_effects_params = list(model_spec = "intercept_only")
  ))
  init_m$forests_mu$set_root_leaves(0, 0.0)
  init_m$forests_tau$set_root_leaves(0, 0.0)

  fit_bcf_rfx_scaled <- function(scale_factor) {
    init_m$forests_variance$set_root_leaves(0, log(0.8 / scale_factor))
    set.seed(rfx_step_seed)
    suppressWarnings(bcf(
      X_train = X,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      rfx_group_ids_train = group,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 5,
      previous_model_json = saveBCFModelToJsonString(init_m),
      previous_model_warmstart_sample_num = 1,
      general_params = list(
        standardize = FALSE,
        sigma2_global_init = scale_factor * 1.5,
        propensity_covariate = "none",
        adaptive_coding = FALSE,
        random_seed = rfx_step_seed
      ),
      prognostic_forest_params = list(
        num_trees = 5,
        min_samples_leaf = 2,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.2
      ),
      treatment_effect_forest_params = list(
        num_trees = 5,
        min_samples_leaf = 2,
        sample_intercept = FALSE,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.2
      ),
      variance_forest_params = list(
        num_trees = 1,
        min_samples_leaf = 2,
        var_forest_prior_shape = 2.5,
        var_forest_prior_scale = 1.2 / scale_factor
      ),
      random_effects_params = list(model_spec = "intercept_only")
    ))
  }

  m_rfx_1 <- fit_bcf_rfx_scaled(1.0)
  m_rfx_c <- fit_bcf_rfx_scaled(c_scale)
  expect_equal(m_rfx_c$sigma2_x_hat_train, m_rfx_1$sigma2_x_hat_train, tolerance = 1e-12)
  expect_equal(m_rfx_c$mu_hat_train, m_rfx_1$mu_hat_train, tolerance = 1e-12)
  expect_equal(m_rfx_c$tau_hat_train, m_rfx_1$tau_hat_train, tolerance = 1e-12)
  expect_equal(
    predict(m_rfx_c, X = X, Z = Z, propensity = pi_vec, rfx_group_ids = group, terms = "rfx"),
    predict(m_rfx_1, X = X, Z = Z, propensity = pi_vec, rfx_group_ids = group, terms = "rfx"),
    tolerance = 1e-12
  )

  # 2. Exact 1-step equivalence (#457): warm-starting a heteroskedastic variance forest
  # with v(x) in {0.2, 5.0} produces identical 1-step mu, tau, tau_0, and (b_0, b_1)
  # draws to running with fixed observation_weights = 1 / v(x) in {5.0, 0.2}.
  n_het <- 20
  half <- n_het / 2
  idx_het <- seq_len(n_het)
  X_het <- matrix(c(rep(0, half), rep(1, half)), ncol = 1)
  Z_het <- rep(c(0, 1), length.out = n_het)
  pi_het <- rep(0.5, n_het)
  y_het <- ifelse(idx_het <= half, 2.0 * Z_het, -4.0 * Z_het) + 0.1 * sin(idx_het)
  obs_w_equiv <- ifelse(X_het[, 1] <= 0.5, 5.0, 0.2)

  for (spec in list(
    list(adaptive_coding = FALSE, sample_intercept = TRUE, tau_root = 0.0),
    list(adaptive_coding = TRUE, sample_intercept = FALSE, tau_root = 1.0)
  )) {
    set.seed(NULL)
    init_seed <- sample.int(1000000L, 1L)
    step_seed <- sample.int(1000000L, 1L)

    set.seed(init_seed)
    base_var <- suppressWarnings(bcf(
      X_train = X_het,
      Z_train = Z_het,
      y_train = y_het,
      propensity_train = pi_het,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 1,
      general_params = list(
        standardize = FALSE,
        sigma2_global_init = 1.0,
        propensity_covariate = "none",
        adaptive_coding = spec$adaptive_coding,
        random_seed = init_seed
      ),
      prognostic_forest_params = list(
        num_trees = 1,
        alpha = 0.0,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.5
      ),
      treatment_effect_forest_params = list(
        num_trees = 1,
        alpha = 0.0,
        sample_sigma2_leaf = FALSE,
        sample_intercept = spec$sample_intercept,
        sigma2_leaf_init = 0.5
      ),
      variance_forest_params = list(num_trees = 1, alpha = 0.0)
    ))
    base_var$forests_mu$set_root_leaves(0, 0.0)
    base_var$forests_tau$set_root_leaves(0, spec$tau_root)
    if (spec$sample_intercept) {
      base_var$tau_0_samples[1] <- 0.0
    }
    if (spec$adaptive_coding) {
      base_var$b_0_samples[1] <- -0.5
      base_var$b_1_samples[1] <- 0.5
    }
    base_var$forests_variance$add_numeric_split_tree(
      0, 0, 0, 0, 0.5, log(0.2), log(5.0)
    )

    set.seed(init_seed)
    base_obs <- bcf(
      X_train = X_het,
      Z_train = Z_het,
      y_train = y_het,
      propensity_train = pi_het,
      observation_weights = obs_w_equiv,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 1,
      general_params = list(
        standardize = FALSE,
        sample_sigma2_global = FALSE,
        sigma2_global_init = 1.0,
        propensity_covariate = "none",
        adaptive_coding = spec$adaptive_coding,
        random_seed = init_seed
      ),
      prognostic_forest_params = list(
        num_trees = 1,
        alpha = 0.0,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.5
      ),
      treatment_effect_forest_params = list(
        num_trees = 1,
        alpha = 0.0,
        sample_sigma2_leaf = FALSE,
        sample_intercept = spec$sample_intercept,
        sigma2_leaf_init = 0.5
      )
    )
    base_obs$forests_mu$set_root_leaves(0, 0.0)
    base_obs$forests_tau$set_root_leaves(0, spec$tau_root)
    if (spec$sample_intercept) {
      base_obs$tau_0_samples[1] <- 0.0
    }
    if (spec$adaptive_coding) {
      base_obs$b_0_samples[1] <- -0.5
      base_obs$b_1_samples[1] <- 0.5
    }

    js_var <- saveBCFModelToJsonString(base_var)
    js_obs <- saveBCFModelToJsonString(base_obs)

    set.seed(step_seed)
    step_var <- suppressWarnings(bcf(
      X_train = X_het,
      Z_train = Z_het,
      y_train = y_het,
      propensity_train = pi_het,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 1,
      previous_model_json = js_var,
      previous_model_warmstart_sample_num = 1,
      general_params = list(
        standardize = FALSE,
        sigma2_global_init = 1.0,
        propensity_covariate = "none",
        adaptive_coding = spec$adaptive_coding,
        random_seed = step_seed
      ),
      prognostic_forest_params = list(
        num_trees = 1,
        min_samples_leaf = 2,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.5
      ),
      treatment_effect_forest_params = list(
        num_trees = 1,
        min_samples_leaf = 2,
        sample_sigma2_leaf = FALSE,
        sample_intercept = spec$sample_intercept,
        sigma2_leaf_init = 0.5
      ),
      variance_forest_params = list(num_trees = 1, min_samples_leaf = 2)
    ))

    set.seed(step_seed)
    step_obs <- suppressWarnings(bcf(
      X_train = X_het,
      Z_train = Z_het,
      y_train = y_het,
      propensity_train = pi_het,
      observation_weights = obs_w_equiv,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 1,
      previous_model_json = js_obs,
      previous_model_warmstart_sample_num = 1,
      general_params = list(
        standardize = FALSE,
        sample_sigma2_global = FALSE,
        sigma2_global_init = 1.0,
        propensity_covariate = "none",
        adaptive_coding = spec$adaptive_coding,
        random_seed = step_seed
      ),
      prognostic_forest_params = list(
        num_trees = 1,
        min_samples_leaf = 2,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.5
      ),
      treatment_effect_forest_params = list(
        num_trees = 1,
        min_samples_leaf = 2,
        sample_sigma2_leaf = FALSE,
        sample_intercept = spec$sample_intercept,
        sigma2_leaf_init = 0.5
      )
    ))

    expect_equal(step_var$mu_hat_train, step_obs$mu_hat_train, tolerance = 1e-12)
    expect_equal(step_var$tau_hat_train, step_obs$tau_hat_train, tolerance = 1e-12)
    if (spec$sample_intercept) {
      expect_equal(step_var$tau_0_samples, step_obs$tau_0_samples, tolerance = 1e-12)
    }
    if (spec$adaptive_coding) {
      expect_equal(step_var$b_0_samples, step_obs$b_0_samples, tolerance = 1e-12)
      expect_equal(step_var$b_1_samples, step_obs$b_1_samples, tolerance = 1e-12)
    }
  }
})

test_that("BCF previous_model_json ignores default num_gfr and updates tau leaf scale in GFR", {
  skip_on_cran()

  n <- 40
  idx <- seq_len(n)
  X <- cbind(sin(idx), cos(idx), idx / n)
  Z <- as.numeric(idx %% 2 == 0)
  pi_vec <- rep(0.5, n)
  f <- 2.0 * X[, 3] + 4.0 * (X[, 3] - 0.5) * Z
  y <- f + 0.1 * sin(11 * idx)

  prev <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    num_gfr = 0,
    num_burnin = 5,
    num_mcmc = 3,
    general_params = list(propensity_covariate = "none"),
    prognostic_forest_params = list(num_trees = 5, min_samples_leaf = 2),
    treatment_effect_forest_params = list(
      num_trees = 5,
      min_samples_leaf = 2,
      sample_sigma2_leaf = TRUE
    )
  )
  js <- saveBCFModelToJsonString(prev)

  set.seed(NULL)
  pair_seed <- sample.int(1000000L, 1L)

  set.seed(pair_seed)
  fresh <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    num_mcmc = 3,
    general_params = list(random_seed = pair_seed, propensity_covariate = "none"),
    prognostic_forest_params = list(num_trees = 5, min_samples_leaf = 2),
    treatment_effect_forest_params = list(num_trees = 5, min_samples_leaf = 2)
  )

  set.seed(pair_seed)
  continued_1 <- suppressWarnings(bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    num_mcmc = 3,
    previous_model_json = js,
    previous_model_warmstart_sample_num = 3,
    general_params = list(
      random_seed = pair_seed,
      propensity_covariate = "none",
      num_chains = 1
    ),
    prognostic_forest_params = list(num_trees = 5, min_samples_leaf = 2),
    treatment_effect_forest_params = list(
      num_trees = 5,
      min_samples_leaf = 2,
      sample_sigma2_leaf = TRUE
    )
  ))

  set.seed(pair_seed)
  expect_warning(
    continued <- bcf(
      X_train = X,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      num_mcmc = 3,
      previous_model_json = js,
      previous_model_warmstart_sample_num = 3,
      general_params = list(
        random_seed = pair_seed,
        propensity_covariate = "none",
        num_chains = 6
      ),
      prognostic_forest_params = list(num_trees = 5, min_samples_leaf = 2),
      treatment_effect_forest_params = list(
        num_trees = 5,
        min_samples_leaf = 2,
        sample_sigma2_leaf = TRUE
      )
    ),
    "num_gfr will be ignored"
  )
  expect_equal(continued$model_params$num_gfr, 0)
  expect_equal(dim(continued$y_hat_train), c(n, 18))
  expect_false(isTRUE(all.equal(continued$y_hat_train[, 1:3], fresh$y_hat_train)))
  expect_equal(continued$y_hat_train[, 1:3], continued_1$y_hat_train, tolerance = 1e-12)

  # Verify GFR sample_sigma2_leaf_tau updates tau's config rather than mu's config (#461):
  # comparing two 2-step GFR runs with identical sigma2_leaf_shape on tau (hence identical RNG
  # consumption on step 1) but distinct sigma2_leaf_scale on tau, step-2 mu_hat matches to 1e-12
  # (mu's config was not overwritten) while step-2 tau_hat diverges (tau's config was updated).
  set.seed(NULL)
  gfr_tau_seed <- sample.int(1000000L, 1L)
  fit_gfr_tau <- function(b_leaf_tau) {
    set.seed(gfr_tau_seed)
    bcf(
      X_train = X,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      num_gfr = 2,
      num_burnin = 0,
      num_mcmc = 0,
      general_params = list(
        random_seed = gfr_tau_seed,
        propensity_covariate = "none",
        keep_gfr = TRUE,
        standardize = FALSE
      ),
      prognostic_forest_params = list(
        num_trees = 5,
        min_samples_leaf = 2,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.2
      ),
      treatment_effect_forest_params = list(
        num_trees = 5,
        min_samples_leaf = 2,
        sample_sigma2_leaf = TRUE,
        sigma2_leaf_init = 0.2,
        sigma2_leaf_shape = 2.0,
        sigma2_leaf_scale = b_leaf_tau
      )
    )
  }
  m_gfr_hi <- fit_gfr_tau(100.0)
  m_gfr_lo <- fit_gfr_tau(1e-4)
  expect_equal(m_gfr_hi$mu_hat_train[, 2], m_gfr_lo$mu_hat_train[, 2], tolerance = 1e-12)
  expect_false(isTRUE(all.equal(m_gfr_hi$tau_hat_train[, 2], m_gfr_lo$tau_hat_train[, 2])))
})

test_that("BCF handles logical/1-level categorical columns and upfront test-set/constant-y checks", {
  skip_on_cran()

  set.seed(461)
  n <- 100
  idx <- seq_len(n)
  df <- data.frame(
    x = runif(n),
    flag = (idx %% 2 == 0),
    const_fac = factor(rep("only", n)),
    stringsAsFactors = FALSE
  )
  Z <- as.numeric(idx %% 2 == 1)
  pi_vec <- rep(0.5, n)
  y <- df$x + as.numeric(df$flag) + 1.5 * Z + rnorm(n, sd = 0.05)

  m_bcf <- bcf(
    X_train = df,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    num_gfr = 3,
    num_burnin = 0,
    num_mcmc = 5,
    general_params = list(random_seed = 5),
    prognostic_forest_params = list(num_trees = 10),
    treatment_effect_forest_params = list(num_trees = 5)
  )
  expect_true(all(is.finite(m_bcf$y_hat_train)))

  X_mat <- cbind(df$x, as.numeric(df$flag))
  expect_error(
    bcf(X_train = X_mat, Z_train = Z, y_train = rep(2.0, n)),
    "y_train is constant"
  )
  expect_error(
    bcf(
      X_train = X_mat,
      Z_train = Z,
      y_train = rep(2.0, n),
      general_params = list(standardize = FALSE)
    ),
    "positive scalar"
  )
  expect_error(
    bcf(X_train = X_mat, Z_train = Z, y_train = y, X_test = X_mat[1:10, ]),
    "Z_test must be provided"
  )
  expect_error(
    bcf(
      X_train = X_mat,
      Z_train = Z,
      y_train = y,
      X_test = X_mat[1:10, ],
      Z_test = Z[1:10],
      rfx_group_ids_train = rep(1:4, length.out = n)
    ),
    "rfx_group_ids_test must be provided"
  )
  expect_error(
    bcf(
      X_train = X_mat,
      Z_train = Z,
      y_train = y,
      propensity_train = pi_vec,
      X_test = X_mat[1:10, ],
      Z_test = Z[1:10]
    ),
    "Propensity score must be provided"
  )
  # When propensity_covariate == 'none', propensity_test is not required
  m_pi_none <- bcf(
    X_train = X_mat,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    X_test = X_mat[1:10, ],
    Z_test = Z[1:10],
    num_gfr = 2,
    num_burnin = 0,
    num_mcmc = 2,
    general_params = list(propensity_covariate = "none"),
    prognostic_forest_params = list(num_trees = 5),
    treatment_effect_forest_params = list(num_trees = 5)
  )
  expect_equal(dim(m_pi_none$y_hat_test), c(10, 2))
})

test_that("BCF probit includes tau_0 in latent draws and rejects cloglog link", {
  skip_on_cran()

  set.seed(42)
  n <- 400
  X <- matrix(runif(n * 2, -1, 1), ncol = 2)
  Z <- as.numeric(rbinom(n, 1, 0.5))
  pi_vec <- rep(0.5, n)
  # Probit DGP with no treatment effect heterogeneity on the probit scale (tau = +1.4)
  latent <- -0.5 + 0.4 * X[, 1] + 1.4 * Z + rnorm(n)
  y <- as.numeric(latent > 0)

  # 1. cloglog-rfx-bcf (#461): bcf() rejects cloglog link cleanly
  for (outcome_type in c("binary", "ordinal")) {
    expect_error(
      bcf(
        X_train = X[1:30, ],
        Z_train = Z[1:30],
        y_train = y[1:30],
        propensity_train = pi_vec[1:30],
        num_gfr = 2,
        num_mcmc = 2,
        general_params = list(
          outcome_model = OutcomeModel(outcome = outcome_type, link = "cloglog")
        )
      ),
      "cloglog"
    )
  }

  # 2. bcf-probit-tau0 (#461): exact 1-step equivalence between two warm-start states
  # that carry the same total CATE (c0 = 3.5) either in tau_0 (State A: tau(x)=0, tau_0=c0)
  # or in the tau(x) root (State B: tau(x)=c0, tau_0=0). Iff Z * tau_0 is included in
  # eta_pred, both states produce identical latent probit draws z and identical mu_hat
  # draws (to 1e-12), while their 1-step conjugate tau_0 draws differ by exact
  # c0 * n_treated / (n_treated + 1 / tau_0_prior_var) to 1e-12.
  n_prob <- 40
  X_prob <- matrix(runif(n_prob * 2, -1, 1), ncol = 2)
  Z_prob <- rep(c(0, 1), length.out = n_prob)
  pi_prob <- rep(0.5, n_prob)
  y_prob <- as.numeric(0.3 * X_prob[, 1] + 1.2 * Z_prob > 0)
  c0 <- 3.5
  tau0_prior_var <- 2.0
  n_treated <- sum(Z_prob)

  set.seed(NULL)
  probit_pair_seed <- sample.int(1000000L, 1L)

  make_probit_state <- function(tau_root_val, tau0_val) {
    m <- suppressWarnings(bcf(
      X_train = X_prob,
      Z_train = Z_prob,
      y_train = y_prob,
      propensity_train = pi_prob,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 1,
      general_params = list(
        propensity_covariate = "none",
        adaptive_coding = FALSE,
        outcome_model = OutcomeModel(outcome = "binary", link = "probit")
      ),
      prognostic_forest_params = list(
        num_trees = 5,
        alpha = 0.0,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.2
      ),
      treatment_effect_forest_params = list(
        num_trees = 1,
        alpha = 0.0,
        sample_intercept = TRUE,
        tau_0_prior_var = tau0_prior_var,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.2
      )
    ))
    m$forests_mu$set_root_leaves(0, 0.0)
    m$forests_tau$set_root_leaves(0, tau_root_val)
    m$tau_0_samples[1] <- tau0_val
    saveBCFModelToJsonString(m)
  }

  run_probit_step <- function(prev_js) {
    set.seed(probit_pair_seed)
    suppressWarnings(bcf(
      X_train = X_prob,
      Z_train = Z_prob,
      y_train = y_prob,
      propensity_train = pi_prob,
      num_gfr = 0,
      num_burnin = 0,
      num_mcmc = 1,
      previous_model_json = prev_js,
      previous_model_warmstart_sample_num = 1,
      general_params = list(
        random_seed = probit_pair_seed,
        propensity_covariate = "none",
        adaptive_coding = FALSE,
        outcome_model = OutcomeModel(outcome = "binary", link = "probit")
      ),
      prognostic_forest_params = list(
        num_trees = 5,
        min_samples_leaf = 2,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.2
      ),
      treatment_effect_forest_params = list(
        num_trees = 1,
        min_samples_leaf = 2,
        sample_intercept = TRUE,
        tau_0_prior_var = tau0_prior_var,
        sample_sigma2_leaf = FALSE,
        sigma2_leaf_init = 0.2
      )
    ))
  }

  step_a <- run_probit_step(make_probit_state(0.0, c0))
  step_b <- run_probit_step(make_probit_state(c0, 0.0))
  expect_equal(step_a$mu_hat_train, step_b$mu_hat_train, tolerance = 1e-12)
  expected_tau0_shift <- c0 * n_treated / (n_treated + 1.0 / tau0_prior_var)
  expect_equal(
    as.numeric(step_a$tau_0_samples[1] - step_b$tau_0_samples[1]),
    expected_tau0_shift,
    tolerance = 1e-12
  )
})

test_that("BCF multi-chain keep_burnin and combined JSON adaptive coding work (#461)", {
  skip_on_cran()

  set.seed(461)
  n <- 60
  X <- matrix(runif(n * 3), ncol = 3)
  pi_vec <- rep(0.5, n)
  Z <- rbinom(n, 1, pi_vec)
  y <- 1.5 * X[, 1] + 2.0 * Z * X[, 2] + rnorm(n, sd = 0.2)

  # 1. Multi-chain keep_burnin = TRUE retains num_burnin * num_chains draws
  m_kb <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    num_gfr = 2,
    num_burnin = 4,
    num_mcmc = 5,
    general_params = list(
      random_seed = 1L,
      keep_gfr = FALSE,
      keep_burnin = TRUE,
      num_chains = 2
    ),
    prognostic_forest_params = list(num_trees = 10),
    treatment_effect_forest_params = list(num_trees = 5)
  )
  expect_equal(m_kb$model_params$num_samples, 18)
  expect_equal(dim(m_kb$y_hat_train), c(n, 18))
  expect_equal(dim(m_kb$tau_hat_train), c(n, 18))

  # 2. Combined JSON with adaptive_coding = TRUE and sample_sigma2_leaf = TRUE on tau forest
  m1 <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    num_gfr = 0,
    num_burnin = 2,
    num_mcmc = 5,
    general_params = list(random_seed = 11L, adaptive_coding = TRUE),
    prognostic_forest_params = list(num_trees = 10),
    treatment_effect_forest_params = list(
      num_trees = 5,
      sample_sigma2_leaf = TRUE
    )
  )
  m2 <- bcf(
    X_train = X,
    Z_train = Z,
    y_train = y,
    propensity_train = pi_vec,
    num_gfr = 0,
    num_burnin = 2,
    num_mcmc = 5,
    general_params = list(random_seed = 12L, adaptive_coding = TRUE),
    prognostic_forest_params = list(num_trees = 10),
    treatment_effect_forest_params = list(
      num_trees = 5,
      sample_sigma2_leaf = TRUE
    )
  )
  combined <- createBCFModelFromCombinedJsonString(
    list(saveBCFModelToJsonString(m1), saveBCFModelToJsonString(m2))
  )
  expect_true(isTRUE(combined$model_params$sample_sigma2_leaf_tau))
  expect_equal(
    combined$sigma2_leaf_tau_samples,
    c(m1$sigma2_leaf_tau_samples, m2$sigma2_leaf_tau_samples),
    tolerance = 1e-12
  )
  expect_equal(
    combined$b_1_samples,
    c(m1$b_1_samples, m2$b_1_samples),
    tolerance = 1e-12
  )
  p_comb <- predict(combined, X = X[1:8, ], Z = Z[1:8], propensity = pi_vec[1:8])
  p1 <- predict(m1, X = X[1:8, ], Z = Z[1:8], propensity = pi_vec[1:8])
  p2 <- predict(m2, X = X[1:8, ], Z = Z[1:8], propensity = pi_vec[1:8])
  expect_equal(p_comb$tau_hat, cbind(p1$tau_hat, p2$tau_hat), tolerance = 1e-12)
  expect_equal(p_comb$y_hat, cbind(p1$y_hat, p2$y_hat), tolerance = 1e-12)
})
