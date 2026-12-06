make_bart_data <- function(n = 100, p = 5, seed = 42) {
  set.seed(seed)
  X <- matrix(runif(n * p), ncol = p)
  y <- sin(X[, 1] * pi) + rnorm(n, 0, 0.1)
  n_train <- as.integer(0.8 * n)
  list(
    X_train = X[1:n_train, ], y_train = y[1:n_train],
    X_test = X[(n_train + 1):n, ], n_train = n_train, n_test = n - n_train
  )
}

make_bcf_data <- function(n = 100, p = 5, seed = 42) {
  set.seed(seed)
  X <- matrix(runif(n * p), ncol = p)
  pi_X <- 0.25 + 0.5 * X[, 1]
  Z <- rbinom(n, 1, pi_X)
  y <- pi_X * 5 + X[, 2] * 2 * Z + rnorm(n, 0, 1)
  n_train <- as.integer(0.8 * n)
  list(
    X_train = X[1:n_train, ], Z_train = Z[1:n_train], y_train = y[1:n_train],
    pi_train = pi_X[1:n_train], X_test = X[(n_train + 1):n, ],
    Z_test = Z[(n_train + 1):n], pi_test = pi_X[(n_train + 1):n],
    n_train = n_train, n_test = n - n_train
  )
}

test_that("BART: uniform weights produce identical predictions to no weights", {
  skip_on_cran()
  d <- make_bart_data()
  num_mcmc <- 10

  set.seed(1)
  m1 <- bart(
    X_train = d$X_train, y_train = d$y_train, X_test = d$X_test,
    num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc,
    general_params = list(random_seed = 1L)
  )

  set.seed(1)
  m2 <- bart(
    X_train = d$X_train, y_train = d$y_train, X_test = d$X_test,
    observation_weights = rep(1.0, d$n_train),
    num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc,
    general_params = list(random_seed = 1L)
  )

  expect_equal(m1$y_hat_train, m2$y_hat_train)
  expect_equal(m1$y_hat_test, m2$y_hat_test)
})

test_that("BART: non-uniform weights run and produce correct output shape", {
  skip_on_cran()
  d <- make_bart_data()
  num_mcmc <- 10
  weights <- runif(d$n_train, 0.5, 2.0)

  expect_no_error(
    m <- bart(
      X_train = d$X_train, y_train = d$y_train, X_test = d$X_test,
      observation_weights = weights,
      num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc
    )
  )
  expect_equal(dim(m$y_hat_train), c(d$n_train, num_mcmc))
  expect_equal(dim(m$y_hat_test), c(d$n_test, num_mcmc))
})

test_that("BART: all-zero weights (prior mode) run with num_gfr = 0", {
  skip_on_cran()
  d <- make_bart_data()
  num_mcmc <- 10

  # Default improper IG(0, 0) prior on sigma2 must raise an error
  expect_error(
    bart(
      X_train = d$X_train, y_train = d$y_train,
      observation_weights = rep(0.0, d$n_train),
      num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc
    ),
    "improper"
  )

  # Fixed sigma2 produces finite prior draws
  expect_no_error(
    m <- bart(
      X_train = d$X_train, y_train = d$y_train,
      observation_weights = rep(0.0, d$n_train),
      num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc,
      general_params = list(sample_sigma2_global = FALSE, random_seed = 1L)
    )
  )
  expect_equal(dim(m$y_hat_train), c(d$n_train, num_mcmc))
  expect_true(all(is.finite(m$y_hat_train)))

  # Proper sigma2 prior samples IG(a, b) without n/2 inflation
  m_proper <- bart(
    X_train = d$X_train, y_train = d$y_train,
    observation_weights = rep(0.0, d$n_train),
    num_gfr = 0, num_burnin = 0, num_mcmc = 200,
    general_params = list(
      standardize = FALSE,
      sample_sigma2_global = TRUE,
      sigma2_global_shape = 4.0,
      sigma2_global_scale = 8.0,
      random_seed = 2L
    )
  )
  expect_true(all(is.finite(m_proper$y_hat_train)))
  expect_true(all(is.finite(m_proper$sigma2_global_samples)))
  expect_lt(abs(mean(1.0 / m_proper$sigma2_global_samples) - 0.5), 0.15)
})

test_that("BART: precision weight direction, constant scaling, probit, and RFX", {
  skip_on_cran()
  set.seed(10)
  n <- 120
  X <- matrix(runif(n * 2), ncol = 2)
  first <- seq_len(n) <= (n %/% 2)
  y <- ifelse(first, 0.0, 10.0) + rnorm(n, 0, 0.5)
  w <- ifelse(first, 100.0, 1.0)

  m <- bart(
    X_train = X, y_train = y,
    observation_weights = w,
    num_gfr = 0, num_burnin = 100, num_mcmc = 100,
    general_params = list(random_seed = 1L),
    mean_forest_params = list(num_trees = 1, alpha = 1e-9)
  )
  prec_mean <- weighted.mean(y, w)
  expect_lt(abs(mean(m$y_hat_train) - prec_mean), 0.5)

  # Constant weights c = 100 rescale global sigma2 by exact c and leave y_hat invariant
  c_scale <- 100.0
  f <- 5.0 * X[, 1]
  y_reg <- f + rnorm(n, 0, 1.0)
  set.seed(NULL)
  pair_seed_scale <- sample.int(1000000L, 1L)
  pair_seed_zero <- sample.int(1000000L, 1L)
  set.seed(100)
  m1 <- bart(
    X_train = X, y_train = y_reg,
    observation_weights = rep(1.0, n),
    num_gfr = 0, num_burnin = 0, num_mcmc = 5,
    general_params = list(
      standardize = FALSE,
      sigma2_global_init = 1.5,
      random_seed = pair_seed_scale
    )
  )
  m100 <- bart(
    X_train = X, y_train = y_reg,
    observation_weights = rep(c_scale, n),
    num_gfr = 0, num_burnin = 0, num_mcmc = 5,
    general_params = list(
      standardize = FALSE,
      sigma2_global_init = c_scale * 1.5,
      random_seed = pair_seed_scale
    )
  )
  expect_equal(m100$y_hat_train, m1$y_hat_train, tolerance = 1e-12)
  expect_equal(
    m100$sigma2_global_samples,
    c_scale * m1$sigma2_global_samples,
    tolerance = 1e-12
  )

  # Partial-zero weights completely ignore zero-weight outlier rows when priors and mean match
  w_partial <- rep(1.0, n)
  w_partial[1:10] <- 0.0
  y_base <- y_reg
  y_base[1:10] <- 0.0
  y_corrupt <- y_base
  y_corrupt[1:5] <- 1e6
  y_corrupt[6:10] <- -1e6
  m_base <- bart(
    X_train = X, y_train = y_base,
    observation_weights = w_partial,
    num_gfr = 0, num_burnin = 0, num_mcmc = 5,
    general_params = list(
      standardize = FALSE,
      sigma2_global_init = 1.0,
      random_seed = pair_seed_zero
    ),
    mean_forest_params = list(sigma2_leaf_init = 0.05, sigma2_leaf_scale = 0.05)
  )
  m_partial <- bart(
    X_train = X, y_train = y_corrupt,
    observation_weights = w_partial,
    num_gfr = 0, num_burnin = 0, num_mcmc = 5,
    general_params = list(
      standardize = FALSE,
      sigma2_global_init = 1.0,
      random_seed = pair_seed_zero
    ),
    mean_forest_params = list(sigma2_leaf_init = 0.05, sigma2_leaf_scale = 0.05)
  )
  expect_equal(m_partial$y_hat_train, m_base$y_hat_train, tolerance = 1e-12)
  expect_equal(
    m_partial$sigma2_global_samples,
    m_base$sigma2_global_samples,
    tolerance = 1e-12
  )

  # Probit latent weights match analytical posterior mode (Phi(eta*) ≈ 0.604 vs 0.396)
  y_bin <- ifelse(first, 1, 0)
  m_prob_hi <- bart(
    X_train = X, y_train = y_bin,
    observation_weights = ifelse(first, 25.0, 1.0),
    num_gfr = 0, num_burnin = 100, num_mcmc = 100,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "binary", link = "probit"),
      sample_sigma2_global = FALSE,
      random_seed = 5L
    ),
    mean_forest_params = list(num_trees = 1, alpha = 1e-9, sample_sigma2_leaf = FALSE)
  )
  probs_hi <- predict(m_prob_hi, X = X, type = "mean", scale = "probability", terms = "y_hat")
  expect_lt(abs(mean(probs_hi) - 0.604), 0.04)

  m_prob_lo <- bart(
    X_train = X, y_train = y_bin,
    observation_weights = ifelse(first, 1.0, 25.0),
    num_gfr = 0, num_burnin = 100, num_mcmc = 100,
    general_params = list(
      outcome_model = OutcomeModel(outcome = "binary", link = "probit"),
      sample_sigma2_global = FALSE,
      random_seed = 5L
    ),
    mean_forest_params = list(num_trees = 1, alpha = 1e-9, sample_sigma2_leaf = FALSE)
  )
  probs_lo <- predict(m_prob_lo, X = X, type = "mean", scale = "probability", terms = "y_hat")
  expect_lt(abs(mean(probs_lo) - 0.396), 0.04)

  # Random effects respect observation weights
  group_ids <- rep(c(1L, 2L), length.out = n)
  y_rfx <- ifelse(first, 0.0, 10.0) + rnorm(n, 0, 0.2)
  m_rfx <- bart(
    X_train = X, y_train = y_rfx,
    rfx_group_ids_train = group_ids,
    observation_weights = ifelse(first, 100.0, 1.0),
    num_gfr = 0, num_burnin = 100, num_mcmc = 100,
    general_params = list(standardize = FALSE, random_seed = 6L),
    mean_forest_params = list(num_trees = 1, alpha = 1e-9),
    random_effects_params = list(model_spec = "intercept_only")
  )
  preds_rfx <- predict(
    m_rfx, X = X, rfx_group_ids = group_ids, type = "mean", terms = "y_hat"
  )
  expect_lt(mean(preds_rfx), 1.5)
})

test_that("BART: non-numeric observation_weights raises error", {
  skip_on_cran()
  d <- make_bart_data()
  expect_error(
    bart(
      X_train = d$X_train, y_train = d$y_train,
      observation_weights = as.character(rep(1, d$n_train)),
      num_gfr = 0, num_burnin = 0, num_mcmc = 5
    ),
    "numeric"
  )
})

test_that("BART: wrong-length observation_weights raises error", {
  skip_on_cran()
  d <- make_bart_data()
  expect_error(
    bart(
      X_train = d$X_train, y_train = d$y_train,
      observation_weights = rep(1.0, d$n_train + 1),
      num_gfr = 0, num_burnin = 0, num_mcmc = 5
    ),
    "nrow"
  )
})

test_that("BART: negative observation_weights raises error", {
  skip_on_cran()
  d <- make_bart_data()
  weights <- rep(1.0, d$n_train)
  weights[1] <- -1.0
  expect_error(
    bart(
      X_train = d$X_train, y_train = d$y_train,
      observation_weights = weights,
      num_gfr = 0, num_burnin = 0, num_mcmc = 5
    ),
    "negative"
  )
})

test_that("BART: all-zero weights with num_gfr > 0 raises error", {
  skip_on_cran()
  d <- make_bart_data()
  expect_error(
    bart(
      X_train = d$X_train, y_train = d$y_train,
      observation_weights = rep(0.0, d$n_train),
      num_gfr = 5, num_burnin = 0, num_mcmc = 10
    ),
    "num_gfr"
  )
})

test_that("BART: observation_weights with cloglog outcome raises error", {
  skip_on_cran()
  d <- make_bart_data()
  y_ord <- sample(1:3, d$n_train, replace = TRUE)
  expect_error(
    bart(
      X_train = d$X_train, y_train = y_ord,
      observation_weights = rep(1.0, d$n_train),
      num_gfr = 0, num_burnin = 0, num_mcmc = 5,
      general_params = list(outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog"))
    ),
    "cloglog"
  )
})

test_that("BART: observation_weights with variance forest raises warning", {
  skip_on_cran()
  d <- make_bart_data()
  expect_warning(
    bart(
      X_train = d$X_train, y_train = d$y_train,
      observation_weights = rep(1.0, d$n_train),
      num_gfr = 0, num_burnin = 0, num_mcmc = 5,
      variance_forest_params = list(num_trees = 5)
    ),
    "variance forest"
  )
})

test_that("BCF: uniform weights produce identical predictions to no weights", {
  skip_on_cran()
  d <- make_bcf_data()
  num_mcmc <- 10

  set.seed(1)
  m1 <- bcf(
    X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
    propensity_train = d$pi_train, X_test = d$X_test,
    Z_test = d$Z_test, propensity_test = d$pi_test,
    num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc,
    general_params = list(random_seed = 1L)
  )

  set.seed(1)
  m2 <- bcf(
    X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
    propensity_train = d$pi_train, X_test = d$X_test,
    Z_test = d$Z_test, propensity_test = d$pi_test,
    observation_weights = rep(1.0, d$n_train),
    num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc,
    general_params = list(random_seed = 1L)
  )

  expect_equal(m1$y_hat_train, m2$y_hat_train)
  expect_equal(m1$tau_hat_train, m2$tau_hat_train)
})

test_that("BCF: non-uniform weights run and produce correct output shape", {
  skip_on_cran()
  d <- make_bcf_data()
  num_mcmc <- 10
  weights <- runif(d$n_train, 0.5, 2.0)

  expect_no_error(
    m <- bcf(
      X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
      propensity_train = d$pi_train, X_test = d$X_test,
      Z_test = d$Z_test, propensity_test = d$pi_test,
      observation_weights = weights,
      num_gfr = 0, num_burnin = 0, num_mcmc = num_mcmc
    )
  )
  expect_equal(dim(m$y_hat_train), c(d$n_train, num_mcmc))
  expect_equal(dim(m$tau_hat_train), c(d$n_train, num_mcmc))
  expect_equal(dim(m$y_hat_test), c(d$n_test, num_mcmc))
  expect_equal(dim(m$tau_hat_test), c(d$n_test, num_mcmc))
})

test_that("BCF: negative observation_weights raises error", {
  skip_on_cran()
  d <- make_bcf_data()
  weights <- rep(1.0, d$n_train)
  weights[1] <- -1.0
  expect_error(
    bcf(
      X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
      propensity_train = d$pi_train,
      observation_weights = weights,
      num_gfr = 0, num_burnin = 0, num_mcmc = 5
    ),
    "negative"
  )
})

test_that("BCF: all-zero weights with num_gfr > 0 raises error", {
  skip_on_cran()
  d <- make_bcf_data()
  expect_error(
    bcf(
      X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
      propensity_train = d$pi_train,
      observation_weights = rep(0.0, d$n_train),
      num_gfr = 5, num_burnin = 0, num_mcmc = 10
    ),
    "num_gfr"
  )
})

test_that("BCF: observation_weights with cloglog outcome raises error", {
  skip_on_cran()
  d <- make_bcf_data()
  y_bin <- rbinom(d$n_train, 1, 0.5)
  expect_error(
    bcf(
      X_train = d$X_train, Z_train = d$Z_train, y_train = y_bin,
      propensity_train = d$pi_train,
      observation_weights = rep(1.0, d$n_train),
      num_gfr = 0, num_burnin = 0, num_mcmc = 5,
      general_params = list(outcome_model = OutcomeModel(outcome = "binary", link = "cloglog"))
    ),
    "cloglog"
  )
})

test_that("BCF: constant weights rescale sigma2 and zero weights sample finite prior", {
  skip_on_cran()
  d <- make_bcf_data(n = 80, seed = 9)
  c_scale <- 100.0
  set.seed(NULL)
  pair_seed <- sample.int(1000000L, 1L)
  m1 <- bcf(
    X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
    propensity_train = d$pi_train,
    observation_weights = rep(1.0, d$n_train),
    num_gfr = 0, num_burnin = 0, num_mcmc = 5,
    general_params = list(
      standardize = FALSE,
      sigma2_global_init = 1.5,
      adaptive_coding = TRUE,
      random_seed = pair_seed
    )
  )
  m100 <- bcf(
    X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
    propensity_train = d$pi_train,
    observation_weights = rep(c_scale, d$n_train),
    num_gfr = 0, num_burnin = 0, num_mcmc = 5,
    general_params = list(
      standardize = FALSE,
      sigma2_global_init = c_scale * 1.5,
      adaptive_coding = TRUE,
      random_seed = pair_seed
    )
  )
  expect_equal(m100$y_hat_train, m1$y_hat_train, tolerance = 1e-11)
  expect_equal(m100$tau_hat_train, m1$tau_hat_train, tolerance = 1e-11)
  expect_equal(
    m100$sigma2_global_samples,
    c_scale * m1$sigma2_global_samples,
    tolerance = 1e-11
  )

  set.seed(8)
  m_zero <- bcf(
    X_train = d$X_train, Z_train = d$Z_train, y_train = d$y_train,
    propensity_train = d$pi_train,
    observation_weights = rep(0.0, d$n_train),
    num_gfr = 0, num_burnin = 0, num_mcmc = 10,
    general_params = list(
      sample_sigma2_global = FALSE, adaptive_coding = TRUE, random_seed = 8L
    )
  )
  expect_true(all(is.finite(m_zero$y_hat_train)))
  expect_true(all(is.finite(m_zero$tau_hat_train)))
})
