/*!
 * Copyright (c) 2025 stochtree authors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef STOCHTREE_ORDINAL_SAMPLER_H_
#define STOCHTREE_ORDINAL_SAMPLER_H_

#include <stochtree/data.h>
#include <stochtree/ensemble.h>
#include <stochtree/gamma_sampler.h>
#include <stochtree/log.h>
#include <stochtree/partition_tracker.h>
#include <stochtree/tree.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace StochTree {

static inline double sample_exponential(double u, double rate) {
  if (std::isnan(u) || std::isnan(rate)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  CHECK_GE(u, 0.0);
  CHECK_LT(u, 1.0);
  CHECK_GT(rate, 0.0);
  return -std::log1p(-u) / rate;
}

static inline double sample_truncated_exponential_high(double u, double rate, double high) {
  if (std::isnan(u) || std::isnan(rate) || std::isnan(high)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  CHECK_GE(u, 0.0);
  CHECK_LE(u, 1.0);
  CHECK_GE(rate, 0.0);
  CHECK(std::isfinite(high));
  CHECK_GT(high, 0.0);
  double min_pos = (high >= std::numeric_limits<double>::min())
                       ? std::numeric_limits<double>::min()
                       : std::min(high, std::numeric_limits<double>::denorm_min());
  if (std::isinf(rate)) {
    return min_pos;
  }
  double x = rate * high;
  double draw;
  if (x <= 1e-8) {
    draw = high * u * (1.0 - 0.5 * x * (1.0 - u));
  } else {
    draw = -std::log1p(u * std::expm1(-x)) / rate;
  }
  return std::clamp(draw, min_pos, high);
}

static inline double sample_truncated_exponential_low(double u, double rate, double low) {
  if (std::isnan(u) || std::isnan(rate) || std::isnan(low)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  CHECK(std::isfinite(low));
  CHECK_GE(low, 0.0);
  return low + sample_exponential(u, rate);
}

static inline double sample_truncated_exponential_low_high(double u, double rate, double low, double high) {
  if (std::isnan(u) || std::isnan(rate) || std::isnan(low) || std::isnan(high)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  CHECK(std::isfinite(low));
  CHECK(std::isfinite(high));
  CHECK_GT(high, low);
  return low + sample_truncated_exponential_high(u, rate, high - low);
}

/*!
 * \brief Sampler for ordinal model hyperparameters
 * 
 * This class handles MCMC sampling for ordinal-specific parameters:
 * - Truncated exponential latent variables (Z)
 * - Cutpoint parameters (gamma)
 * - Cumulative sum of exp(gamma) (seg) [derived parameter]
 */
class OrdinalSampler {
 public:
  OrdinalSampler() {
    gamma_sampler_ = GammaSampler();
  }
  ~OrdinalSampler() {}

  /*!
   * \brief Sample from truncated exponential distribution
   * 
   * Samples from exponential distribution truncated to [low,high]
   * 
   * \param gen Random number generator
   * \param rate Rate parameter for exponential distribution
   * \param low Lower truncation bound
   * \param high Upper truncation bound
   * \return Sampled value from truncated exponential
   */
  static double SampleTruncatedExponential(std::mt19937& gen, double rate, double low = 0.0, double high = 1.0);

  /*!
   * \brief Update truncated exponential latent variables (Z)
   * 
   * \param dataset Forest dataset containing training data (covariates) and auxiliary data needed for sampling
   * \param outcome Vector of outcome values
   * \param gen Random number generator
   */
  void UpdateLatentVariables(ForestDataset& dataset, Eigen::VectorXd& outcome, std::mt19937& gen);

  /*!
   * \brief Update gamma cutpoint parameters
   * 
   * \param dataset Forest dataset containing training data (covariates) and auxiliary data needed for sampling
   * \param outcome Vector of outcome values
   * \param alpha_gamma Shape parameter for log-gamma prior on cutpoints gamma
   * \param beta_gamma Rate parameter for log-gamma prior on cutpoints gamma
   * \param gamma_0 Fixed value for first cutpoint parameter (for identifiability)
   * \param gen Random number generator
   */
  void UpdateGammaParams(ForestDataset& dataset, Eigen::VectorXd& outcome, 
                         double alpha_gamma, double beta_gamma, 
                         double gamma_0, std::mt19937& gen);

  /*!
   * \brief Update cumulative exponential sums (seg)
   * 
   * \param dataset Forest dataset containing training data (covariates) and auxiliary data needed for sampling
   */
  void UpdateCumulativeExpSums(ForestDataset& dataset);

 private:
  GammaSampler gamma_sampler_;
};

} // namespace StochTree

#endif // STOCHTREE_ORDINAL_SAMPLER_H_
