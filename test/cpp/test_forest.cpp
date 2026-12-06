/*!
 * Derived from xgboost tree unit test code:
 * https://github.com/dmlc/xgboost/blob/master/tests/cpp/tree/test_tree_model.cc
 */
#include <gtest/gtest.h>
#include <testutils.h>
#include <stochtree/container.h>
#include <stochtree/data.h>
#include <stochtree/ensemble.h>
#include <stochtree/leaf_model.h>
#include <stochtree/log.h>
#include <stochtree/ordinal_sampler.h>
#include <stochtree/partition_tracker.h>
#include <stochtree/tree.h>
#include <stochtree/tree_sampler.h>
#include <stochtree/variance_model.h>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>

TEST(Forest, UnivariateForestConstruction) {
  int num_trees = 2;
  int output_dimension = 1;
  bool is_leaf_constant = true;
  StochTree::TreeEnsemble forest(num_trees, output_dimension, is_leaf_constant);
  StochTree::Tree* tree_1_ptr = forest.GetTree(0);
  StochTree::Tree* tree_2_ptr = forest.GetTree(1);
  ASSERT_EQ(tree_1_ptr->LeafValue(0), 0.);
  tree_1_ptr->ExpandNode(0, 0, 0., 0., 0.);
  ASSERT_EQ(tree_1_ptr->NumNodes(), 3);
  ASSERT_EQ(tree_1_ptr->NodeType(0), StochTree::TreeNodeType::kNumericalSplitNode);
  tree_1_ptr->CollapseToLeaf(0, 0.);
  ASSERT_EQ(tree_1_ptr->NumValidNodes(), 1);
  tree_1_ptr->ExpandNode(0, 0, 0., 0., 0.);
  ASSERT_EQ(tree_1_ptr->NumValidNodes(), 3);
  ASSERT_EQ(tree_1_ptr->NodeType(0), StochTree::TreeNodeType::kNumericalSplitNode);
  ASSERT_EQ(tree_1_ptr->NumLeaves(), 2);
  ASSERT_FALSE(tree_1_ptr->IsLeaf(0));
  ASSERT_TRUE(tree_1_ptr->IsLeaf(1));
  ASSERT_TRUE(tree_1_ptr->IsLeaf(2));
}

TEST(Forest, UnivariateForestMerge) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct datasets
  int n = test_dataset.n;
  StochTree::ForestDataset dataset = StochTree::ForestDataset();
  dataset.AddCovariates(test_dataset.covariates.data(), n, test_dataset.x_cols, test_dataset.row_major);
  dataset.AddBasis(test_dataset.omega.data(), test_dataset.n, test_dataset.omega_cols, test_dataset.row_major);
  StochTree::ColumnVector residual = StochTree::ColumnVector(test_dataset.outcome.data(), n);
  
  // Create a small ensemble
  int output_dim = 1;
  int num_trees = 2;
  bool is_leaf_constant = true;
  StochTree::TreeEnsemble ensemble1(num_trees, output_dim, is_leaf_constant);
  
  // Create another small ensemble
  StochTree::TreeEnsemble ensemble2(num_trees, output_dim, is_leaf_constant);

  // Simple split rules on both trees of forest 1
  auto* tree = ensemble1.GetTree(0);
  StochTree::TreeSplit tree_split = StochTree::TreeSplit(0.5);
  tree->ExpandNode(0, 0, tree_split, -5., 5.);
  tree = ensemble1.GetTree(1);
  tree->ExpandNode(0, 1, tree_split, -2.5, 2.5);

  // Run predict on the supplied covariates and check the result for the first forest
  std::vector<double> result(n*output_dim);
  std::vector<double> expected_pred = {7.5,2.5,-7.5,7.5,7.5,7.5,2.5,7.5,-7.5,-2.5};
  ensemble1.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }

  // Simple split rules on both trees of forest 2
  tree = ensemble2.GetTree(0);
  tree_split = StochTree::TreeSplit(0.6);
  tree->ExpandNode(0, 1, tree_split, -1., 1.);
  tree = ensemble2.GetTree(1);
  tree_split = StochTree::TreeSplit(0.5);
  tree->ExpandNode(0, 2, tree_split, -0.5, 0.5);

  // Run predict on the supplied covariates and check the result for the second forest
  result = std::vector<double>(n*output_dim);
  expected_pred = std::vector<double>{1.5,-1.5,-0.5,-0.5,1.5,1.5,-1.5,1.5,-0.5,-1.5};
  ensemble2.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }

  // Merge the second forest into the first
  ensemble1.MergeForest(ensemble2);
  result = std::vector<double>(n*output_dim);
  expected_pred = std::vector<double>{9,1,-8,7,9,9,1,9,-8,-4};
  ensemble1.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }
}

TEST(Forest, UnivariateForestAdd) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct datasets
  int n = test_dataset.n;
  StochTree::ForestDataset dataset = StochTree::ForestDataset();
  dataset.AddCovariates(test_dataset.covariates.data(), n, test_dataset.x_cols, test_dataset.row_major);
  dataset.AddBasis(test_dataset.omega.data(), test_dataset.n, test_dataset.omega_cols, test_dataset.row_major);
  StochTree::ColumnVector residual = StochTree::ColumnVector(test_dataset.outcome.data(), n);
  
  // Create a small ensemble
  int output_dim = 1;
  int num_trees = 2;
  bool is_leaf_constant = true;
  StochTree::TreeEnsemble ensemble1(num_trees, output_dim, is_leaf_constant);
  
  // Create another small ensemble
  StochTree::TreeEnsemble ensemble2(num_trees, output_dim, is_leaf_constant);

  // Simple split rules on both trees of forest 1
  auto* tree = ensemble1.GetTree(0);
  StochTree::TreeSplit tree_split = StochTree::TreeSplit(0.5);
  tree->ExpandNode(0, 0, tree_split, -5., 5.);
  tree = ensemble1.GetTree(1);
  tree->ExpandNode(0, 1, tree_split, -2.5, 2.5);

  // Run predict on the supplied covariates and check the result for the first forest
  std::vector<double> result(n*output_dim);
  std::vector<double> expected_pred = {7.5,2.5,-7.5,7.5,7.5,7.5,2.5,7.5,-7.5,-2.5};
  ensemble1.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }

  // Add 1 to every leaf of the first forest
  ensemble1.AddValueToLeaves(1.0);

  // Run predict on the supplied covariates and check the result for the first forest
  result = std::vector<double>(n*output_dim);
  expected_pred = std::vector<double>{9.5,4.5,-5.5,9.5,9.5,9.5,4.5,9.5,-5.5,-0.5};
  ensemble1.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }

  // Simple split rules on both trees of forest 2
  tree = ensemble2.GetTree(0);
  tree_split = StochTree::TreeSplit(0.6);
  tree->ExpandNode(0, 1, tree_split, -1., 1.);
  tree = ensemble2.GetTree(1);
  tree_split = StochTree::TreeSplit(0.5);
  tree->ExpandNode(0, 2, tree_split, -0.5, 0.5);

  // Run predict on the supplied covariates and check the result for the second forest
  result = std::vector<double>(n*output_dim);
  expected_pred = std::vector<double>{1.5,-1.5,-0.5,-0.5,1.5,1.5,-1.5,1.5,-0.5,-1.5};
  ensemble2.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }

  // Subtract 1 from every leaf of the first forest
  ensemble2.AddValueToLeaves(-1.0);

  // Run predict on the supplied covariates and check the result for the first forest
  result = std::vector<double>(n*output_dim);
  expected_pred = std::vector<double>{-0.5,-3.5,-2.5,-2.5,-0.5,-0.5,-3.5,-0.5,-2.5,-3.5};
  ensemble2.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }

  // Merge the second forest into the first
  ensemble1.MergeForest(ensemble2);
  result = std::vector<double>(n*output_dim);
  expected_pred = std::vector<double>{9,1,-8,7,9,9,1,9,-8,-4};
  ensemble1.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }

  // Merge the second forest into the first
  ensemble1.MultiplyLeavesByValue(2.0);
  result = std::vector<double>(n*output_dim);
  expected_pred = std::vector<double>{18,2,-16,14,18,18,2,18,-16,-8};
  ensemble1.PredictInplace(dataset.GetCovariates(), result, 0);
  for (int i = 0; i < n; i++) {
    ASSERT_NEAR(expected_pred[i], result[i], 0.01);
  }
}

TEST(Forest, UpdateResidualEntireForest) {
  int n = 5;
  int p = 1;
  int num_trees = 3;
  std::vector<double> covariates = {0., 1., 2., 3., 4.};
  std::vector<double> outcome(n, 0.);
  std::vector<StochTree::FeatureType> feature_types(p, StochTree::FeatureType::kNumeric);

  StochTree::ForestDataset dataset;
  dataset.AddCovariates(covariates.data(), n, p, true);
  StochTree::ColumnVector residual(outcome.data(), n);
  StochTree::ForestTracker tracker(dataset.GetCovariates(), feature_types, num_trees, n);

  StochTree::TreeEnsemble ensemble(num_trees, 1, true);
  ensemble.SetLeafValue(1.0);  // 3 trees * 1.0 = 3.0 per observation

  StochTree::UpdateResidualEntireForest(tracker, dataset, residual, &ensemble, false, std::minus<double>());
  for (int i = 0; i < n; i++) {
    ASSERT_DOUBLE_EQ(residual.GetElement(i), -3.0);
    ASSERT_DOUBLE_EQ(tracker.GetSamplePrediction(i), 3.0);
    for (int j = 0; j < num_trees; j++) {
      ASSERT_DOUBLE_EQ(tracker.GetTreeSamplePrediction(i, j), 1.0);
    }
  }

  StochTree::UpdateResidualEntireForest(tracker, dataset, residual, &ensemble, false, std::plus<double>());
  for (int i = 0; i < n; i++) {
    ASSERT_DOUBLE_EQ(residual.GetElement(i), 0.0);
    ASSERT_DOUBLE_EQ(tracker.GetSamplePrediction(i), 3.0);
  }
}

TEST(Forest, LeafVarianceConditional) {
  int num_trees = 3;
  StochTree::TreeEnsemble ensemble(num_trees, 1, true);
  ensemble.SetLeafValue(2.0);  // L = 3 leaves, sum of squared leaves S = 3 * 4.0 = 12.0

  StochTree::LeafNodeHomoskedasticVarianceModel model;
  const double a = 3.0;
  const double b = 1.5;
  const double expected_shape = a + 0.5 * num_trees;  // 4.5
  const double expected_scale = b + 0.5 * 12.0;       // 7.5

  EXPECT_DOUBLE_EQ(model.PosteriorShape(&ensemble, a, b), expected_shape);
  EXPECT_DOUBLE_EQ(model.PosteriorScale(&ensemble, a, b), expected_scale);

  // Check zero leaf values leave prior parameters unhalved
  StochTree::TreeEnsemble zero_ensemble(num_trees, 1, true);
  zero_ensemble.SetLeafValue(0.0);
  EXPECT_DOUBLE_EQ(model.PosteriorShape(&zero_ensemble, a, b), a + 0.5 * num_trees);
  EXPECT_DOUBLE_EQ(model.PosteriorScale(&zero_ensemble, a, b), b);

  // Deterministic draw-by-draw equivalence against InverseGammaSampler(a + L/2, b + S/2)
  StochTree::InverseGammaSampler ig_sampler;
  std::mt19937 gen_model(20261129);
  std::mt19937 gen_direct(20261129);
  for (int i = 0; i < 10; i++) {
    double tau_model = model.SampleVarianceParameter(&ensemble, a, b, gen_model);
    double tau_direct = ig_sampler.Sample(expected_shape, expected_scale, gen_direct);
    EXPECT_DOUBLE_EQ(tau_model, tau_direct);
  }
}

TEST(Forest, VarianceWeightsAndZeroPrecision) {
  const double inf = std::numeric_limits<double>::infinity();
  int n = 3;
  int p = 1;
  std::vector<double> covariates = {0.1, 0.5, 0.9};
  std::vector<double> outcome = {2.0, 10.0, 999.0};
  // Precision weights w = [4.0, 0.5, 0.0] -> variance multipliers v = [0.25, 2.0, +inf]
  std::vector<double> var_weights = {0.25, 2.0, inf};
  std::vector<StochTree::FeatureType> feature_types(p, StochTree::FeatureType::kNumeric);

  StochTree::ForestDataset dataset;
  dataset.AddCovariates(covariates.data(), n, p, true);
  dataset.AddVarianceWeights(var_weights.data(), n);
  StochTree::ColumnVector residual(outcome.data(), n);
  StochTree::ForestTracker tracker(dataset.GetCovariates(), feature_types, 1, n);

  StochTree::GaussianConstantSuffStat stat;
  for (int i = 0; i < n; i++) {
    stat.IncrementSuffStat(dataset, residual.GetData(), tracker, i, 0);
  }
  EXPECT_EQ(stat.n, 3);
  EXPECT_DOUBLE_EQ(stat.sum_w, 4.5);
  EXPECT_DOUBLE_EQ(stat.sum_yw, 4.0 * 2.0 + 0.5 * 10.0);

  StochTree::GlobalHomoskedasticVarianceModel global_var;
  // Only 2 observations have finite variance weights (positive precision)
  EXPECT_DOUBLE_EQ(global_var.PosteriorShape(residual.GetData(), dataset.GetVarWeights(), 1.5, 2.0), 1.5 + 0.5 * 2.0);
  // Weighted sum of squares: 4.0 * 4.0 + 0.5 * 100.0 = 66.0
  EXPECT_DOUBLE_EQ(global_var.PosteriorScale(residual.GetData(), dataset.GetVarWeights(), 1.5, 2.0), 2.0 + 0.5 * 66.0);
}

TEST(Forest, CloglogTruncatedExponentialHelpers) {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double dbl_min = std::numeric_limits<double>::min();

  // Zero/near-zero rate Taylor branch and u = 0 positive floor
  double d_u0_r0 = StochTree::sample_truncated_exponential_high(0.0, 0.0, 1.0);
  EXPECT_DOUBLE_EQ(d_u0_r0, dbl_min);

  double d_mid_r0 = StochTree::sample_truncated_exponential_high(0.5, 0.0, 1.0);
  EXPECT_NEAR(d_mid_r0, 0.5, 1e-15);

  double r_tiny = 1e-12;
  double d_mid_rtiny = StochTree::sample_truncated_exponential_high(0.5, r_tiny, 1.0);
  EXPECT_NEAR(d_mid_rtiny, 0.5 * (1.0 - 0.5 * r_tiny * 0.5), 1e-15);

  double d_u0_r1 = StochTree::sample_truncated_exponential_high(0.0, 1.0, 1.0);
  EXPECT_DOUBLE_EQ(d_u0_r1, dbl_min);

  // Infinite rate and finite-input product overflow (rate * high = +inf)
  double d_rinf = StochTree::sample_truncated_exponential_high(0.5, inf, 1.0);
  EXPECT_DOUBLE_EQ(d_rinf, dbl_min);

  double d_large_finite = StochTree::sample_truncated_exponential_high(0.5, 1e300, 100.0);
  EXPECT_NEAR(d_large_finite, std::log(2.0) * 1e-300, 1e-312);

  double d_prod_inf = StochTree::sample_truncated_exponential_high(0.5, 1e300, 1e10);
  EXPECT_NEAR(d_prod_inf, std::log(2.0) * 1e-300, 1e-312);

  double d_u1_prod_inf = StochTree::sample_truncated_exponential_high(1.0, 1e300, 1e10);
  EXPECT_DOUBLE_EQ(d_u1_prod_inf, 1e10);

  // Subnormal upper bound (high < DBL_MIN)
  double sub_high = 1e-310;
  double d_sub = StochTree::sample_truncated_exponential_high(0.5, 0.0, sub_high);
  EXPECT_GT(d_sub, 0.0);
  EXPECT_LE(d_sub, sub_high);
  EXPECT_NEAR(d_sub, 0.5 * sub_high, 1e-12 * sub_high);

  // Memoryless two-sided and lower-truncated helpers when rate * low >> 709
  double d_low_high = StochTree::sample_truncated_exponential_low_high(0.5, 1000.0, 1.0, 2.0);
  EXPECT_GT(d_low_high, 1.0);
  EXPECT_LE(d_low_high, 2.0);
  EXPECT_NEAR(d_low_high, 1.0 + std::log(2.0) / 1000.0, 1e-12);

  double d_low = StochTree::sample_truncated_exponential_low(0.5, 1000.0, 1.0);
  EXPECT_NEAR(d_low, 1.0 + std::log(2.0) / 1000.0, 1e-12);

  // NaN propagation across all arguments (never hitting CHECK_GT with NaN)
  EXPECT_TRUE(std::isnan(StochTree::sample_truncated_exponential_high(qnan, 1.0, 1.0)));
  EXPECT_TRUE(std::isnan(StochTree::sample_truncated_exponential_high(0.5, qnan, 1.0)));
  EXPECT_TRUE(std::isnan(StochTree::sample_truncated_exponential_high(0.5, 1.0, qnan)));
  EXPECT_TRUE(std::isnan(StochTree::sample_truncated_exponential_low_high(qnan, 1.0, 0.0, 1.0)));
  EXPECT_TRUE(std::isnan(StochTree::sample_truncated_exponential_low_high(0.5, qnan, 0.0, 1.0)));
  EXPECT_TRUE(std::isnan(StochTree::sample_truncated_exponential_low_high(0.5, 1.0, qnan, 1.0)));
  EXPECT_TRUE(std::isnan(StochTree::sample_truncated_exponential_low_high(0.5, 1.0, 0.0, qnan)));
}

TEST(Forest, UpdateCLogLogModelTreeSyncsFullPrediction) {
  int n = 4;
  int p = 1;
  int num_trees = 2;
  std::vector<double> covariates = {0.1, 0.3, 0.7, 0.9};
  std::vector<double> labels = {0.0, 1.0, 0.0, 1.0};
  std::vector<StochTree::FeatureType> feature_types(p, StochTree::FeatureType::kNumeric);

  StochTree::ForestDataset dataset;
  dataset.AddCovariates(covariates.data(), n, p, true);
  dataset.AddAuxiliaryDimension(n);  // slot 0: Z
  dataset.AddAuxiliaryDimension(n);  // slot 1: lambda / lambda_{-t}
  StochTree::ColumnVector residual(labels.data(), n);

  StochTree::TreeEnsemble ensemble(num_trees, 1, true);
  StochTree::TreeSplit split(0.5);
  ensemble.GetTree(0)->ExpandNode(0, 0, split, -0.4, 0.6);
  ensemble.GetTree(1)->ExpandNode(0, 0, split, 0.25, -0.15);

  StochTree::ForestTracker tracker(dataset.GetCovariates(), feature_types, num_trees, n);
  tracker.UpdateSampleTrackers(ensemble, dataset);

  // Pre-tree adjustment (tree_new = false) writes partial sum excluding tree 0
  StochTree::UpdateCLogLogModelTree(tracker, dataset, residual, ensemble.GetTree(0), 0, false, false);
  std::vector<double> expected_minus = {0.25, 0.25, -0.15, -0.15};
  for (int i = 0; i < n; i++) {
    EXPECT_DOUBLE_EQ(dataset.GetAuxiliaryDataValue(1, i), expected_minus[i]);
  }

  // Update tree 0 leaves in place and verify post-tree adjustment (tree_new = true) writes full prediction
  ensemble.GetTree(0)->SetLeaf(1, -1.0);
  ensemble.GetTree(0)->SetLeaf(2, 1.2);
  StochTree::UpdateCLogLogModelTree(tracker, dataset, residual, ensemble.GetTree(0), 0, false, true);
  std::vector<double> expected_full = {-0.75, -0.75, 1.05, 1.05};
  for (int i = 0; i < n; i++) {
    EXPECT_DOUBLE_EQ(tracker.GetSamplePrediction(i), expected_full[i]);
    EXPECT_DOUBLE_EQ(dataset.GetAuxiliaryDataValue(1, i), expected_full[i]);
  }
}

TEST(Forest, CloglogClassLabelValidationAndOverflowSplitGuard) {
  int n = 6;
  int p = 1;
  int K = 3;
  std::vector<double> covariates = {0.1, 0.2, 0.3, 0.7, 0.8, 0.9};
  std::vector<double> valid_labels = {0.0, 0.0, 0.0, 1.0, 1.0, 2.0};
  std::vector<StochTree::FeatureType> feature_types(p, StochTree::FeatureType::kNumeric);

  StochTree::ForestDataset dataset;
  dataset.AddCovariates(covariates.data(), n, p, true);
  dataset.AddAuxiliaryDimension(n);      // slot 0: Z
  dataset.AddAuxiliaryDimension(n);      // slot 1: lambda
  dataset.AddAuxiliaryDimension(K - 1);  // slot 2: gamma
  dataset.AddAuxiliaryDimension(K);      // slot 3: seg
  for (int i = 0; i < n; i++) {
    dataset.SetAuxiliaryDataValue(0, i, 0.5);
    dataset.SetAuxiliaryDataValue(1, i, 0.0);
  }
  dataset.SetAuxiliaryDataValue(2, 0, 0.0);
  dataset.SetAuxiliaryDataValue(2, 1, 0.2);

  StochTree::OrdinalSampler ordinal_sampler;
  ordinal_sampler.UpdateCumulativeExpSums(dataset);

  StochTree::ForestTracker tracker_1(dataset.GetCovariates(), feature_types, 1, n);
  std::mt19937 gen(42);

  // Invalid class labels: negative, >= K, fractional negative/positive, and NaN
  std::vector<double> bad_values = {
      -1.0, static_cast<double>(K), -0.5, 1.5, std::numeric_limits<double>::quiet_NaN()
  };
  for (double bad_y : bad_values) {
    std::vector<double> bad_labels = valid_labels;
    bad_labels[0] = bad_y;
    StochTree::ColumnVector bad_outcome(bad_labels.data(), n);
    EXPECT_THROW(
        ordinal_sampler.UpdateLatentVariables(dataset, bad_outcome.GetData(), gen),
        std::runtime_error
    );
    EXPECT_THROW(
        ordinal_sampler.UpdateGammaParams(dataset, bad_outcome.GetData(), 2.0, 2.0, 0.0, gen),
        std::runtime_error
    );
    StochTree::CloglogOrdinalSuffStat suff_stat;
    EXPECT_THROW(
        suff_stat.IncrementSuffStat(dataset, bad_outcome.GetData(), tracker_1, 0, 0),
        std::runtime_error
    );
  }

  // 2-tree GFRSampleOneIter overflow guard: Tree 1 = 800.0 forces lambda_minus = 800.0 on Tree 0
  StochTree::ColumnVector valid_outcome(valid_labels.data(), n);
  StochTree::TreeEnsemble ensemble(2, 1, true);
  ensemble.GetTree(0)->SetLeaf(0, 0.0);
  ensemble.GetTree(1)->SetLeaf(0, 800.0);
  StochTree::ForestTracker tracker(dataset.GetCovariates(), feature_types, 2, n);
  tracker.UpdateSampleTrackers(ensemble, dataset);
  StochTree::ForestContainer forests(2, 1, true);
  StochTree::CloglogOrdinalLeafModel leaf_model(2.0, 2.0);
  StochTree::TreePrior tree_prior(0.95, 2.0, 1, -1);
  std::vector<double> variable_weights = {1.0};
  std::vector<int> sweep_update_indices = {0};

  StochTree::GFRSampleOneIter<StochTree::CloglogOrdinalLeafModel, StochTree::CloglogOrdinalSuffStat>(
      ensemble, tracker, forests, leaf_model, dataset, valid_outcome, tree_prior, gen,
      variable_weights, sweep_update_indices, 1.0, feature_types, 100, false, true, false, 1, 1
  );

  EXPECT_EQ(ensemble.GetTree(0)->NumLeaves(), 1);
  EXPECT_TRUE(std::isfinite(ensemble.GetTree(0)->LeafValue(0)));
  for (int i = 0; i < n; i++) {
    EXPECT_TRUE(std::isfinite(tracker.GetSamplePrediction(i)));
    EXPECT_TRUE(std::isfinite(dataset.GetAuxiliaryDataValue(1, i)));
    EXPECT_DOUBLE_EQ(dataset.GetAuxiliaryDataValue(1, i), tracker.GetSamplePrediction(i));
  }
}

TEST(Forest, EvaluateProposedSplitIncludesAllObservationsAcrossThreadCounts) {
  // n = 305 satisfies chunk_size >= 100 for num_threads = 2 (remainder 1) and num_threads = 3 (remainder 2)
  int n = 305;
  int p = 1;
  std::vector<double> covariates(n, 0.0);
  std::vector<double> residuals(n, 0.0);
  // Put distinct feature values and large residuals in the last two rows (indices 303 and 304)
  covariates[n - 2] = 1.0;
  covariates[n - 1] = 1.0;
  residuals[n - 2] = 25.0;
  residuals[n - 1] = 25.0;

  StochTree::ForestDataset dataset;
  dataset.AddCovariates(covariates.data(), n, p, true);
  StochTree::ColumnVector residual(residuals.data(), n);
  std::vector<StochTree::FeatureType> feature_types(p, StochTree::FeatureType::kNumeric);
  StochTree::ForestTracker tracker(dataset.GetCovariates(), feature_types, 1, n);
  StochTree::GaussianConstantLeafModel leaf_model(1.0);
  StochTree::TreeSplit split(0.5);

  auto eval_single = StochTree::EvaluateProposedSplit<
      StochTree::GaussianConstantLeafModel,
      StochTree::GaussianConstantSuffStat>(
      dataset, tracker, residual, leaf_model, split, 0, 0, 0, 1.0, 1
  );
  EXPECT_EQ(std::get<2>(eval_single), n - 2);
  EXPECT_EQ(std::get<3>(eval_single), 2);

  for (int num_threads : {2, 3, 4}) {
    auto eval_mt = StochTree::EvaluateProposedSplit<
        StochTree::GaussianConstantLeafModel,
        StochTree::GaussianConstantSuffStat>(
        dataset, tracker, residual, leaf_model, split, 0, 0, 0, 1.0, num_threads
    );
    EXPECT_EQ(std::get<2>(eval_mt), n - 2);
    EXPECT_EQ(std::get<3>(eval_mt), 2);
    EXPECT_DOUBLE_EQ(std::get<0>(eval_mt), std::get<0>(eval_single));
    EXPECT_DOUBLE_EQ(std::get<1>(eval_mt), std::get<1>(eval_single));
  }
}

TEST(Forest, ContainerBoundsAndTreeCountSync) {
  StochTree::ForestContainer container(3, 1, true, false);
  EXPECT_EQ(container.NumTrees(), 3);
  EXPECT_EQ(container.NumSamples(), 0);

  // Out-of-bounds checks on empty container
  EXPECT_THROW(container.GetEnsemble(0), std::runtime_error);
  EXPECT_THROW(container.GetEnsemble(-1), std::runtime_error);
  EXPECT_THROW(container.DeleteSample(0), std::runtime_error);
  EXPECT_THROW(container.AddToForest(0, 1.0), std::runtime_error);
  EXPECT_THROW(container.MultiplyForest(0, 2.0), std::runtime_error);

  container.AddSamples(2);
  EXPECT_EQ(container.NumSamples(), 2);
  EXPECT_EQ(container.NumTrees(), 3);

  // Out-of-bounds checks on populated container, ensemble, and tree
  EXPECT_THROW(container.GetEnsemble(-1), std::runtime_error);
  EXPECT_THROW(container.GetEnsemble(2), std::runtime_error);
  EXPECT_THROW(container.NumTrees(-1), std::runtime_error);
  EXPECT_THROW(container.NumTrees(2), std::runtime_error);
  EXPECT_THROW(container.DeleteSample(-1), std::runtime_error);
  EXPECT_THROW(container.DeleteSample(2), std::runtime_error);
  EXPECT_THROW(container.MergeForests(0, 0), std::runtime_error);
  EXPECT_THROW(container.MergeForests(0, 2), std::runtime_error);

  StochTree::TreeEnsemble* ens0 = container.GetEnsemble(0);
  EXPECT_THROW(ens0->GetTree(-1), std::runtime_error);
  EXPECT_THROW(ens0->GetTree(3), std::runtime_error);
  EXPECT_THROW(ens0->TreeMaxDepth(3), std::runtime_error);
  EXPECT_THROW(ens0->MergeForest(*ens0), std::runtime_error);

  StochTree::Tree* tree0 = ens0->GetTree(0);
  EXPECT_NO_THROW(tree0->CheckValidNodeId(0));
  EXPECT_THROW(tree0->CheckValidNodeId(-1), std::runtime_error);
  EXPECT_THROW(tree0->CheckValidNodeId(1), std::runtime_error);
  tree0->ExpandNode(0, 0, 0.5, -1.0, 1.0);
  EXPECT_NO_THROW(tree0->CheckValidNodeId(1));
  EXPECT_NO_THROW(tree0->CheckValidNodeId(2));
  tree0->CollapseToLeaf(0, 0.0);
  EXPECT_THROW(tree0->CheckValidNodeId(1), std::runtime_error);
  EXPECT_THROW(tree0->CheckValidNodeId(2), std::runtime_error);

  // Merging forest 1 into forest 0 creates heterogeneous tree counts until sample 1 is deleted
  container.MergeForests(0, 1);
  EXPECT_EQ(container.NumTrees(), -1);
  EXPECT_EQ(container.NumTrees(0), 6);
  EXPECT_EQ(container.NumTrees(1), 3);
  EXPECT_THROW(container.AddSamples(1), std::runtime_error);

  container.DeleteSample(1);
  EXPECT_EQ(container.NumSamples(), 1);
  EXPECT_EQ(container.NumTrees(), 6);
  EXPECT_EQ(container.NumTrees(0), 6);

  // JSON round-trip preserves updated num_trees on freshly constructed placeholder container
  std::string dumped = container.DumpJsonString();
  StochTree::ForestContainer reloaded(0, 0, false, false);
  reloaded.LoadFromJsonString(dumped);
  EXPECT_EQ(reloaded.NumSamples(), 1);
  EXPECT_EQ(reloaded.NumTrees(), 6);
  EXPECT_EQ(reloaded.OutputDimension(), 1);
  EXPECT_TRUE(reloaded.IsLeafConstant());
  EXPECT_FALSE(reloaded.IsExponentiated());
}





