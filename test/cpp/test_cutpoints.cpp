#include <gtest/gtest.h>
#include <testutils.h>
#include <stochtree/cutpoint_candidates.h>
#include <stochtree/log.h>
#include <stochtree/partition_tracker.h>
#include <iostream>
#include <memory>
#include <vector>

TEST(CutpointGrid, NumericFeaturesGrid) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct datasets
  using data_size_t = StochTree::data_size_t;
  data_size_t n = test_dataset.n;
  int p = test_dataset.x_cols;
  StochTree::ForestDataset dataset = StochTree::ForestDataset();
  dataset.AddCovariates(test_dataset.covariates.data(), n, test_dataset.x_cols, test_dataset.row_major);
  dataset.AddBasis(test_dataset.omega.data(), test_dataset.n, test_dataset.omega_cols, test_dataset.row_major);
  StochTree::ColumnVector residual = StochTree::ColumnVector(test_dataset.outcome.data(), n);

  // Construct a container of presorted feature indices
  std::unique_ptr<StochTree::FeaturePresortRootContainer> presort_container = std::make_unique<StochTree::FeaturePresortRootContainer>(dataset.GetCovariates(), feature_types);

  // Construct a NodeSampleTracker
  std::unique_ptr<StochTree::SortedNodeSampleTracker> sorted_node_sample_tracker = std::make_unique<StochTree::SortedNodeSampleTracker>(presort_container.get(), dataset.GetCovariates(), feature_types);

  // Check that indices are correctly sorted for feature 0 in the root node (i.e. entire dataset)
  ASSERT_EQ(sorted_node_sample_tracker->NodeBegin(0, 0), 0);
  ASSERT_EQ(sorted_node_sample_tracker->NodeEnd(0, 0), n);
  std::vector<data_size_t> expected_result{2, 8, 9, 4, 1, 6, 3, 7, 0, 5};
  ASSERT_EQ(sorted_node_sample_tracker->NodeIndices(0, 0), expected_result);

  // Check that indices are correctly sorted for feature 1 in the root node (i.e. entire dataset)
  ASSERT_EQ(sorted_node_sample_tracker->NodeBegin(0, 1), 0);
  ASSERT_EQ(sorted_node_sample_tracker->NodeEnd(0, 1), n);
  expected_result = {6, 2, 1, 8, 3, 9, 0, 7, 4, 5};
  ASSERT_EQ(sorted_node_sample_tracker->NodeIndices(0, 1), expected_result);

  // Enumerate cutpoint strides for each feature
  int cutpoint_grid_size = 5;
  StochTree::CutpointGridContainer cutpoint_grid_container = StochTree::CutpointGridContainer(dataset.GetCovariates(), residual.GetData(), cutpoint_grid_size);
  for (int j = 0; j < test_dataset.x_cols; j++) {
    cutpoint_grid_container.CalculateStrides(dataset.GetCovariates(), residual.GetData(), sorted_node_sample_tracker.get(), 0, 0, n, j, feature_types);
  }

  // Check cutpoint strides for feature 0
  double kDelta = 0.0001;
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(0, 0), 0);
  ASSERT_EQ(cutpoint_grid_container.BinLength(0, 0), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(0, 0), 0.3158837, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(1, 0), 2);
  ASSERT_EQ(cutpoint_grid_container.BinLength(1, 0), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(1, 0), 0.6181778, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(2, 0), 4);
  ASSERT_EQ(cutpoint_grid_container.BinLength(2, 0), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(2, 0), 0.7192248, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(3, 0), 6);
  ASSERT_EQ(cutpoint_grid_container.BinLength(3, 0), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(3, 0), 0.7474223, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(4, 0), 8);
  ASSERT_EQ(cutpoint_grid_container.BinLength(4, 0), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(4, 0), 0.8586578, kDelta);

  // Check cutpoint strides for feature 1
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(0, 1), 0);
  ASSERT_EQ(cutpoint_grid_container.BinLength(0, 1), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(0, 1), 0.1246148, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(1, 1), 2);
  ASSERT_EQ(cutpoint_grid_container.BinLength(1, 1), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(1, 1), 0.3925355, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(2, 1), 4);
  ASSERT_EQ(cutpoint_grid_container.BinLength(2, 1), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(2, 1), 0.5586495, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(3, 1), 6);
  ASSERT_EQ(cutpoint_grid_container.BinLength(3, 1), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(3, 1), 0.8717203, kDelta);
  ASSERT_EQ(cutpoint_grid_container.BinStartIndex(4, 1), 8);
  ASSERT_EQ(cutpoint_grid_container.BinLength(4, 1), 2);
  ASSERT_NEAR(cutpoint_grid_container.CutpointValue(4, 1), 0.9271676, kDelta);
}

TEST(CutpointGrid, NumericFeaturesTiesAtBinBoundaries) {
  using data_size_t = StochTree::data_size_t;
  std::vector<StochTree::FeatureType> feature_types{StochTree::FeatureType::kNumeric};

  // Case 1: duplicated pairs with odd step_size (n = 12, grid = 4 -> step_size = 3)
  std::vector<double> cov_pairs{1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6};
  std::vector<double> resid_pairs(12, 0.0);
  StochTree::ForestDataset dataset_pairs;
  dataset_pairs.AddCovariates(cov_pairs.data(), 12, 1, true);
  StochTree::ColumnVector residual_pairs(resid_pairs.data(), 12);
  StochTree::FeaturePresortRootContainer presort_pairs(dataset_pairs.GetCovariates(), feature_types);
  StochTree::SortedNodeSampleTracker tracker_pairs(&presort_pairs, dataset_pairs.GetCovariates(), feature_types);

  StochTree::CutpointGridContainer grid_pairs(dataset_pairs.GetCovariates(), residual_pairs.GetData(), 4);
  grid_pairs.CalculateStrides(dataset_pairs.GetCovariates(), residual_pairs.GetData(), &tracker_pairs, 0, 0, 12, 0, feature_types);

  ASSERT_EQ(grid_pairs.NumCutpoints(0), 3);
  EXPECT_EQ(grid_pairs.BinStartIndex(0, 0), 0);
  EXPECT_EQ(grid_pairs.BinLength(0, 0), 4);
  EXPECT_DOUBLE_EQ(grid_pairs.CutpointValue(0, 0), 2.0);
  EXPECT_EQ(grid_pairs.BinStartIndex(1, 0), 4);
  EXPECT_EQ(grid_pairs.BinLength(1, 0), 4);
  EXPECT_DOUBLE_EQ(grid_pairs.CutpointValue(1, 0), 4.0);
  EXPECT_EQ(grid_pairs.BinStartIndex(2, 0), 8);
  EXPECT_EQ(grid_pairs.BinLength(2, 0), 4);
  EXPECT_DOUBLE_EQ(grid_pairs.CutpointValue(2, 0), 6.0);

  // Case 2: 10 integer values each repeated 5 times (n = 50, grid = 20 -> step_size = 2)
  std::vector<double> cov_ints(50);
  std::vector<double> resid_ints(50, 0.0);
  for (int k = 0; k < 10; k++) {
    for (int r = 0; r < 5; r++) {
      cov_ints[5 * k + r] = static_cast<double>(k);
    }
  }
  StochTree::ForestDataset dataset_ints;
  dataset_ints.AddCovariates(cov_ints.data(), 50, 1, true);
  StochTree::ColumnVector residual_ints(resid_ints.data(), 50);
  StochTree::FeaturePresortRootContainer presort_ints(dataset_ints.GetCovariates(), feature_types);
  StochTree::SortedNodeSampleTracker tracker_ints(&presort_ints, dataset_ints.GetCovariates(), feature_types);

  StochTree::CutpointGridContainer grid_ints(dataset_ints.GetCovariates(), residual_ints.GetData(), 20);
  grid_ints.CalculateStrides(dataset_ints.GetCovariates(), residual_ints.GetData(), &tracker_ints, 0, 0, 50, 0, feature_types);

  ASSERT_EQ(grid_ints.NumCutpoints(0), 10);
  for (int k = 0; k < 10; k++) {
    EXPECT_EQ(grid_ints.BinStartIndex(k, 0), 5 * k);
    EXPECT_EQ(grid_ints.BinLength(k, 0), 5);
    EXPECT_DOUBLE_EQ(grid_ints.CutpointValue(k, 0), static_cast<double>(k));
  }
}

TEST(CutpointGrid, OrderedCategoricalNonIntegerAndNegativeValues) {
  std::vector<StochTree::FeatureType> feature_types{
      StochTree::FeatureType::kOrderedCategorical,
      StochTree::FeatureType::kOrderedCategorical,
      StochTree::FeatureType::kOrderedCategorical};

  // Row-major 6 x 3 matrix:
  // col 0: {-0.5, 0.5} (centered dummy sharing truncated int 0)
  // col 1: {0.2, 0.7}  (fractional values sharing integer part 0)
  // col 2: {-2.5, -1.5} (negative values < -1.0)
  std::vector<double> cov{
      -0.5, 0.2, -2.5,
      -0.5, 0.2, -2.5,
      -0.5, 0.2, -2.5,
       0.5, 0.7, -1.5,
       0.5, 0.7, -1.5,
       0.5, 0.7, -1.5};
  std::vector<double> resid(6, 0.0);
  StochTree::ForestDataset dataset;
  dataset.AddCovariates(cov.data(), 6, 3, true);
  StochTree::ColumnVector residual(resid.data(), 6);
  StochTree::FeaturePresortRootContainer presort(dataset.GetCovariates(), feature_types);
  StochTree::SortedNodeSampleTracker tracker(&presort, dataset.GetCovariates(), feature_types);

  StochTree::CutpointGridContainer grid(dataset.GetCovariates(), residual.GetData(), 10);
  for (int j = 0; j < 3; j++) {
    grid.CalculateStrides(dataset.GetCovariates(), residual.GetData(), &tracker, 0, 0, 6, j, feature_types);
  }

  ASSERT_EQ(grid.NumCutpoints(0), 2);
  EXPECT_EQ(grid.BinLength(0, 0), 3);
  EXPECT_EQ(grid.BinLength(1, 0), 3);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(0, 0), -0.5);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(1, 0), 0.5);

  ASSERT_EQ(grid.NumCutpoints(1), 2);
  EXPECT_EQ(grid.BinLength(0, 1), 3);
  EXPECT_EQ(grid.BinLength(1, 1), 3);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(0, 1), 0.2);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(1, 1), 0.7);

  ASSERT_EQ(grid.NumCutpoints(2), 2);
  EXPECT_EQ(grid.BinLength(0, 2), 3);
  EXPECT_EQ(grid.BinLength(1, 2), 3);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(0, 2), -2.5);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(1, 2), -1.5);

  // Single-category and single-observation sub-slices preserve exact double values
  grid.CalculateStrides(dataset.GetCovariates(), residual.GetData(), &tracker, 0, 0, 3, 2, feature_types);
  ASSERT_EQ(grid.NumCutpoints(2), 1);
  EXPECT_EQ(grid.BinLength(0, 2), 3);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(0, 2), -2.5);

  grid.CalculateStrides(dataset.GetCovariates(), residual.GetData(), &tracker, 0, 0, 1, 0, feature_types);
  ASSERT_EQ(grid.NumCutpoints(0), 1);
  EXPECT_EQ(grid.BinLength(0, 0), 1);
  EXPECT_DOUBLE_EQ(grid.CutpointValue(0, 0), -0.5);
}
