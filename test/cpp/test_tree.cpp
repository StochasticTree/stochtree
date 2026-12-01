/*!
 * Derived from xgboost tree unit test code:
 * https://github.com/dmlc/xgboost/blob/master/tests/cpp/tree/test_tree_model.cc
 */
#include <gtest/gtest.h>
#include <testutils.h>
#include <stochtree/data.h>
#include <stochtree/ensemble.h>
#include <stochtree/log.h>
#include <stochtree/partition_tracker.h>
#include <stochtree/tree.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>

TEST(Tree, UnivariateTreeConstruction) {
  StochTree::Tree tree;
  tree.Init(1);
  ASSERT_EQ(tree.LeafValue(0), 0.);
  tree.ExpandNode(0, 0, 0., 0., 0.);
  ASSERT_EQ(tree.NumNodes(), 3);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kNumericalSplitNode);
  tree.CollapseToLeaf(0, 0.);
  ASSERT_EQ(tree.NumValidNodes(), 1);
  tree.ExpandNode(0, 0, 0., 0., 0.);
  ASSERT_EQ(tree.NumValidNodes(), 3);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kNumericalSplitNode);
  ASSERT_EQ(tree.NumLeaves(), 2);
  ASSERT_FALSE(tree.IsLeaf(0));
  ASSERT_TRUE(tree.IsLeaf(1));
  ASSERT_TRUE(tree.IsLeaf(2));
}

TEST(Tree, UnivariateTreeCopyConstruction) {
  StochTree::Tree tree_1;
  StochTree::Tree tree_2;
  StochTree::TreeSplit split;
  tree_1.Init(1);
  
  // Check max depth
  ASSERT_EQ(tree_1.MaxLeafDepth(), 0);
  
  // Perform two splits
  split = StochTree::TreeSplit(0.5);
  tree_1.ExpandNode(0, 0, split, 0., 0.);
  ASSERT_EQ(tree_1.MaxLeafDepth(), 1);
  split = StochTree::TreeSplit(0.75);
  tree_1.ExpandNode(1, 1, split, 0., 0.);
  ASSERT_EQ(tree_1.MaxLeafDepth(), 2);
  ASSERT_EQ(tree_1.NumValidNodes(), 5);
  ASSERT_EQ(tree_1.NumLeafParents(), 1);
  
  // Check leaves
  std::vector<int32_t> leaves = tree_1.GetLeaves();
  for (int i = 0; i < leaves.size(); i++) {
    ASSERT_TRUE(tree_1.IsLeaf(leaves[i]));
  }
  // Check leaf parents
  std::vector<int32_t> leaf_parents = tree_1.GetLeafParents();
  for (int i = 0; i < leaf_parents.size(); i++) {
    ASSERT_TRUE(tree_1.IsLeafParent(leaf_parents[i]));
  }
  
  // Perform another split
  split = StochTree::TreeSplit(0.6);
  tree_1.ExpandNode(3, 2, split, 0., 0.);
  ASSERT_EQ(tree_1.MaxLeafDepth(), 3);
  ASSERT_EQ(tree_1.NumValidNodes(), 7);
  ASSERT_EQ(tree_1.NumLeaves(), 4);
  ASSERT_EQ(tree_1.NumLeafParents(), 1);
  
  // Check leaves
  leaves = tree_1.GetLeaves();
  for (int i = 0; i < leaves.size(); i++) {
    ASSERT_TRUE(tree_1.IsLeaf(leaves[i]));
  }
  // Check leaf parents
  leaf_parents = tree_1.GetLeafParents();
  for (int i = 0; i < leaf_parents.size(); i++) {
    ASSERT_TRUE(tree_1.IsLeafParent(leaf_parents[i]));
  }

  // Prune node 3 to a leaf
  tree_1.CollapseToLeaf(3, 0.);
  ASSERT_EQ(tree_1.MaxLeafDepth(), 2);
  ASSERT_EQ(tree_1.NumValidNodes(), 5);
  ASSERT_EQ(tree_1.NumLeaves(), 3);
  ASSERT_EQ(tree_1.NumLeafParents(), 1);
  
  // Check leaves
  leaves = tree_1.GetLeaves();
  for (int i = 0; i < leaves.size(); i++) {
    ASSERT_TRUE(tree_1.IsLeaf(leaves[i]));
  }
  // Check leaf parents
  leaf_parents = tree_1.GetLeafParents();
  for (int i = 0; i < leaf_parents.size(); i++) {
    ASSERT_TRUE(tree_1.IsLeafParent(leaf_parents[i]));
  }
}

TEST(Tree, BadInitialization) {
  StochTree::Tree tree;
  EXPECT_THROW(tree.Init(0), std::runtime_error);
  EXPECT_THROW(tree.Init(-1), std::runtime_error);
}

TEST(Tree, UnivariateTreeCategoricalSplitConstruction) {
  StochTree::Tree tree;
  tree.Init(1);
  ASSERT_EQ(tree.LeafValue(0), 0.);
  tree.ExpandNode(0, 0, std::vector<std::uint32_t>{1,4,6}, 0., 0.);
  ASSERT_EQ(tree.NumNodes(), 3);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kCategoricalSplitNode);
  tree.CollapseToLeaf(0, 0.);
  ASSERT_EQ(tree.NumValidNodes(), 1);
  tree.ExpandNode(0, 0, std::vector<std::uint32_t>{2,3,5}, 0., 0.);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kCategoricalSplitNode);
  ASSERT_EQ(tree.NumValidNodes(), 3);
  ASSERT_EQ(tree.NumLeaves(), 2);
  ASSERT_FALSE(tree.IsLeaf(0));
  ASSERT_TRUE(tree.IsLeaf(1));
  ASSERT_TRUE(tree.IsLeaf(2));
}

TEST(Tree, MultivariateTreeConstruction) {
  StochTree::Tree tree;
  int tree_dim = 2;
  std::vector<double> leaf_values(tree_dim, 0.);
  tree.Init(tree_dim);
  EXPECT_THROW(tree.ExpandNode(0, 0, 0., 0., 0.), std::runtime_error);
  ASSERT_EQ(tree.LeafVector(0), leaf_values);
  tree.ExpandNode(0, 0, 0., leaf_values, leaf_values);
  ASSERT_EQ(tree.NumNodes(), 3);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kNumericalSplitNode);
  EXPECT_THROW(tree.CollapseToLeaf(0, 0.);, std::runtime_error);
  tree.CollapseToLeaf(0, leaf_values);
  ASSERT_EQ(tree.NumValidNodes(), 1);
  tree.ExpandNode(0, 0, 0., leaf_values, leaf_values);
  ASSERT_EQ(tree.NumValidNodes(), 3);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kNumericalSplitNode);
  ASSERT_EQ(tree.NumLeaves(), 2);
  ASSERT_FALSE(tree.IsLeaf(0));
  ASSERT_TRUE(tree.IsLeaf(1));
  ASSERT_TRUE(tree.IsLeaf(2));
}

TEST(Tree, MultivariateTreeCategoricalSplitConstruction) {
  StochTree::Tree tree;
  int tree_dim = 2;
  std::vector<double> leaf_values(tree_dim, 0.);
  tree.Init(tree_dim);
  ASSERT_EQ(tree.LeafVector(0), leaf_values);
  tree.ExpandNode(0, 0, std::vector<std::uint32_t>{1,4,6}, leaf_values, leaf_values);
  ASSERT_EQ(tree.NumNodes(), 3);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kCategoricalSplitNode);
  tree.CollapseToLeaf(0, leaf_values);
  ASSERT_EQ(tree.NumValidNodes(), 1);
  tree.ExpandNode(0, 0, std::vector<std::uint32_t>{2,3,5}, leaf_values, leaf_values);
  ASSERT_EQ(tree.NodeType(0), StochTree::TreeNodeType::kCategoricalSplitNode);
  ASSERT_EQ(tree.NumValidNodes(), 3);
  ASSERT_EQ(tree.NumLeaves(), 2);
  ASSERT_FALSE(tree.IsLeaf(0));
  ASSERT_TRUE(tree.IsLeaf(1));
  ASSERT_TRUE(tree.IsLeaf(2));
}

TEST(Tree, SparseLeafRepresentation) {
  // Construct small tree
  StochTree::Tree tree;
  tree.Init(1);
  tree.ExpandNode(0, 0, 0.5, 0., 0.);
  
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();

  // Construct datasets
  int n = test_dataset.n;
  StochTree::ForestDataset dataset = StochTree::ForestDataset();
  dataset.AddCovariates(test_dataset.covariates.data(), n, test_dataset.x_cols, test_dataset.row_major);

  // Predict leaf indices of each observation in `dataset`
  std::vector<int32_t> leaf_index_preds(n);
  tree.PredictLeafIndexInplace(&dataset, leaf_index_preds, 0, 0);
  std::vector<int32_t> leaf_index_expected{1,1,0,1,1,1,1,1,0,0};
  ASSERT_EQ(leaf_index_expected, leaf_index_preds);
}

TEST(Tree, MissingValuesRouteRightConsistently) {
  const double nan = std::numeric_limits<double>::quiet_NaN();

  // 1. Numeric split: x <= 0.5 -> left (-1.5), else -> right (2.5)
  StochTree::Tree num_tree;
  num_tree.Init(1);
  StochTree::TreeSplit num_split(0.5);
  num_tree.ExpandNode(0, 0, num_split, -1.5, 2.5);
  EXPECT_FALSE(num_split.SplitTrue(nan));
  EXPECT_EQ(num_tree.DefaultChild(0), num_tree.RightChild(0));

  Eigen::MatrixXd X_num(3, 1);
  X_num << 0.2, 0.8, nan;
  EXPECT_EQ(StochTree::EvaluateTree(num_tree, X_num, 0), num_tree.LeftChild(0));
  EXPECT_EQ(StochTree::EvaluateTree(num_tree, X_num, 1), num_tree.RightChild(0));
  EXPECT_EQ(StochTree::EvaluateTree(num_tree, X_num, 2), num_tree.RightChild(0));

  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> X_num_map(X_num.data(), 3, 1);
  EXPECT_EQ(StochTree::EvaluateTree(num_tree, X_num_map, 2), num_tree.RightChild(0));

  // 2. Categorical split including category 0 in left set: {0, 2} -> left (-3.0), else -> right (4.0)
  // Guards against UB float-to-uint32 conversion of NaN (which yields 0 on ARM64).
  std::vector<std::uint32_t> left_cats{0, 2};
  StochTree::TreeSplit cat_split(left_cats);
  EXPECT_FALSE(cat_split.SplitTrue(nan));

  StochTree::Tree cat_tree;
  cat_tree.Init(1);
  cat_tree.ExpandNode(0, 0, cat_split, -3.0, 4.0);
  Eigen::MatrixXd X_cat(3, 1);
  X_cat << 0.0, 1.0, nan;
  EXPECT_EQ(StochTree::EvaluateTree(cat_tree, X_cat, 0), cat_tree.LeftChild(0));
  EXPECT_EQ(StochTree::EvaluateTree(cat_tree, X_cat, 1), cat_tree.RightChild(0));
  EXPECT_EQ(StochTree::EvaluateTree(cat_tree, X_cat, 2), cat_tree.RightChild(0));

  // 3. ForestTracker::ReconstituteFromForest agrees between EvaluateTree and SplitTrue on NaN rows
  StochTree::ForestDataset dataset;
  std::vector<double> cov_vec{0.2, 0.8, nan};
  dataset.AddCovariates(cov_vec.data(), 3, 1, true);
  std::vector<double> resid_vec{10.0, 10.0, 10.0};
  StochTree::ColumnVector residual(resid_vec.data(), 3);
  std::vector<StochTree::FeatureType> feat_types{StochTree::FeatureType::kNumeric};

  StochTree::TreeEnsemble ensemble(1, 1, true);
  ensemble.GetTree(0)->ExpandNode(0, 0, num_split, -1.5, 2.5);

  StochTree::ForestTracker tracker(dataset.GetCovariates(), feat_types, 1, 3);
  tracker.ReconstituteFromForest(ensemble, dataset, residual, true);

  EXPECT_EQ(tracker.GetNodeId(0, 0), num_tree.LeftChild(0));
  EXPECT_EQ(tracker.GetNodeId(1, 0), num_tree.RightChild(0));
  EXPECT_EQ(tracker.GetNodeId(2, 0), num_tree.RightChild(0));
  EXPECT_DOUBLE_EQ(tracker.GetSamplePrediction(2), 2.5);
  EXPECT_DOUBLE_EQ(residual.GetElement(2), 7.5);
  std::vector<StochTree::data_size_t> right_indices(
      tracker.UnsortedNodeBeginIterator(0, num_tree.RightChild(0)),
      tracker.UnsortedNodeEndIterator(0, num_tree.RightChild(0)));
  std::vector<StochTree::data_size_t> expected_right{1, 2};
  EXPECT_EQ(right_indices, expected_right);
}
