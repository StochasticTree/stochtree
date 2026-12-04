/*!
 * Derived from xgboost tree unit test code:
 * https://github.com/dmlc/xgboost/blob/master/tests/cpp/tree/test_tree_model.cc
 */
#include <gtest/gtest.h>
#include <testutils.h>
#include <stochtree/data.h>
#include <stochtree/log.h>
#include <stochtree/random_effects.h>
#include <stochtree/tree.h>
#include <iostream>
#include <cmath>
#include <memory>

TEST(RandomEffects, VarianceConditional) {
  std::vector<int32_t> groups {10, 10, 20, 30, 30, 30};
  std::vector<double> y(groups.size(), 0.0);
  StochTree::RandomEffectsDataset dataset;
  dataset.AddGroupLabels(groups);
  StochTree::ColumnVector residual(y.data(), y.size());
  StochTree::RandomEffectsTracker tracker(groups);
  StochTree::MultivariateRegressionRandomEffectsModel model(2, 3);
  model.SetVariancePriorShape(2.5);
  model.SetVariancePriorScale(3.0);
  Eigen::MatrixXd xi(2, 3);
  xi << -1.0, 2.0, -3.0,
         0.0, 0.5, -1.5;
  model.SetGroupParameters(xi);

  // Three Gaussian group coefficients contribute 3/2 to the shape,
  // regardless of the six observations or the number of components.
  EXPECT_DOUBLE_EQ(model.VarianceComponentShape(dataset, residual, tracker, 1.0, 0), 4.0);
  EXPECT_DOUBLE_EQ(model.VarianceComponentShape(dataset, residual, tracker, 1.0, 1), 4.0);
  EXPECT_DOUBLE_EQ(model.VarianceComponentScale(dataset, residual, tracker, 1.0, 0), 10.0);
  EXPECT_DOUBLE_EQ(model.VarianceComponentScale(dataset, residual, tracker, 1.0, 1), 4.25);

  // Only the Gaussian contribution is halved, not the prior scale.
  xi.setZero();
  model.SetGroupParameters(xi);
  EXPECT_DOUBLE_EQ(model.VarianceComponentScale(dataset, residual, tracker, 1.0, 0), 3.0);
  EXPECT_DOUBLE_EQ(model.VarianceComponentShape(dataset, residual, tracker, 1.0, 0), 4.0);
}

TEST(RandomEffects, SampleVarianceConditional) {
  std::vector<int32_t> groups {10, 20, 30};
  std::vector<double> y(groups.size(), 0.0);
  StochTree::RandomEffectsDataset dataset;
  dataset.AddGroupLabels(groups);
  StochTree::ColumnVector residual(y.data(), y.size());
  StochTree::RandomEffectsTracker tracker(groups);
  StochTree::MultivariateRegressionRandomEffectsModel model(2, 3);
  model.SetVariancePriorShape(2.5);
  model.SetVariancePriorScale(3.0);
  Eigen::MatrixXd xi(2, 3);
  xi << -1.0, 2.0, -3.0,
         0.0, 0.5, -1.5;
  model.SetGroupParameters(xi);
  Eigen::MatrixXd covariance = Eigen::MatrixXd::Identity(2, 2);
  model.SetGroupParameterCovariance(covariance);
  std::mt19937 gen(20260914);
  const int draws = 20000;
  double sum[2] {0.0, 0.0};
  double sum_squared[2] {0.0, 0.0};
  for (int i = 0; i < draws; i++) {
    model.SampleVarianceComponents(dataset, residual, tracker, 1.0, gen);
    for (int k = 0; k < 2; k++) {
      double precision = 1.0 / model.GetGroupParameterCovariance()(k, k);
      ASSERT_TRUE(std::isfinite(precision));
      ASSERT_GT(precision, 0.0);
      sum[k] += precision;
      sum_squared[k] += precision * precision;
    }
  }
  // If v ~ IG(shape, rate), 1/v ~ Gamma(shape, rate). Check two
  // analytical moments with six-MCSE tolerances, allowing RNG differences
  // between standard-library implementations without accepting the old law.
  const double shape = 4.0;
  const double rates[2] {10.0, 4.25};
  for (int k = 0; k < 2; k++) {
    double rate = rates[k];
    double mean = shape / rate;
    double second_moment = shape * (shape + 1.0) / (rate * rate);
    double mean_se = std::sqrt(shape / draws) / rate;
    double second_moment_se = std::sqrt(shape * (shape + 1.0) * (4.0 * shape + 6.0) / draws) / (rate * rate);
    EXPECT_NEAR(sum[k] / draws, mean, 6.0 * mean_se);
    EXPECT_NEAR(sum_squared[k] / draws, second_moment, 6.0 * second_moment_se);
  }
}

TEST(RandomEffects, Setup) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct dataset
  int n = test_dataset.n;
  StochTree::RandomEffectsDataset dataset = StochTree::RandomEffectsDataset();
  dataset.AddBasis(test_dataset.rfx_basis.data(), test_dataset.n, test_dataset.rfx_basis_cols, test_dataset.row_major);
  dataset.AddGroupLabels(test_dataset.rfx_groups);
  
  // Construct tracker, model state, and container
  StochTree::RandomEffectsTracker tracker = StochTree::RandomEffectsTracker(test_dataset.rfx_groups);
  StochTree::MultivariateRegressionRandomEffectsModel model = StochTree::MultivariateRegressionRandomEffectsModel(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::RandomEffectsContainer container = StochTree::RandomEffectsContainer(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);

  // Check the internal label map of the RandomEffectsTracker
  std::map<int32_t, int32_t> label_map = tracker.GetLabelMap();
  std::map<int32_t, int32_t> expected_label_map {{1, 0}, {2, 1}};
  ASSERT_EQ(label_map, expected_label_map);
}

TEST(RandomEffects, Construction) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct dataset
  int n = test_dataset.n;
  StochTree::RandomEffectsDataset dataset = StochTree::RandomEffectsDataset();
  dataset.AddBasis(test_dataset.rfx_basis.data(), test_dataset.n, test_dataset.rfx_basis_cols, test_dataset.row_major);
  dataset.AddGroupLabels(test_dataset.rfx_groups);
  
  // Construct tracker, model state, and container
  StochTree::RandomEffectsTracker tracker = StochTree::RandomEffectsTracker(test_dataset.rfx_groups);
  StochTree::MultivariateRegressionRandomEffectsModel model = StochTree::MultivariateRegressionRandomEffectsModel(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::RandomEffectsContainer container = StochTree::RandomEffectsContainer(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::LabelMapper label_mapper = StochTree::LabelMapper(tracker.GetLabelMap());

  // Set the values of alpha, xi and sigma in the model state (rather than simulating)
  Eigen::VectorXd alpha(test_dataset.rfx_basis_cols);
  Eigen::MatrixXd xi(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  Eigen::MatrixXd sigma(test_dataset.rfx_basis_cols, test_dataset.rfx_basis_cols);
  alpha << 1.5;
  xi << 2, 4;
  Eigen::VectorXd xi0 = xi(Eigen::placeholders::all, 0);
  Eigen::VectorXd xi1 = xi(Eigen::placeholders::all, 1);
  sigma << 1;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameter(xi0, 0);
  model.SetGroupParameter(xi1, 1);
  model.SetGroupParameterCovariance(sigma);
  
  // Push to the container
  container.AddSample(model);

  // Change values and push a second "sample" to the container
  alpha << 2.0;
  xi << 1, 3;
  xi0 = xi(Eigen::placeholders::all, 0);
  xi1 = xi(Eigen::placeholders::all, 1);
  sigma << 1;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameter(xi0, 0);
  model.SetGroupParameter(xi1, 1);
  model.SetGroupParameterCovariance(sigma);
  container.AddSample(model);

  // Check data in the container
  std::vector<double> alpha_retrieved = container.GetAlpha();
  std::vector<double> alpha_expected {1.5, 2.0};
  for (int i = 0; i < alpha_expected.size(); i++) {
    ASSERT_EQ(alpha_retrieved[i], alpha_expected[i]);
  }
  std::vector<double> xi_retrieved = container.GetXi();
  std::vector<double> xi_expected {2, 4, 1, 3};
  for (int i = 0; i < xi_expected.size(); i++) {
    ASSERT_EQ(xi_retrieved[i], xi_expected[i]);
  }
  std::vector<double> beta_retrieved = container.GetBeta();
  std::vector<double> beta_expected {3, 6, 2, 6};
  for (int i = 0; i < beta_expected.size(); i++) {
    ASSERT_EQ(beta_retrieved[i], beta_expected[i]);
  }
}

TEST(RandomEffects, Computation) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallRFXDatasetMultivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct dataset
  int n = test_dataset.n;
  StochTree::ColumnVector residual = StochTree::ColumnVector(test_dataset.outcome.data(), test_dataset.n);
  StochTree::RandomEffectsDataset dataset = StochTree::RandomEffectsDataset();
  dataset.AddBasis(test_dataset.rfx_basis.data(), test_dataset.n, test_dataset.rfx_basis_cols, test_dataset.row_major);
  dataset.AddGroupLabels(test_dataset.rfx_groups);
  
  // Construct tracker, model state, and container
  StochTree::RandomEffectsTracker tracker = StochTree::RandomEffectsTracker(test_dataset.rfx_groups);
  StochTree::MultivariateRegressionRandomEffectsModel model = StochTree::MultivariateRegressionRandomEffectsModel(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::RandomEffectsContainer container = StochTree::RandomEffectsContainer(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::LabelMapper label_mapper = StochTree::LabelMapper(tracker.GetLabelMap());

  // Set the values of alpha, xi and sigma in the model state (rather than simulating)
  Eigen::VectorXd alpha(test_dataset.rfx_basis_cols);
  Eigen::MatrixXd xi(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  Eigen::MatrixXd sigma(test_dataset.rfx_basis_cols, test_dataset.rfx_basis_cols);
  alpha << 1., 1.;
  xi << 1., 1., 1., 1., 1., 1.;
  Eigen::VectorXd xi0 = xi(Eigen::placeholders::all, 0);
  Eigen::VectorXd xi1 = xi(Eigen::placeholders::all, 1);
  Eigen::VectorXd xi2 = xi(Eigen::placeholders::all, 2);
  sigma << 1, 0, 0, 1;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameter(xi0, 0);
  model.SetGroupParameter(xi1, 1);
  model.SetGroupParameter(xi2, 2);
  model.SetGroupParameterCovariance(sigma);
  double sigma2 = 1.;
  
  // Compute the posterior mean for the group parameters
  Eigen::VectorXd xi0_mean = model.GroupParameterMean(dataset, residual, tracker, sigma2, 0);
  Eigen::VectorXd xi1_mean = model.GroupParameterMean(dataset, residual, tracker, sigma2, 1);
  Eigen::VectorXd xi2_mean = model.GroupParameterMean(dataset, residual, tracker, sigma2, 2);

  // Check data in the container
  std::vector<double> xi_mean_expected(test_dataset.rfx_basis_cols);
  xi_mean_expected = {0.6979496, 0.3316027};
  for (int i = 0; i < xi_mean_expected.size(); i++) {
    ASSERT_NEAR(xi0_mean(i), xi_mean_expected[i], 0.001);
  }
  xi_mean_expected = {0.65744523, 0.00639347};
  for (int i = 0; i < xi_mean_expected.size(); i++) {
    ASSERT_NEAR(xi1_mean(i), xi_mean_expected[i], 0.001);
  }
  xi_mean_expected = {0.8763421, 0.3414047};
  for (int i = 0; i < xi_mean_expected.size(); i++) {
    ASSERT_NEAR(xi2_mean(i), xi_mean_expected[i], 0.001);
  }
}

TEST(RandomEffects, Predict) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct dataset
  int n = test_dataset.n;
  StochTree::RandomEffectsDataset dataset = StochTree::RandomEffectsDataset();
  dataset.AddBasis(test_dataset.rfx_basis.data(), test_dataset.n, test_dataset.rfx_basis_cols, test_dataset.row_major);
  dataset.AddGroupLabels(test_dataset.rfx_groups);
  
  // Construct tracker, model state, and container
  StochTree::RandomEffectsTracker tracker = StochTree::RandomEffectsTracker(test_dataset.rfx_groups);
  StochTree::MultivariateRegressionRandomEffectsModel model = StochTree::MultivariateRegressionRandomEffectsModel(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::RandomEffectsContainer container = StochTree::RandomEffectsContainer(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::LabelMapper label_mapper = StochTree::LabelMapper(tracker.GetLabelMap());

  // Set the values of alpha, xi and sigma in the model state (rather than simulating)
  Eigen::VectorXd alpha(test_dataset.rfx_basis_cols);
  Eigen::MatrixXd xi(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  Eigen::MatrixXd sigma(test_dataset.rfx_basis_cols, test_dataset.rfx_basis_cols);
  alpha << 1.5;
  xi << 2, 4;
  Eigen::VectorXd xi0 = xi(Eigen::placeholders::all, 0);
  Eigen::VectorXd xi1 = xi(Eigen::placeholders::all, 1);
  sigma << 1;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameter(xi0, 0);
  model.SetGroupParameter(xi1, 1);
  model.SetGroupParameterCovariance(sigma);
  
  // Push to the container
  container.AddSample(model);

  // Change values and push a second "sample" to the container
  alpha << 2.0;
  xi << 1, 3;
  xi0 = xi(Eigen::placeholders::all, 0);
  xi1 = xi(Eigen::placeholders::all, 1);
  sigma << 1;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameter(xi0, 0);
  model.SetGroupParameter(xi1, 1);
  model.SetGroupParameterCovariance(sigma);
  container.AddSample(model);

  // Predict from the container
  int num_samples = 2;
  std::vector<double> output(n*num_samples);
  container.Predict(dataset, label_mapper, output);

  // Check predictions
  std::vector<double> output_expected {
    3, 6, 3, 6, 3, 6, 3, 6, 3, 6, 
    2, 6, 2, 6, 2, 6, 2, 6, 2, 6, 
  };
  for (int i = 0; i < output.size(); i++) {
    ASSERT_EQ(output[i], output_expected[i]);
  }
}

TEST(RandomEffects, Serialization) {
  // Load test data
  StochTree::TestUtils::TestDataset test_dataset;
  test_dataset = StochTree::TestUtils::LoadSmallDatasetUnivariateBasis();
  std::vector<StochTree::FeatureType> feature_types(test_dataset.x_cols, StochTree::FeatureType::kNumeric);

  // Construct dataset
  int n = test_dataset.n;
  StochTree::RandomEffectsDataset dataset = StochTree::RandomEffectsDataset();
  dataset.AddBasis(test_dataset.rfx_basis.data(), test_dataset.n, test_dataset.rfx_basis_cols, test_dataset.row_major);
  dataset.AddGroupLabels(test_dataset.rfx_groups);
  
  // Construct tracker, model state, and container
  StochTree::RandomEffectsTracker tracker = StochTree::RandomEffectsTracker(test_dataset.rfx_groups);
  StochTree::MultivariateRegressionRandomEffectsModel model = StochTree::MultivariateRegressionRandomEffectsModel(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::RandomEffectsContainer container = StochTree::RandomEffectsContainer(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  StochTree::LabelMapper label_mapper = StochTree::LabelMapper(tracker.GetLabelMap());

  // Set the values of alpha, xi and sigma in the model state (rather than simulating)
  Eigen::VectorXd alpha(test_dataset.rfx_basis_cols);
  Eigen::MatrixXd xi(test_dataset.rfx_basis_cols, test_dataset.rfx_num_groups);
  Eigen::MatrixXd sigma(test_dataset.rfx_basis_cols, test_dataset.rfx_basis_cols);
  alpha << 1.5;
  xi << 2, 4;
  Eigen::VectorXd xi0 = xi(Eigen::placeholders::all, 0);
  Eigen::VectorXd xi1 = xi(Eigen::placeholders::all, 1);
  sigma << 1;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameter(xi0, 0);
  model.SetGroupParameter(xi1, 1);
  model.SetGroupParameterCovariance(sigma);
  
  // Push to the container
  container.AddSample(model);

  // Change values and push a second "sample" to the container
  alpha << 2.0;
  xi << 1, 3;
  xi0 = xi(Eigen::placeholders::all, 0);
  xi1 = xi(Eigen::placeholders::all, 1);
  sigma << 1;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameter(xi0, 0);
  model.SetGroupParameter(xi1, 1);
  model.SetGroupParameterCovariance(sigma);
  container.AddSample(model);

  // Json round trip
  nlohmann::json container_json = container.to_json();
  StochTree::RandomEffectsContainer container_deserialized = StochTree::RandomEffectsContainer();
  container_deserialized.from_json(container_json);

  // Check data in the container
  std::vector<double> alpha_original = container.GetAlpha();
  std::vector<double> alpha_deserialized = container_deserialized.GetAlpha();
  for (int i = 0; i < alpha_deserialized.size(); i++) {
    ASSERT_EQ(alpha_original[i], alpha_deserialized[i]);
  }
  std::vector<double> xi_original = container.GetXi();
  std::vector<double> xi_deserialized = container_deserialized.GetXi();
  for (int i = 0; i < xi_deserialized.size(); i++) {
    ASSERT_EQ(xi_original[i], xi_deserialized[i]);
  }
  std::vector<double> beta_original = container.GetBeta();
  std::vector<double> beta_deserialized = container_deserialized.GetBeta();
  for (int i = 0; i < beta_deserialized.size(); i++) {
    ASSERT_EQ(beta_original[i], beta_deserialized[i]);
  }
}

TEST(RandomEffects, VarianceWeightedPosteriors) {
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<int32_t> groups {1, 1, 1};
  std::vector<double> basis {1.0, 1.0, 1.0};
  std::vector<double> y {2.0, 10.0, 500.0};
  // Precision weights w = [4.0, 1.0, 0.0] -> variance multipliers v = [0.25, 1.0, +inf]
  std::vector<double> var_weights {0.25, 1.0, inf};

  StochTree::RandomEffectsDataset dataset;
  dataset.AddGroupLabels(groups);
  dataset.AddBasis(basis.data(), 3, 1, true);
  dataset.AddVarianceWeights(var_weights.data(), 3);
  StochTree::ColumnVector residual(y.data(), y.size());
  StochTree::RandomEffectsTracker tracker(groups);

  StochTree::MultivariateRegressionRandomEffectsModel model(1, 1);
  Eigen::VectorXd alpha(1);
  alpha << 1.0;
  Eigen::MatrixXd xi(1, 1);
  xi << 1.0;
  Eigen::MatrixXd prior_cov(1, 1);
  prior_cov << 2.0;  // prior precision = 0.5
  model.SetWorkingParameter(alpha);
  model.SetGroupParameters(xi);
  model.SetWorkingParameterCovariance(prior_cov);
  model.SetGroupParameterCovariance(prior_cov);

  // With sigma^2 = 2.0, likelihood precision = (4.0 + 1.0 + 0.0) / 2.0 = 2.5
  // Posterior precision = 0.5 + 2.5 = 3.0 -> variance = 1/3
  // Numerator = (4.0 * 2.0 + 1.0 * 10.0 + 0.0) / 2.0 = 9.0 -> mean = 9.0 / 3.0 = 3.0
  Eigen::MatrixXd group_var = model.GroupParameterVariance(dataset, residual, tracker, 2.0, 0);
  Eigen::VectorXd group_mean = model.GroupParameterMean(dataset, residual, tracker, 2.0, 0);
  EXPECT_NEAR(group_var(0, 0), 1.0 / 3.0, 1e-12);
  EXPECT_NEAR(group_mean(0), 3.0, 1e-12);

  Eigen::MatrixXd work_var = model.WorkingParameterVariance(dataset, residual, tracker, 2.0);
  Eigen::VectorXd work_mean = model.WorkingParameterMean(dataset, residual, tracker, 2.0);
  EXPECT_NEAR(work_var(0, 0), 1.0 / 3.0, 1e-12);
  EXPECT_NEAR(work_mean(0), 3.0, 1e-12);
}

TEST(RandomEffects, UnseenGroupIdThrowsWithoutMutatingMaps) {
  std::vector<int32_t> train_groups {3, 3, 5, 5, 9, 9};
  std::vector<double> train_basis(train_groups.size(), 1.0);

  StochTree::RandomEffectsTracker tracker(train_groups);
  StochTree::LabelMapper label_mapper(tracker.GetLabelMap());

  StochTree::MultivariateRegressionRandomEffectsModel model(1, 3);
  Eigen::VectorXd alpha(1);
  alpha << 1.0;
  Eigen::MatrixXd xi(1, 3);
  xi << -5.0, 0.0, 5.0;
  Eigen::MatrixXd cov(1, 1);
  cov << 1.0;
  model.SetWorkingParameter(alpha);
  model.SetGroupParameters(xi);
  model.SetWorkingParameterCovariance(cov);
  model.SetGroupParameterCovariance(cov);

  StochTree::RandomEffectsContainer container(1, 3);
  container.AddSample(model);

  nlohmann::json map_json_before = label_mapper.to_json();

  // Direct unseen lookups throw std::runtime_error and leave both maps unchanged
  for (int32_t bad_id : {0, 4, 100}) {
    EXPECT_THROW(label_mapper.CategoryNumber(bad_id), std::runtime_error);
    EXPECT_THROW(tracker.CategoryNumber(bad_id), std::runtime_error);
  }

  // Container::Predict and Model::Predict on unseen labels also throw without mutating maps
  std::vector<int32_t> unseen_groups {3, 4, 100};
  std::vector<double> unseen_basis(unseen_groups.size(), 1.0);
  StochTree::RandomEffectsDataset unseen_dataset;
  unseen_dataset.AddGroupLabels(unseen_groups);
  unseen_dataset.AddBasis(unseen_basis.data(), 3, 1, true);
  std::vector<double> pred_out(3, 0.0);

  EXPECT_THROW(container.Predict(unseen_dataset, label_mapper, pred_out), std::runtime_error);
  EXPECT_THROW(model.Predict(unseen_dataset, tracker), std::runtime_error);

  EXPECT_EQ(label_mapper.Map().size(), 3u);
  EXPECT_EQ(label_mapper.Keys().size(), 3u);
  EXPECT_EQ(tracker.GetLabelMap().size(), 3u);
  EXPECT_EQ(label_mapper.to_json(), map_json_before);
}

