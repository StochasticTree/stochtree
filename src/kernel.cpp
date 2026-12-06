#include <cpp11.hpp>
#include "stochtree_types.h"
#include <stochtree/log.h>
#include <Eigen/Dense>

typedef Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> DoubleMatrixType;
typedef Eigen::Map<Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> IntMatrixType;

[[cpp11::register]]
int forest_container_get_max_leaf_index_cpp(cpp11::external_pointer<StochTree::ForestContainer> forest_container, int forest_num) {
    return forest_container->GetEnsemble(forest_num)->GetMaxLeafIndex() - 1;
}

[[cpp11::register]]
cpp11::writable::integers_matrix<> compute_leaf_indices_cpp(
        cpp11::external_pointer<StochTree::ForestContainer> forest_container, 
        cpp11::doubles_matrix<> covariates, cpp11::integers forest_nums
) {
    // Validate requested forest indices and ensure uniform tree counts before PROTECT
    int num_samples = forest_nums.size();
    std::vector<int> forest_indices(forest_nums.begin(), forest_nums.end());
    int total_samples = forest_container->NumSamples();
    int num_trees = 0;
    for (int i = 0; i < num_samples; i++) {
        int idx = forest_indices[i];
        if (idx < 0 || idx >= total_samples) {
            StochTree::Log::Fatal("Forest index %d out of range [0, %d)", idx, total_samples);
        }
        int ensemble_trees = forest_container->GetEnsemble(idx)->NumTrees();
        if (i == 0) {
            num_trees = ensemble_trees;
        } else if (ensemble_trees != num_trees) {
            StochTree::Log::Fatal("Requested forests have differing tree counts (%d vs %d)", num_trees, ensemble_trees);
        }
    }
    if (num_samples == 0) {
        int container_trees = forest_container->NumTrees();
        num_trees = container_trees >= 0 ? container_trees : 0;
    }

    // Wrap an Eigen Map around the raw data of the covariate matrix
    StochTree::data_size_t num_obs = covariates.nrow();
    int num_covariates = covariates.ncol();
    double* covariate_data_ptr = REAL(PROTECT(covariates));
    DoubleMatrixType covariates_eigen(covariate_data_ptr, num_obs, num_covariates);

    // Declare outputs
    cpp11::writable::integers_matrix<> output_matrix(num_obs*num_trees, num_samples);

    // Wrap Eigen Maps around kernel and kernel inverse matrices
    int* output_data_ptr = INTEGER(PROTECT(output_matrix));
    IntMatrixType output_eigen(output_data_ptr, num_obs*num_trees, num_samples);
    
    // Compute leaf indices
    forest_container->PredictLeafIndicesInplace(covariates_eigen, output_eigen, forest_indices, num_trees, num_obs);

    // Unprotect pointers to R data
    UNPROTECT(2);
    
    // Return matrix
    return output_matrix;
}
