#pragma once

#include "bff/linear-algebra/DenseMatrix.h"
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <memory>

namespace bff {

class SparseMatrix;

class Cholesky {
public:
    explicit Cholesky(SparseMatrix& A_) : A(A_), validSymbolic(false), validNumeric(false) {}
    ~Cholesky() = default;

    void clear() {
        solver.reset();
        validSymbolic = false;
        validNumeric = false;
    }
    void clearNumeric() { validNumeric = false; }
    bool solvePositiveDefinite(DenseMatrix& x, const DenseMatrix& b);

private:
    SparseMatrix& A;
    std::unique_ptr<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>> solver;
    bool validSymbolic;
    bool validNumeric;
};

} // namespace bff

#include "bff/linear-algebra/SparseMatrix.h"
