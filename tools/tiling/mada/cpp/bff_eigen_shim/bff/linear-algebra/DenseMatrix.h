#pragma once

#include "bff/linear-algebra/Common.h"
#include <Eigen/Dense>
#include <cmath>
#include <vector>

namespace bff {

class SparseMatrix;

class DenseMatrix {
public:
    Eigen::MatrixXd mat;

    DenseMatrix(size_t m = 1, size_t n = 1) : mat(Eigen::MatrixXd::Zero(m, n)) {}
    explicit DenseMatrix(const Eigen::MatrixXd& M) : mat(M) {}
    DenseMatrix(const DenseMatrix& B) = default;
    DenseMatrix& operator=(const DenseMatrix& B) = default;
    ~DenseMatrix() = default;

    static DenseMatrix identity(size_t m, size_t n = 1) {
        return DenseMatrix(Eigen::MatrixXd::Identity(m, n));
    }
    static DenseMatrix ones(size_t m, size_t n = 1) {
        return DenseMatrix(Eigen::MatrixXd::Ones(m, n));
    }
    DenseMatrix transpose() const { return DenseMatrix(mat.transpose()); }
    size_t nRows() const { return static_cast<size_t>(mat.rows()); }
    size_t nCols() const { return static_cast<size_t>(mat.cols()); }

    double norm(int normType) const {
        if (mat.size() == 0) return 0.0;
        if (normType == 0) return mat.cwiseAbs().maxCoeff();
        if (normType == 1) return mat.cwiseAbs().colwise().sum().maxCoeff();
        return mat.norm();
    }
    double sum() const { return mat.sum(); }
    double mean() const { return mat.size() > 0 ? mat.mean() : 0.0; }

    DenseMatrix submatrix(size_t r0, size_t r1, size_t c0 = 0, size_t c1 = 1) const {
        return DenseMatrix(mat.block(r0, c0, r1 - r0, c1 - c0));
    }
    DenseMatrix submatrix(const std::vector<int>& r, const std::vector<int>& c = {0}) const {
        DenseMatrix A(r.size(), c.size());
        for (size_t i = 0; i < r.size(); i++)
            for (size_t j = 0; j < c.size(); j++)
                A(i, j) = mat(r[i], c[j]);
        return A;
    }

    double& operator()(size_t r, size_t c = 0) { return mat(r, c); }
    double operator()(size_t r, size_t c = 0) const { return mat(r, c); }

    friend DenseMatrix operator*(const DenseMatrix& A, double s) { return DenseMatrix(A.mat * s); }
    friend DenseMatrix operator+(const DenseMatrix& A, const DenseMatrix& B) { return DenseMatrix(A.mat + B.mat); }
    friend DenseMatrix operator-(const DenseMatrix& A, const DenseMatrix& B) { return DenseMatrix(A.mat - B.mat); }
    friend DenseMatrix operator*(const DenseMatrix& A, const DenseMatrix& B) { return DenseMatrix(A.mat * B.mat); }
    friend DenseMatrix operator-(const DenseMatrix& A) { return DenseMatrix(-A.mat); }

    friend DenseMatrix& operator*=(DenseMatrix& A, double s) { A.mat *= s; return A; }
    friend DenseMatrix& operator+=(DenseMatrix& A, const DenseMatrix& B) { A.mat += B.mat; return A; }
    friend DenseMatrix& operator-=(DenseMatrix& A, const DenseMatrix& B) { A.mat -= B.mat; return A; }
};

inline DenseMatrix hcat(const DenseMatrix& A, const DenseMatrix& B) {
    DenseMatrix C(A.nRows(), A.nCols() + B.nCols());
    C.mat << A.mat, B.mat;
    return C;
}

inline DenseMatrix vcat(const DenseMatrix& A, const DenseMatrix& B) {
    DenseMatrix C(A.nRows() + B.nRows(), A.nCols());
    C.mat << A.mat, B.mat;
    return C;
}

} // namespace bff
