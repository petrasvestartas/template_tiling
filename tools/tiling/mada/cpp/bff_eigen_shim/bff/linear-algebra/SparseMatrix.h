#pragma once

#include "bff/linear-algebra/DenseMatrix.h"
#include "bff/linear-algebra/Cholesky.h"
#include <Eigen/Sparse>
#include <vector>

namespace bff {

class Triplet {
public:
    size_t m, n;
    std::vector<Eigen::Triplet<double>> entries;

    Triplet(size_t m_, size_t n_) : m(m_), n(n_) { entries.reserve(m_ * 4); }
    ~Triplet() = default;

    void add(size_t i, size_t j, double x) {
        entries.emplace_back(static_cast<int>(i), static_cast<int>(j), x);
    }
};

class SparseMatrix {
public:
    Eigen::SparseMatrix<double> sp;
    Cholesky L;

    SparseMatrix(size_t m = 0, size_t n = 0, size_t /*nnz*/ = 0) : sp(m, n), L(*this) {}
    explicit SparseMatrix(Triplet& T) : sp(T.m, T.n), L(*this) {
        sp.setFromTriplets(T.entries.begin(), T.entries.end());
        sp.makeCompressed();
    }
    explicit SparseMatrix(const Eigen::SparseMatrix<double>& S) : sp(S), L(*this) {
        sp.makeCompressed();
    }
    SparseMatrix(const SparseMatrix& B) : sp(B.sp), L(*this) {}
    SparseMatrix& operator=(const SparseMatrix& B) {
        if (this != &B) {
            L.clear();
            sp = B.sp;
        }
        return *this;
    }
    ~SparseMatrix() = default;

    static SparseMatrix identity(size_t m, size_t n) {
        Eigen::SparseMatrix<double> I(m, n);
        I.setIdentity();
        return SparseMatrix(I);
    }
    static SparseMatrix diag(const DenseMatrix& d) {
        size_t n = d.nRows();
        Triplet T(n, n);
        for (size_t i = 0; i < n; i++) T.add(i, i, d(i));
        return SparseMatrix(T);
    }
    SparseMatrix transpose() const { return SparseMatrix(Eigen::SparseMatrix<double>(sp.transpose())); }
    size_t nRows() const { return static_cast<size_t>(sp.rows()); }
    size_t nCols() const { return static_cast<size_t>(sp.cols()); }
    size_t nnz() const { return static_cast<size_t>(sp.nonZeros()); }

    double norm(int normType) const {
        if (sp.rows() == 0 || sp.cols() == 0) return 0.0;
        if (normType == 0) {
            Eigen::VectorXd rowSums = Eigen::VectorXd::Zero(sp.rows());
            for (int k = 0; k < sp.outerSize(); ++k)
                for (Eigen::SparseMatrix<double>::InnerIterator it(sp, k); it; ++it)
                    rowSums[it.row()] += std::abs(it.value());
            return rowSums.maxCoeff();
        }
        Eigen::VectorXd colSums = Eigen::VectorXd::Zero(sp.cols());
        for (int k = 0; k < sp.outerSize(); ++k)
            for (Eigen::SparseMatrix<double>::InnerIterator it(sp, k); it; ++it)
                colSums[it.col()] += std::abs(it.value());
        return colSums.maxCoeff();
    }

    SparseMatrix submatrix(size_t r0, size_t r1, size_t c0, size_t c1) const {
        return SparseMatrix(Eigen::SparseMatrix<double>(sp.block(r0, c0, r1 - r0, c1 - c0)));
    }
    SparseMatrix submatrix(const std::vector<int>& r, const std::vector<int>& c) const {
        std::vector<int> r_inv(sp.rows(), -1), c_inv(sp.cols(), -1);
        for (size_t i = 0; i < r.size(); i++) r_inv[r[i]] = static_cast<int>(i);
        for (size_t j = 0; j < c.size(); j++) c_inv[c[j]] = static_cast<int>(j);
        Triplet T(r.size(), c.size());
        for (int k = 0; k < sp.outerSize(); ++k) {
            if (c_inv[k] < 0) continue;
            for (Eigen::SparseMatrix<double>::InnerIterator it(sp, k); it; ++it) {
                if (r_inv[it.row()] >= 0)
                    T.add(r_inv[it.row()], c_inv[k], it.value());
            }
        }
        return SparseMatrix(T);
    }
    DenseMatrix toDense() const { return DenseMatrix(Eigen::MatrixXd(sp)); }

    friend SparseMatrix operator*(const SparseMatrix& A, double s) { return SparseMatrix(Eigen::SparseMatrix<double>(A.sp * s)); }
    friend SparseMatrix operator+(const SparseMatrix& A, const SparseMatrix& B) { return SparseMatrix(Eigen::SparseMatrix<double>(A.sp + B.sp)); }
    friend SparseMatrix operator-(const SparseMatrix& A, const SparseMatrix& B) { return SparseMatrix(Eigen::SparseMatrix<double>(A.sp - B.sp)); }
    friend SparseMatrix operator*(const SparseMatrix& A, const SparseMatrix& B) { return SparseMatrix(Eigen::SparseMatrix<double>(A.sp * B.sp)); }
    friend DenseMatrix operator*(const SparseMatrix& A, const DenseMatrix& X) { return DenseMatrix(A.sp * X.mat); }

    friend SparseMatrix& operator*=(SparseMatrix& A, double s) { A.sp *= s; A.L.clearNumeric(); return A; }
    friend SparseMatrix& operator+=(SparseMatrix& A, const SparseMatrix& B) { A.sp += B.sp; A.L.clear(); return A; }
    friend SparseMatrix& operator-=(SparseMatrix& A, const SparseMatrix& B) { A.sp -= B.sp; A.L.clear(); return A; }
};

inline bool Cholesky::solvePositiveDefinite(DenseMatrix& x, const DenseMatrix& b) {
    if (!solver) {
        solver = std::make_unique<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>();
        validSymbolic = false;
    }
    if (!validSymbolic) {
        solver->analyzePattern(A.sp);
        validSymbolic = true;
        validNumeric = false;
    }
    if (!validNumeric) {
        solver->factorize(A.sp);
        if (solver->info() != Eigen::Success) {
            Eigen::SparseMatrix<double> reg = A.sp;
            Eigen::SparseMatrix<double> I(reg.rows(), reg.cols());
            I.setIdentity();
            reg += 1e-10 * I;
            solver->factorize(reg);
        }
        validNumeric = (solver->info() == Eigen::Success);
    }
    if (!validNumeric) return false;
    x.mat = solver->solve(b.mat);
    return solver->info() == Eigen::Success;
}

} // namespace bff
