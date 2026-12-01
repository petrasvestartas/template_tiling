#pragma once

namespace bff {

class Common {
public:
    enum class ErrorCode {
        ok,
        methodNotInstalled,
        outOfMemory,
        integerOverflow,
        invalidInput,
        gpuProblem,
        notPositiveDefinite,
        smallDiagonalEntry
    };
    ErrorCode status() const { return ErrorCode::ok; }
};

} // namespace bff
