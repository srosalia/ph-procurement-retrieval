"""Shared bounds for page rankings."""
import sys


def validate_top_k(top_k: int | None, *, allow_full: bool = True) -> None:
    """None requests the complete ranking for fusion."""
    if allow_full and top_k is None:
        return
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")


def validate_rrf_k(rrf_k: int) -> None:
    if type(rrf_k) is not int or rrf_k < 0:
        raise ValueError("rrf_k must be a nonnegative integer")
    # Fusion divides a floating-point weight by the integer (rrf_k + rank).
    if rrf_k > sys.float_info.max:
        raise ValueError("rrf_k is too large for floating-point fusion")
