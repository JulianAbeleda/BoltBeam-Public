"""Numeric comparison policies, separate from workload and engine logic.

Kernel correctness permits float32 reduction-order differences. Accounting
compares derived double-precision quantities; it must not inherit that looser
kernel threshold. Display rounding remains a property of the displayed field.
"""
TOLERANCE = 1e-3  # max |gpu - cpu| / max |cpu|
ACCOUNTING_RTOL = 1e-8
ACCOUNTING_ATOL = 1e-6
INTERVAL_ATOL = 1e-9  # milliseconds: kernel interval conservation
PARTITION_ATOL = 1e-8  # summed times in ms across many visits
YIELD_ATOL = 1e-10  # tokens per step and integral breakpoints
PAIR_RECONSTRUCTION = dict(rtol=2e-6, atol=2e-5)  # diagnostic only, never used for reply identity
LOGIT_ROUNDTRIP = dict(abs_tol=1e-6, rel_tol=1e-6)  # printed float32 margin vs host subtraction
