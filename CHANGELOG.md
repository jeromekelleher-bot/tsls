# Changelog

## Unreleased

- Use deferred subtree updates and block replay for phased and rank-limited
  diploid imputation on large biallelic panels. Rounding can affect phase
  calls at ties.

- Reduce diploid checkpoint memory for all models and accelerate missing
  stretches under the conserving model. Floating-point rounding can change
  hard phase calls at ties.

## [0.1.0a1] - 2026-12-06

Initial alpha release
