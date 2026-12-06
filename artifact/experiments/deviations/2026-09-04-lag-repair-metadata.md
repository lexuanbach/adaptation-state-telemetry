# Lag-repair retrospective metadata correction

The first R1d retrospective mechanism directory, `server-v2-cifar10-repair-fresh-lag-retrospective-v1`, executed the intended causal lag-aware fusion but inherited R1c's human-readable `fusion` string from the base analysis wrapper. Metrics and scoring code were unaffected. The directory is preserved and superseded for documentation by `server-v2-cifar10-repair-fresh-lag-retrospective-v2`, whose wrapper rewrites that metadata field and records both wrapper and base-analysis digests.

This correction occurred before any seed 30--44 trace was generated. The R1d registration binds the corrected wrapper. Both retrospective directories remain non-confirmatory; only the separately registered fresh output can support a repair claim.
