# Supplemental score-alignment correction

Date: 2026-09-04 (Asia/Ho_Chi_Minh)

The first supplemental analysis fitted `all-internal-sampled-10` and `external-nonlinear-drift` on test rows in their source-file order, then attached the returned score arrays to a lexicographically sorted locked frame. The precomputed base-monitor arrays and label-free scores were already aligned to the sorted frame. This index mismatch affected the two newly fitted monitor rows only; it did not alter immutable traces, labels, base-monitor scores, source-anchor scores, Page--Hinkley scores, transfer results, or the fixed-anchor gate.

`analyze_clean_accept.py` fixes the defect by sorting and resetting both development and locked frames before every fitted estimator. It verifies the underlying trace digests, records its executed source, and writes new output to `results/clean-accept-analysis-v2` without overwriting the earlier directory. The corrected position-matched nonlinear-external AUPRC values are 0.914 on CIFAR-10 and 0.929 on CIFAR-100. Only the corrected values appear in the manuscript.
