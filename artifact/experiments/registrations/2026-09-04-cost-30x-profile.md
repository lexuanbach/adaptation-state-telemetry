# Thirty-repeat aligned cost registration

Date: 2026-09-04 (Asia/Ho_Chi_Minh)

We benchmark four paths on identical benign-gradual streams: base adaptation, external monitoring, external plus the two-coordinate restricted internal monitor at full rate, and the same restricted monitor sampled every ten batches with sample-and-hold. We use 30 paired repeats per dataset after one warm-up. Execution order is reversed on alternating repeats. We report absolute milliseconds per batch, paired marginal overhead relative to the external path, bootstrap percentile confidence intervals for the median using paired repeats as the resampling unit, logical payload, accelerator allocation differences where supported, and a separately synchronized component profile. Raw 2.5th--97.5th repeat intervals remain in each execution summary as a variability diagnostic. The cost gate is interpreted only for the marginal sampled-10 overhead above external monitoring.
