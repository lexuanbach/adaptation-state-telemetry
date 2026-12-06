# Prospective registration: state-of-the-art adaptation baselines

Registered on 2026-09-05, before any stream of the extension was executed and before any
aggregate over the extension was computed.

## Motivation

The registered v2 study adapts four paths: the unadapted source model, Tent, an independently
implemented sharpness-aware variant of Tent, and periodic reset. A reader cannot tell from that
set whether the internal-telemetry contrast is a property of entropy-minimizing batch-statistics
adaptation in particular or of continual test-time adaptation in general. This extension adds
three further adaptation paths drawn from distinct method families and asks whether the
registered monitoring conclusion replicates on them.

## Frozen inputs

- Core implementation SHA-256: `363700b5bd50479d75de86ceaba9287666c446001e9333d529c4a3a4252a7c60`
  (finalized after a pre-registration smoke test on the toy `digits` configuration corrected the
  prototype path: the classifier head became a common-norm, zero-bias nearest-centroid head and the
  centroid update became a running support mean rather than a replacement. No CIFAR stream was run
  before this digest was frozen.)
- CIFAR-10 configuration SHA-256: `f1baa299f0c9ca439c0adc1430bd5e5845541b8b6d975b9a1fb187a3fd280423`
- CIFAR-100 configuration SHA-256: `30d249aa9a78f6c82b79baf9265d08c5570a8831b4d0e3bd5e64b2611eac4a86`
- Reused CIFAR-10 source checkpoint SHA-256: `3a6a0860a979861052e8c8034394b09ec2a855ef9c153acd03eb67537268fadc`
- Reused CIFAR-100 source checkpoint SHA-256: `61831d7eceb6cbd9cf4287d018ff9f18fb19603df965a8b976a13dbf8b1901d7`
- Remote host: `gx10`
- Planned result directories: `server-v3-cifar10-sota-20260905`, `server-v3-cifar100-sota-20260905`

## Added adaptation paths

All three are independent implementations written from the published descriptions. No official
code is used, and none is presented as an exact reproduction. Each is restricted to the same
adaptation surface as the registered paths — the batch-normalization affine parameters, plus the
classifier as the fault surface — so that telemetry, cost, and fault injection stay comparable
across every path in the study.

1. `cotta`: a mean-teacher path. The student minimizes cross-entropy against a teacher
   prediction averaged over the identity view and two flip-and-shift views; the teacher is an
   exponential moving average of the student with momentum 0.999; after each step, each adaptive
   coordinate is restored to its source value independently with probability 0.01. Family:
   teacher averaging with stochastic restoration.
2. `eata`: a sample-efficient path. The entropy objective is restricted to samples below the
   0.4 log C entropy margin and to samples whose prediction vector has cosine similarity below
   0.98 with a moving average of previous batches, weighted by exp(margin - entropy). A diagonal
   Fisher anchor to the source parameters, estimated from squared gradients over the first eight
   batches, is added with weight 2000. Family: filtered entropy with an anti-forgetting anchor.
3. `t3a`: a backprop-free path. No optimizer is created and the backbone, including its
   normalization statistics, is frozen. The classifier is converted once to a nearest-centroid
   head: every row is rescaled to the mean row norm and the bias is zeroed, so that the head ranks
   classes by cosine similarity to a centroid. The source rows are the initial centroids and enter
   the running support mean with prior weight 1/0.05 = 20. Each batch contributes, per pseudo-class
   above confidence 0.5, the mean unit-normalized feature of its accepted samples with weight 1, so
   the centroid consolidates as evidence accumulates and is never replaced outright. Family:
   prototype adjustment without gradients.

## Fault injection on the added paths

The four registered fault families act on each path through its own adaptation surface, so that
a fault is neither inapplicable nor differently scaled across paths.

- Learning-rate spike: for `cotta` and `eata`, the optimizer learning rate is multiplied by 40 as
  in the registered paths; for `t3a`, which has no optimizer, the current batch enters the support
  mean with weight 40 instead of 1, so the fault inflates the influence of the perturbed batch by
  the same factor.
- State corruption: additive Gaussian noise on the mutable adaptation state, which is the
  batch-normalization affine set for `cotta` and `eata` and the classifier for `t3a`.
- Contamination and classifier-bias push act on inputs and on the classifier exactly as
  registered, and are unchanged.

## Design

Both datasets reuse the locked v2 source checkpoint rather than retraining, so the added paths
adapt the same model the registered paths adapted. The suite is otherwise identical to v2: 15
stream seeds, five development seeds, ten locked test seeds, three benign shifts, four fault
families, 60-batch streams. This yields 315 streams per dataset and 630 in total.

## Primary decisions

Declared before execution. The extension is a generalization check, not a re-estimation of the
registered result; the v2 numbers stand unchanged whatever the extension shows.

1. Replication of direction: on each dataset, the point estimate of the combined-minus-external
   event-AUPRC difference is positive on the three added paths analyzed together.
2. Replication with uncertainty: on each dataset, the clustered 95% interval for that difference
   excludes zero.
3. Per-family reporting: the same difference is reported separately for `cotta`, `eata`, and
   `t3a`, with intervals, whether or not each individually excludes zero.
4. Transfer: a monitor trained on the registered paths only, with no added-path stream in its
   training data, is evaluated on the added paths. Its improvement over external-only is
   reported as the honest out-of-family estimate.

## Analysis rules

- Estimators and thresholds are fit on development seeds only, as in v2.
- Bootstrap resampling clusters all method runs that share a seed--scenario replay.
- The extension is analyzed in its own derived directory. It does not modify, and is not pooled
  into, the registered v2 analysis that produces the manuscript's headline numbers.
- Result directories are immutable once their ledgers are written. Any correction requires a
  dated deviation note.

## Known limitations to state in the paper

- The added paths are restricted to the registered adaptation surface. Published CoTTA and EATA
  update larger parameter sets; the restriction is a deliberate comparability choice and it caps
  how much these paths can move, so their absolute accuracy is not a benchmark of the original
  methods.
- Hyperparameters are taken from the published defaults where they exist and are not tuned on
  this study. No selection was performed on any outcome.
