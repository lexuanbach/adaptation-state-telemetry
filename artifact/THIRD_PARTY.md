# Third-party material

The MIT license in `LICENSE` covers the NeuralOps source written for this artifact. It does not relicense datasets, pretrained models, papers, or external repositories.

- CIFAR-10 and CIFAR-100 remain subject to their original terms and are downloaded at execution time. Dataset files are not part of the source release.
- `external/tta-monitor` is a local, provenance-recorded checkout of the official companion repository for Schirmer et al., *Monitoring Risks in Test-Time Adaptation*. It was inspected to establish the closest comparator's calibration structure. No source from that checkout is copied into NeuralOps, and the directory must be excluded from any NeuralOps release unless its upstream licensing permits redistribution.
- `external/confseq` is a detached checkout of ConfSeq v0.0.11 at commit `29c07072322a1defd623f6a957177e0173d32914`, the confidence-sequence dependency named by the official TTA-monitor repository. It is MIT-licensed by its upstream developers and is retained only for comparator audit; NeuralOps does not copy or invoke it in the registered primary analysis.
- Paper PDFs and bibliographic metadata remain under their publishers' or authors' terms. Citations and links do not imply redistribution permission.

Before creating a public archive, build from the source allowlist in `SOURCE_MANIFEST.sha256` and confirm that `external/`, `data/`, model checkpoints, and environment-specific credentials are absent.
