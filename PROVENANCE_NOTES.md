# Source provenance and verification

The distribution was recovered from Hugging Face revision `ed1432c5947f4d38eb457edf9eb1edbe4986f954`. Every file listed in `artifact/DISTRIBUTION_MANIFEST.sha256` matches the recovered snapshot (4,066 files). No scientific source or output was edited during submission preparation.

The older `artifact/SOURCE_MANIFEST.sha256` matches 81 files but records earlier versions of two files:

| File | Manifest SHA-256 | Recovered snapshot SHA-256 |
|---|---|---|
| `src/neuralops/core.py` | `363700b5bd50479d75de86ceaba9287666c446001e9333d529c4a3a4252a7c60` | `5b0d677f7109fc4168af47e5fec892ab35c0cf3d841061b1f48ab5fa04221429` |
| `tests/test_core.py` | `66316346fe4bdb556d887c9c8e6996688aa1b918d9cf809a92cd030687be1bfa` | `909e7ddc428af7ee46b0129cbc75de48ffb0395c6b8810faefee7a2b40257909` |

The historical core hash is preserved by `results/server-v3-cifar10-sota-20260905/executed_core.py`, `results/server-v3-cifar100-sota-20260905/executed_core.py`, and `results/smoke-t3a2/executed_core.py`. A comparison shows that the current core adds output-baseline calibration/measurement code, including ATC and MaNo. Do not assume the current development core is the source used for every historical run; use the executed-source snapshot and ledger associated with the result directory.

The old manifest is retained unchanged as historical evidence. Its two mismatches predate the journal-formatting work and should not be interpreted as successful verification of the current core against that old freeze. The distribution manifest verifies the recovered current snapshot. Full training/experimental reproduction and unit tests were not rerun during submission preparation. Checkpoint-dependent verifiers require regenerating the excluded checkpoints. The original `check_final.sh` also expects the original manuscript directory layout, which is not included in this artifact-only repository.

Suggested integrity check from `artifact/`:

```sh
shasum -a 256 -c DISTRIBUTION_MANIFEST.sha256
```
