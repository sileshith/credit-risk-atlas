# Release candidate checklist

## Verified local evidence

- Raw archive SHA-256 and staging fingerprint verified, original archive preserved privately.
- Five chronological partitions, 10 original locked models, evaluation, EDA and sensitivity verified.
- Independent full-source run including extensions: 59 aggregate table comparisons, 48 exact, 11 within numerical tolerance or expected runtime/provenance metadata changes, zero failures. Same installed environment.
- Synthetic tests: 11 passed. Notebook executed and format validated, HTML exported.
- Twenty-three original figures; walkthrough presentation includes notes, source references and editable charts. The portable presentation is included as an output.
- Aggregate-only release: source, configuration, synthetic tests, executed report, figures, CSV/JSON summaries, presentation, and documentation. Private data/models, individual predictions, runtime logs, credentials, personal paths and cache directories are excluded.
- Local Git staging audit in a sanitized independent directory verified the release manifest, ignored private data/models/logs, and exercised the supplied synthetic tests.
- GitHub workflow prepared for synthetic tests and release integrity. The live workflow provides commit-specific hosted CI evidence.

## Public repository and CI

The published tree contains original implementation, aggregate evidence, documentation, and the full executed notebook and presentation. It excludes private inputs and fitted model files. The raw data must be obtained separately under its applicable terms. No additional open-source license is granted by default.

The linked GitHub Actions workflow independently installs pinned direct dependencies, executes synthetic checks, and checks the release manifest. Consult the live workflow for the status of a particular commit. Successful CI does not certify full raw-data reproducibility on a different platform.

The benchmark is a historical research artifact, not a validated lending decision service.
