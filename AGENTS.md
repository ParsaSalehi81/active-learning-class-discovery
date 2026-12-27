# Working on missing-class discovery

Study annotation effort and classification accuracy when one CIFAR-10 class is initially absent from the labeled set.

- Read the [experimental protocol](docs/experimental_protocol.md) and [decision log](docs/decision_log.md) before changing code or study documentation. Request approval before changing approved methodology. Record resolved choices and update affected documentation together.
- Inspect Git status first. Preserve user changes, keep edits scoped and avoid unrelated cleanup.
- Follow PEP 8. Use descriptive names, typed function signatures and concise docstrings for public interfaces. Document array shapes and class mappings where ambiguity could affect results.
- Keep reusable data, feature extraction, acquisition, fitting and evaluation logic separate under `src/al_discovery/`. Keep scripts and notebooks thin.
- Drive experiments from configuration. Record effective settings, seed values, split identifiers and environment details so paired runs can be reproduced.
- Isolate hidden training labels from acquisition. Reserve test data for evaluation only. Preserve paired starts, unique queries and fixed budgets.
- Automate mathematical and behavioral checks, including scoring, pool updates, class transitions, censoring and metrics. Report commands run, actual outcomes and any checks skipped.
- Distinguish the limited 2023 record from new decisions. Never fabricate results or infer historical findings. Retain unsuccessful runs and disclose uncertainty and limitations.
