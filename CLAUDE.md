# scrna-patient-representation

A standardized benchmark for patient-level prediction from single-cell RNA-seq. Read `AGENTS.md` first: it has the
environment, the commands for verifying, extending and re-running the benchmark, and the contract for adding a method.

## Rules

- Never invent a statistic, sample size, citation or DOI. Every number in a write-up comes from a file in this repo.
- Every method uses the saved splits. Anything fitted on labels is fitted inside the training folds.
- No logic that checks dataset names. No private data.
- Never commit raw data or model weights. State the source and size of a download before starting it.
- Report plainly what was and was not verified.
