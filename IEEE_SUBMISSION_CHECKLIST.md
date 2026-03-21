# IEEE Submission Checklist

## Scientific Rigor

- [ ] Problem statement and novelty are explicit and differentiated from prior vGRF-from-IMU work.
- [ ] Subject-independent split protocol is clearly defined (LOSO/group-based, no leakage).
- [ ] Hyperparameters and preprocessing are fully specified (window length, step, filtering, normalization).
- [ ] Main claims are tied to fold-level statistics, not only single-trial examples.
- [ ] Omnibus test results are reported (Friedman + Kendall's W).
- [ ] Pairwise comparisons include multiplicity correction (Holm-adjusted p-values).
- [ ] Robustness claims are stress-specific (SNR, rotation, ablation, occlusion) and quantitatively supported.

## Reproducibility

- [ ] Final model artifacts and training/inference scripts are included.
- [ ] `submission_package/` artifacts are regenerated from the repository before submission.
- [ ] Figure/table numbers in manuscript match generated filenames and values.
- [ ] Random seeds are fixed for reproducible post-processing and statistical plots.
- [ ] Units are consistent and explicit in manuscript (N, ms/window, Hz, samples).

## Reporting Quality

- [ ] Accuracy-latency trade-off is shown (Pareto discussion, not accuracy alone).
- [ ] Robustness limitations are discussed where performance degrades most.
- [ ] Baselines are justified and interpreted fairly.
- [ ] Confidence intervals or dispersion measures accompany means.
- [ ] Metric definitions are unambiguous (especially percentage metrics with near-zero targets).

## Deployment and Ethics

- [ ] Latency claims correspond to actual measured per-window inference timings.
- [ ] Any hardware/software assumptions for deployment are stated.
- [ ] Data provenance, consent/ethics approvals, and privacy handling are stated if required by the journal.

## Final Packaging

- [ ] Cover letter includes novelty and practical impact in one paragraph.
- [ ] Graphical quality is publication-ready (vector PDF where possible, high-resolution PNG).
- [ ] Supplementary material references repository artifacts explicitly.
- [ ] Internal consistency pass completed (abstract, results, conclusions use same key numbers).