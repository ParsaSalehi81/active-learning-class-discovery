# Decision log

These decisions govern the expanded study. The [project brief](project_brief.md) records the historical scope. The [protocol](experimental_protocol.md) defines the experiment.

| ID | Decision | Status | Rationale |
| --- | --- | --- | --- |
| D001 | Expanded redevelopment | Approved | The original files were lost. A new documented design makes the study reproducible without assuming undocumented details. |
| D002 | CIFAR-10 only | Approved | Standard balanced partitions allow comparisons across missing classes on one dataset. |
| D003 | Frozen ImageNet-pretrained ResNet-18 | Approved | Fixed features isolate acquisition effects and allow reuse across rounds. |
| D004 | Multinomial logistic regression | Approved | A probabilistic classifier supports uncertainty scoring and repeated fitting on fixed embeddings. |
| D005 | Uniform random, least confidence, margin, entropy and greedy k-center | Approved | Compare three uncertainty criteria against random selection and feature-space diversity. |
| D006 | Balanced missing-class setting | Approved | Equal starting counts for nine classes control initial representation while withholding one class entirely. |
| D007 | Batch size five | Approved | Small batches limit the number of fits while retaining fine budget resolution. |
| D008 | 100 additional annotations | Approved | A common stopping point supports discovery and post-discovery comparisons at equal cost. |
| D009 | Paired experimental comparisons | Approved | Sharing initial splits within each class and seed pair reduces variation from initialization. |
| D010 | Google Colab execution environment | Approved | A shared notebook workflow supports accessible execution and pilot timing. |
| D011 | Pilot-based execution tier selection | Approved | Runtime determines feasible coverage before strategy outcomes can bias the choice. |
| D012 | Use torchvision `ResNet18_Weights.IMAGENET1K_V1` explicitly | Approved | Naming the checkpoint keeps the representation fixed if library defaults change. |
| D013 | Use the official weight inference transforms (bilinear resize to 256, center crop to 224, pixel scaling and ImageNet channel normalization) | Approved | Match the input distribution expected by the pretrained network. |
| D014 | Apply deterministic preprocessing without random augmentation to both partitions | Approved | Each image must have a consistent representation across strategies and rounds. |
| D015 | Extract in float32. Start with batches of 128 and two workers in Colab, both configurable. Use `shuffle=False`, `drop_last=False` and CUDA-aware pinned memory. | Approved | Preserve order and coverage while allowing throughput and memory use to adapt to hardware. |
| D016 | Cache L2-normalized embeddings, labels and original sample indices as NumPy arrays with JSON metadata | Approved | Reuse features across runs and audit row alignment and extraction settings. |
| D017 | Use scikit-learn multinomial logistic regression with `lbfgs`. | Approved | Optimize a joint model over observed classes and obtain probabilities for uncertainty scoring. |
| D018 | Fix L2 regularization at `C=1.0`. | Approved | Keep the inverse regularization strength consistent across strategies and rounds without tuning. |
| D019 | Set `max_iter=500` and `tol=1e-4`. | Approved | Apply the same iteration limit and stopping tolerance to every fit. |
| D020 | Use `fit_intercept=True`, `class_weight=None` and no further feature scaling. | Approved | Allow class offsets, give each labeled example equal weight and preserve the normalized representation. |
| D021 | Fit from scratch after each batch with `warm_start=False` and original CIFAR-10 IDs. | Approved | Avoid carrying optimizer state across rounds and preserve label meaning when a new class appears. |
| D022 | Treat `ConvergenceWarning` as a fitting failure during development and validation. | Approved | Surface incomplete optimization before downstream use and prevent silent changes to solver settings. |

## Implementation of D015 and D016

The [feature configuration](../configs/features.yaml) and [CLI](../README.md#frozen-feature-extraction) implement the approved representation. Extraction checks source labels by partition index and verifies unit L2 norms with absolute tolerance 1e-5 and zero relative tolerance to allow float32 rounding.

Cache schema 1 separates the scientific specification from execution provenance so validated arrays can move between machines. Each NumPy file has a SHA-256 digest. The writer validates a complete staged cache before replacing an earlier copy. Archive builds accept an explicit source SHA because Colab may lack Git history. These are redevelopment implementation details. Pretrained extraction and cache verification completed in Colab. Pilot timing remains pending.

## Unresolved decisions

Record each resolution and rationale before using it. Update the protocol where relevant.

- **Sampling** — seed values, random stream handling, tie-breaking and within-batch ordering for equal priorities.
- **Execution** — remaining environment versions, Colab hardware, timing boundaries, feasibility thresholds, pilot and reduced-tier class identities, and final tier.
- **Analysis** — learning-curve integration and scaling convention, paired uncertainty estimates and aggregation across seeds and classes.
