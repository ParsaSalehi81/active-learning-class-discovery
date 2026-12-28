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
| D011 | Pilot-based execution tier selection | Superseded by D033 | Runtime determines feasible coverage before strategy outcomes can bias the choice. |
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
| D023 | Use target seeds `[81, 42, 123]`. | Superseded by D033 | Fix the three repetitions before comparing strategies and retain the Phase 5 seed. |
| D024 | Use extended seeds `[81, 42, 123, 2023, 2026]`. | Superseded by D033 | Expand coverage while retaining all target pairs. |
| D025 | Give every strategy identical initial labeled and unlabeled indices within each missing-class and seed pair. | Approved | Control for starting examples and preserve the Phase 5 split procedure. |
| D026 | Use separate deterministic NumPy PCG64 streams for initialization, random acquisition and tie-breaking. | Approved | Keep the starting split reproducible and isolate draws from changes in strategy order or draw counts. |
| D027 | Randomize the order of exactly equal priorities with the seeded tie-breaking stream. | Approved | Avoid systematic preference for low row IDs without affecting random acquisition. |
| D028 | Reveal training labels through an explicit annotation oracle after selection of a complete batch. | Approved | Keep hidden labels outside acquisition and give the state sole responsibility for query eligibility. |
| D029 | Update greedy k-center incrementally using retained nearest-center squared Euclidean distances. | Approved | Squaring preserves the ranking and incremental updates avoid repeating distances to previous centers. |
| D030 | Store nullable first-hit outcomes, discovery and censoring indicators, completed-batch cost and capped cost. | Approved | Charge every label in the revealing batch and distinguish late hits, unfinished histories and right-censored misses. |
| D031 | Use structured JSON run records and CSV summary tables. | Approved | Preserve ordered, nested run details and support tabular comparisons. |
| D032 | Use cat (original ID 3) and seed 81 for the computational pilot. | Approved | Fix the timing case in advance and reuse a previously checked initialization. |
| D033 | Fix the primary study at 500 runs across ten missing classes, seeds `[81, 42, 123, 2023, 2026, 17, 314, 512, 1024, 2025]` and five strategies. Keep the pilot separate. | Approved | Predetermine coverage independently of timing and performance. Supersedes D011, D023 and D024. |
| D034 | Use budget-capped completed-batch discovery cost and normalized accuracy learning-curve area as primary outcomes. Always report the unsuccessful discovery rate with capped cost. | Approved | Compare equal budgets and distinguish censoring from final-batch hits. |
| D035 | Integrate accuracy by trapezoids over actual annotation counts from zero through the full budget and divide by that budget. | Approved | Include starting performance and weight intervals by the labels consumed. |
| D036 | Estimate paired strategy-minus-random differences and 95% percentile bootstrap intervals using 10,000 replications. Resample matched seed blocks across the ten fixed classes. | Approved | Preserve pairing across strategies and classes. Implementation belongs to analysis. |
| D037 | Plot empirical discovery probability at completed budgets with all completed runs in the denominator. | Approved | Retain unsuccessful runs at every budget. |
| D038 | Validate uniform random sampling against the without-replacement discovery distribution. | Approved | Provide an independent check of sampling and batch accounting. |
| D039 | Begin with sequential CPU runs, one BLAS thread and consistent elapsed seconds from `time.perf_counter()`. | Approved | Separate run costs from shared work and limit thread variability. |
| D040 | Persist and validate a checkpoint after each completed experimental run. | Approved | Support recovery without counting partial or corrupt results. Persistence and recovery belong to the study runner. |
| D041 | Time all five strategies with cat (ID 3), seed 81 and 100 additional annotations each in a separate computational pilot. | Approved | Expand D032 into a fixed timing exercise outside the primary 500 runs. |
| D042 | Validate all [record invariants](experimental_protocol.md#validation-and-reporting) on completion and reconstruction. | Approved | Detect inconsistent histories, summaries, metrics and timings before analysis. |
| D043 | Run 10,000 independent first-discovery simulations through the production `select_random()` function. | Approved | Exercise the actual ordered sampler, eligibility updates and discovery accounting required by D038. |
| D044 | Run 1,000,000 independent negative hypergeometric simulations. | Approved | Check the same first-hit law through a separate distribution implementation with lower Monte Carlo error. |
| D045 | Use validation master seed 81007 and separate reproducible random streams. | Approved | Isolate methods and replications from execution order and study randomness. |
| D046 | Use two-sided exact binomial tests with family-wise alpha 0.01 and Bonferroni correction across both methods and 20 nonzero checkpoints each. Review raw p ≤ 0.00025. | Approved | Control family-wise error across all 40 tests despite dependence between checkpoints. |
| D047 | Preserve the validation configuration, numerical evidence, environment and diagnostic figures separately from comparative studies. | Approved | Enable independent reconstruction and keep diagnostic replications outside research coverage. |
| D048 | Investigate discrepancies without changing the approved seeds, sizes, thresholds or methods to obtain a pass. | Approved | Preserve adverse evidence and the interpretation of the prespecified tests. |
| D049 | Audit all five acquisition strategies independently through 20 synthetic acquisition rounds each. | Approved | Exercise the real engine and classifier across the entire budget, including rounds after discovery. |
| D050 | Use controlled hidden-label and held-out-data interventions at multiple checkpoints. | Approved | Detect decisions that depend on information unavailable to the learner. |
| D051 | Independently reconstruct learner transitions, discovery accounting and evaluation metrics. | Approved | Avoid circular agreement between a result and its production validator. |
| D052 | Require exact discrete identities, histories, counts and outcomes. Justify precision-aware tolerances for floating-point quantities. | Approved | Allow numerical rounding while preserving selection order and censoring distinctions. |
| D053 | Require all scientific integrity checks to pass before comparative production execution. | Approved | Investigate failures and preserve adverse evidence before running comparisons. |
| D054 | Validate mounted Google Drive using disposable synthetic studies. | Approved | Exercise the target filesystem without risking study evidence. |
| D055 | Compare recovery with uninterrupted scientific trajectories. | Approved | Matching run counts alone cannot establish equivalence. |
| D056 | Verify same-mount writer exclusion and require one production runtime. | Approved | Local contention does not establish cross-host locking. |
| D057 | Verify persisted evidence after an explicit Drive remount or fresh Colab session. | Approved | Check visibility beyond the original mount. |
| D058 | Require successful recovery validation or an independently validated alternative storage workflow before production. | Approved | A runtime loss must leave an auditable recovery path. |
| D059 | Use Google Colab CPU for comparative execution. | Approved | Keep the pilot and primary study on a common execution platform. |
| D060 | Freeze the verified numerical stack for production. | Approved | Limit variation in fitting and selection. |
| D061 | Preserve scikit-learn 1.6.1 and SciPy 1.16.3 throughout the comparison. | Approved | Keep the validated optimizer combination despite its deprecation warning. |
| D062 | Document runtime-specific versions separately from general package requirements. | Approved | Preserve development installation compatibility. |
| D063 | Require production preflight before pilot and primary execution. | Approved | Detect incompatible inputs before comparative fitting. |
| D064 | Preserve validation evidence and document its provenance in the repository. | Approved | Distinguish externally retained observations from reproducible local checks. |
| D065 | Freeze reviewed experimental source and scientific configuration before comparative execution. | Approved | Bind both studies to reviewed inputs independent of the extraction commit. |
| D066 | Fix the PCG64 bootstrap master seed at 81009. | Approved | Reproduce one shared matrix of seed draws independently of acquisition and validation. |
| D067 | Report signed paired differences in absolute units and meaningful relative improvements. | Approved | Keep the direction visible and compare with the matching aggregate random mean. Leave ratios undefined for a zero denominator. |
| D068 | Use effect estimates and 95% confidence intervals for principal inference. | Approved | Communicate magnitude and uncertainty without significance labels or further tests. |
| D069 | Report capped discovery cost with mean, sample SD, median and IQR. | Approved | Show spread and asymmetry alongside unsuccessful counts and rates. |
| D070 | Report discovery probability at all 21 annotation checkpoints. | Approved | Include zero, final-batch discoveries and all censored runs in the accounting. |
| D071 | Treat discovery and classification relationships as descriptive. | Approved | Their association alone cannot establish causation. |
| D072 | Report class-specific results and leave-one-seed-out sensitivity. | Approved | Assess heterogeneity and dependence on individual matched seeds. |
| D073 | Produce publication-quality CSV, PNG and PDF outputs. | Approved | Phase 9B supplies reproducible tables. Figures follow separately. |
| D074 | Implement analysis in tested reusable modules with thin scripts. | Approved | Keep computation independent of the command line and of experimental execution. |
| D075 | Produce eight primary figures and supplementary figures. | Approved, primary implemented in 9G.3, supplementary pending | Separate the main comparisons from supporting detail. |
| D076 | Use consistent Matplotlib publication styling. | Approved, implemented in 9G.3 | Keep visual encodings comparable across figures. |
| D077 | Export 300 DPI PNG and vector PDF figures. | Approved, implemented in 9G.3 | Support raster and scalable reproduction. |
| D078 | Estimate pooled within-class centered correlations with discovered-only and rank-based sensitivities. | Approved, implemented in 9G.2 | Describe associations within fixed classes and examine sensitivity to censoring and ranks. |
| D079 | Omit each missing class in turn for both primary contrasts. | Approved, implemented in 9G.2 | Measure the influence of each class while retaining all matched seeds. |
| D080 | Decompose recorded runtime and calculate descriptive Pareto frontiers. | Approved, implemented in 9G.2 | Compare computation with each outcome without claiming statistical superiority. |
| D081 | Render six publication-ready research tables. | Approved, implemented in 9G.3 | Present selected numerical results consistently. |
| D082 | Automate visualization with source provenance. | Approved, implemented in 9G.3 | Trace each figure to its inputs and implementation. |
| D083 | Publish curated outputs and exclude raw evidence. | Approved, pending | Keep the publication distinct from the underlying study archive. |
| D084 | Independently verify numerical results before publication. | Approved, pending | Check the actual results separately from synthetic implementation tests. |

## Implementation of D015 and D016

The [feature configuration](../configs/features.yaml) and [CLI](../README.md#frozen-feature-extraction) implement the approved representation. Extraction checks source labels by partition index and verifies unit L2 norms with absolute tolerance 1e-5 and zero relative tolerance to allow float32 rounding.

Cache schema 1 separates the scientific specification from execution provenance so validated arrays can move between machines. Each NumPy file has a SHA-256 digest. The writer validates a complete staged cache before replacing an earlier copy. Archive builds accept an explicit source SHA because Colab may lack Git history. These are redevelopment implementation details. Pretrained extraction and cache verification completed in Colab. Pilot timing remains pending.

## Phase 6 scope and prior exposure

The Phase 5 classifier diagnostic already examined the cat/81 initialization. It was separate from comparative strategy runs and does not count toward pilot coverage. Phase 6 implements paired starts, random streams, the five acquisition rules, the oracle, pool transitions and discovery accounting. Single-run metrics, execution and validated JSON records are implemented with synthetic checks. The study runner, recovery and CSV export have offline synthetic checks. Real pilot timing, primary execution and analysis remain pending.

The [acquisition implementation](experimental_protocol.md#acquisition-rules) applies D027 with a seeded permutation and stable sort for uncertainty, and uniform draws among exact distance maxima for k-center. For D029, direct float64 differences in bounded blocks avoid cancellation for nearby points. Retaining a pending proposal until both state index vectors match protects the committed geometry and allows deterministic retries after annotation failure.

## Execution planning

The earlier runtime-dependent plan considered 45, 150 or 250 comparative runs. D033 retires all three alternatives. Pilot duration informs resource planning only. The five pilot runs must remain separate from the primary study even where class, seed and strategy coincide. The study runner keeps these records in distinct directories and binds each checkpoint to its study manifest.

## Phase 6D implementation of D031, D033 and D039–D042

The [runner](../README.md#persistent-studies) executes the fixed schedule sequentially through the existing engine. A versioned manifest records effective settings, source identities, schedule and numerical environment. Each completed JSON record is published and checked independently. Resume verifies the entire stored subset against the manifest and trusted training rows before executing any missing runs. Derived tables require complete coverage. Progress, diagnostics and CSVs never establish completion.

These are persistence and validation details for the approved design. Synthetic recovery tests provide no evidence about discovery, classification performance or real pilot runtime. Colab and mounted Drive behavior still require verification.

## Phase 7A implementation of D043–D048

The [independent diagnostic](experimental_protocol.md#random-baseline-validation) implements D038. Its early stopping rule applies only to first discovery. The comparative engine still spends all 100 labels. Formal validation was pending at implementation. The Phase 7B handoff reports it complete. Phase 7B does not rerun or assess the formal simulation evidence.

## Phase 7B implementation of D049–D053

The [scientific integrity audit](scientific_integrity_audit.md) uses test-only observers, independent calculations and matched synthetic interventions. D053 is a review requirement before comparative execution. The audit changes no production controls or study parameters. Real-data integration checks remain deferred to Phase 7C.

## Phase 7E.1 implementation of D054–D065

The researcher and supervisor approved these decisions during Phases 7C–7E.
The preceding phase notes describe status at their respective handoffs.
See the [validation history](validation_summary.md) for supplied evidence,
the [runtime specification](reproducibility.md) and the [operational gate](production_readiness.md).
The final source freeze and real Colab preflight remain pending.

## Phase 9G.3 publication status

The numerical pipeline passed independent validation according to the
phase handoff. The [publication workflow](../README.md#publication-figures-and-tables)
was tested and visually reviewed on synthetic inputs. Independent verification
of the production results, production visual review and public release
remain pending. No comparative findings follow from synthetic previews.

## Unresolved decisions

Record actual production hardware, runtime observations and shared extraction costs where available. Document any proposed protocol change and obtain approval before changing the fixed design.
