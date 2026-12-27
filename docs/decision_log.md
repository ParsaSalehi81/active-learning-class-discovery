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

## Unresolved decisions

Record each resolution and rationale before using it. Update the protocol where relevant.

- **Features** — exact pretrained weights, image resizing, interpolation, input preprocessing and normalization details.
- **Classifier** — solver, convergence tolerance, iteration limit, regularization type and strength.
- **Sampling** — seed values, random stream handling, tie-breaking and within-batch ordering for equal priorities.
- **Execution** — dependency versions, Colab hardware, timing boundaries, feasibility thresholds, pilot and reduced-tier class identities, and final tier.
- **Analysis** — learning-curve integration and scaling convention, paired uncertainty estimates and aggregation across seeds and classes.
