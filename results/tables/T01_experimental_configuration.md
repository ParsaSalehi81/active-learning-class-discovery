# T01. Experimental configuration

Primary study design and fixed settings from the analysis manifest and approved experimental protocol. All strategies share each start.

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-10, 50,000 training and 10,000 held-out images |
| Missing classes | Original IDs 0–9, one per run |
| Seeds | 81, 42, 123, 2023, 2026, 17, 314, 512, 1024, 2025 |
| Strategies | Random, Least confidence, Margin, Entropy, Greedy k-center |
| Primary runs | 500 |
| Initial labels per represented class | 20 |
| Additional labels per run | 100 |
| Labels per batch | 5 |
| Representation | Frozen ResNet-18, ImageNet V1, L2-normalized 512-D features |
| Classifier | Logistic regression, lbfgs, L2 penalty, C = 1.0 |
| Fit limits | 500 iterations, tol = 0.0001 |
| Primary outcomes | Capped completed-batch cost and nAULC |
| Bootstrap | 10,000 matched seed-block replicates, PCG64 seed 81009 |
| Intervals | 95% percentile, linear quantiles |
