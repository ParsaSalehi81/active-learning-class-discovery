# Project background

My 2023 course project compared uncertainty sampling and random selection with pretrained ResNet-18 features on CIFAR-10. One class was missing from the initial labels. I measured how many labels it took to find that class and how classification accuracy changed. The original files were lost.

For this version I tested five strategies, rotated the withheld class and repeated each comparison across ten seeds. All results in this repository come from those runs.

## Questions

1. How many labels does each strategy spend before it finds the first example of the withheld class?
2. How does test accuracy change with the same labeling budget?
3. How much does discovery cost vary by withheld class?
4. When does selecting images for diversity help compared with uncertainty sampling?

## Scope

The withheld class accounts for roughly 10% of the initial pool. This setup measures a gap in the starting labels. It does not simulate a rare event or require the model to identify unknown categories at inference time.

[Results](../results/README.md) · [Methods](experimental_protocol.md) · [References](references.md) · [Design decisions](decision_log.md)
