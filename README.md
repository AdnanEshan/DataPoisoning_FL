# Federated Learning with Data Poisoning Analysis

**Forked from**: [git-disl/DataPoisoning_FL](https://github.com/git-disl/DataPoisoning_FL)

## My Contribution

This fork extends the original federated learning security framework by implementing a **randomized data poisoning attack**. My specific contributions include:

- **Implemented label-flipping attack** in `label_flipping_attack.py`
- **Added the `replace_1_with_9_30percent` function** that randomly flips labels from '1' to '9' with 30% probability
- **Tested adversarial impact** on model performance in federated learning environments

## Project Context

This work was part of my research into adversarial robustness of distributed AI systems, exploring how randomized poisoning strategies can degrade federated learning model performance.

## Original Work

For the complete original codebase and research, please refer to the [main repository](https://github.com/git-disl/DataPoisoning_FL).
