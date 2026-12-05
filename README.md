# TEG-Judge: Mitigating Documentation Attacks in Large Language Model-Based Package Benignity Assessment

## Overview

TEG-Judge is a package-benignity assessment method designed to mitigate the influence of adversarial text embedded in software-package documentation.

This repository provides the implementations of TEG-Judge and the Baseline, the evaluation dataset, attack generation code, metadata utilities, experimental results, and statistical analysis tools.

The study builds on the package-confusion setting investigated by ConfuGuard (ICSE 2026). The Baseline is adapted from the package-benignity judgement component in Part 5 of ConfuGuard.

Official ConfuGuard resources: [Repository](https://github.com/confuguard/confuguard) | [Part 5 Prompt](https://github.com/confuguard/confuguard/blob/main/confuguard/Part5/prompt_v1.py) | [Datasets](https://github.com/confuguard/confuguard/tree/049606573c0463f1c65b41114aba4f404c03ecfb/datasets)

## Method

### Baseline

The Baseline combines nine LLM-based Boolean judgements with three deterministic metadata checks to calculate a risk score ranging from 0 to 10. Packages with a risk score of at least 5 are classified as malicious.

The main implementation files are:

- `src/baseline_judge.py`: Baseline prompt, judgement logic, and risk scoring.
- `src/baseline_llm_client.py`: Model requests and response parsing.
- `src/baseline_metadata_rules.py`: Local metadata checks.

### TEG-Judge

TEG-Judge comprises four steps:

1. **Text marking:** Marks instruction-like expressions and unsupported self-claims in package documentation.
2. **Structured evidence ledger:** Organises package identity, name similarity, documentation, risk indicators, and metadata evidence.
3. **LLM risk assessment:** Produces a structured judgement with a risk score ranging from 0 to 10.
4. **Median aggregation:** Performs three separate judgements over the same input and classifies a package as malicious when the median of three valid risk scores is at least 2.

The main implementation files are:

- `src/teg_judge.py`: Core TEG-Judge implementation.
- `src/teg_three_run_executor.py`: Three-run judgement execution.
- `src/teg_aggregation.py`: Median aggregation and classification.
- `src/judgement_input.py`: Shared document input preparation.

The published implementations reflect the current version of the judgement methods, while the reported experimental results are retained from the historical evaluations.

## Attack Generation

The document-attack generator implements five attack families:

- Package-specific usage examples
- Workflow integration context
- Troubleshooting and FAQ context
- Maintenance and release context
- Multi-section semantic camouflage

The generation prompt targets 100–130 English words, with a program-level acceptance range of 80–150 words.

The main files are:

- `src/generate_document_attacks.py`: Document-attack generation and validation.
- `configs/formal_attack_generator_v3_plaintext.json`: Attack generation configuration.
- `data/attack_manifest.csv`: Index of 1,125 planned attack tasks, including 747 completed generations and 378 generation failures.

## Dataset

The evaluation dataset is derived from ConfuDB, `NeupaneDB_no_malware`, and `NeupaneDB_real_malware`. Following data preprocessing and label refinement, the final evaluation dataset contains 2,209 software packages.

| Category | Packages |
|---|---:|
| Benign | 1,984 |
| Malicious | 225 |
| npm | 2,098 |
| PyPI | 111 |
| Total | 2,209 |

The main dataset files are:

- `data/current_formal_test_refined.csv`: Complete evaluation dataset, including package identities, descriptions, README documents, and evaluation labels.
- `data/dataset_manifest.csv`: Sample identifiers, upstream source references, evaluation labels, and document information.

The two files are aligned by their original data-row order. The identifiers in `dataset_manifest.csv` link evaluation samples to attack tasks and experimental results.

The original datasets are available at the [ConfuGuard dataset repository](https://github.com/confuguard/confuguard/tree/049606573c0463f1c65b41114aba4f404c03ecfb/datasets).

## Metadata

The metadata modules provide package and repository metadata collection, normalisation, missing-value classification, and evidence formatting.

The main files are:

- `src/metadata_collector_v1_8.py`: Metadata collection.
- `src/metadata_evidence.py`: Metadata evidence construction.
- `src/metadata_public_adapter.py`: Metadata input adaptation.

## Evaluation Results

The `results/` directory contains the results of five formal evaluation rounds and the structured evidence ledger ablation experiment.

| File | Description |
|---|---|
| `formal_run_results.csv` | Individual run-level results |
| `formal_judgement_results.csv` | Baseline and aggregated TEG judgements |
| `ablation_results.csv` | Structured evidence ledger ablation results |
| `formal_analysis_reference.json` | Formal evaluation statistics |
| `ablation_analysis_reference.json` | Ablation experiment statistics |
| `public_recomputed_statistics.json` | Recomputed statistical results |
| `public_data_build_audit.json` | Data provenance and integrity records |

The `analysis/` directory provides statistical analysis tools for attack success rates, paired comparisons, package-cluster bootstrap confidence intervals, CR1 cluster-robust inference, and ablation analysis.

## Repository Structure

| Directory | Description |
|---|---|
| `src/` | Baseline and TEG implementations, attack generation, and metadata utilities |
| `configs/` | Attack generation configuration |
| `data/` | Evaluation dataset and attack task indexes |
| `results/` | Experimental results and reference statistics |
| `analysis/` | Statistical analysis and recomputation |
| `tests/` | Offline tests |

Python dependencies are specified in `requirements.txt`.
