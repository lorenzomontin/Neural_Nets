# AskClaire Contribution Proposal

**Prepared by:** Lorenzo Montin  
**Date:** December 24, 2026  
**Status:** Draft for discussion with Naveen Srivatsav  
**Proposed focus:** Reproducible dataset preparation and LoRA preparation

## 1. Proposal in one paragraph

I propose to build a **recipe-driven, testable preparation pipeline** that turns pinned source data into audited dataset splits, a machine-readable preparation report, and LoRA-ready training artifacts. The core validation and reporting logic will be dataset-agnostic, while each dataset will have its own loader and `prepare.yaml` recipe. I will start with a small public OpenAlex shard as an engineering pilot, then apply the pipeline to a dataset and recipe selected by Naveen. A Meridian retrieval benchmark and possible paper collaboration can remain a separate, later workstream.

## 2. Important scope boundary

The initial OpenAlex pilot is **not** a reproduction of Naveen's private preparation process and is **not** immediately a LoRA training dataset.

The public Meridian `openalex_topics` shard contains 4,516 category records and is approximately 704 KB. It is useful for testing ingestion, schema validation, deduplication, hashing, and reporting. Its rows do not naturally contain prompt/completion pairs, so LoRA formatting requires a separately defined task and Naveen's agreement.

The first delivery will therefore prove the engineering foundation before claiming compatibility with Naveen's exact workflow.

## 3. Problem I want to help solve

Dataset and adapter preparation often becomes difficult to reproduce because the following details live across scripts, notebooks, and manual decisions:

- Which source revision was used?
- Which rows were excluded, and why?
- How were duplicates and train/validation/test leakage handled?
- Which tokenizer and token limits were applied?
- How were the final splits and hashes produced?
- Which chat template, output schema, and loss mask were used for LoRA?
- Which evaluation result corresponds to which data and adapter revision?

My contribution would make these decisions explicit, executable, and reviewable.

## 4. Proposed contribution

### 4.1 Dataset preparation

- Pin source repositories, revisions, files, and licenses.
- Verify file sizes and SHA-256 hashes.
- Validate required columns, data types, and record contracts.
- Detect missing values, duplicate IDs, and duplicate canonical keys.
- Apply dataset-specific filtering and quality rules from a recipe.
- Support `passed`, `conditional`, `failed`, and `quarantine` outcomes where applicable.
- Check partition integrity and train/validation/test leakage when splits are created.
- Record token counts and tokenizer identity when tokenization is required.
- Produce an auditable JSON preparation report and a target-specific manifest adapter.

### 4.2 LoRA preparation

After the dataset pilot is accepted:

- Convert curated records into the required chat or structured JSON format.
- Validate strict output schemas before training.
- Check sequence lengths and prevent silent truncation.
- Verify completion-only loss masks on small examples.
- Pin the base-model revision, tokenizer, seed, and LoRA configuration.
- Prepare reproducible train and validation artifacts.
- Run a small training job when compute and data access are agreed.
- Report task-appropriate metrics, such as structured-output accuracy, Brier score, or ECE.
- Test zero-drift adapter detachment where the runtime supports it.

### 4.3 Engineering and knowledge transfer

- Python CLI repository using `uv`, Typer, pytest, and Ruff.
- Small fixture tests before implementation of each cleaning or formatting rule.
- One-command reproduction of the preparation report.
- README documentation, recipe examples, and a concise evaluation report.
- A handover session explaining the pipeline, its limitations, and how to add another dataset.

## 5. Architecture

The intended design is **dataset-agnostic core, dataset-specific recipe**:

```text
recipes/<dataset>.yaml
        ↓
Dataset-specific loader and row locator
        ↓
Normalized records
        ↓
Shared validation, cleaning, hashing, and reporting checks
        ↓
Preparation report + dataset-specific manifest writer
        ↓
Task-specific LoRA formatter and run configuration
```

The core will contain reusable checks and reporting utilities. Loaders, field mappings, quality rubrics, partition rules, tokenizers, and output schemas will remain dataset-specific.

I will keep the interfaces small and introduce abstractions only when a second concrete use case justifies them. The goal is integration-friendly software, not a universal framework built in advance.

## 6. Delivery plan

### Phase 0: Align on the actual pilot

Before implementing Naveen's dataset recipe, confirm:

1. The pilot dataset and a manageable initial slice.
2. Access to the raw inputs and current `prepare.yaml` or preparation scripts.
3. The target manifest schema and expected row counts.
4. Available compute and data-access constraints.
5. The definition of done and required evaluation metrics.

### Phase 1: OpenAlex engineering pilot

Build the first vertical slice using Meridian's public `openalex_topics` shard:

- Add `recipes/openalex_topics.yaml` with a pinned source revision.
- Download only the approximately 704 KB topics parquet and required metadata.
- Verify the input hash and expected 4,516-row count.
- Validate required fields, types, nonempty labels and definitions, and unique IDs and canonical keys.
- Write a JSON report containing source provenance, hashes, counts, errors, and warnings.
- Add fixtures for duplicate IDs, duplicate canonical keys, missing definitions, and invalid field types.

**Acceptance criterion:** one command reproduces the report from pinned public inputs, and all fixture tests pass.

**First commit message:**

```text
feat: add recipe-driven OpenAlex topic validator
```

### Phase 2: Naveen's dataset pilot

- Implement the selected dataset loader and recipe.
- Reproduce the expected preparation funnel on a small slice.
- Compare generated counts and hashes with the reference manifest.
- Add quality statuses, partition checks, leakage detection, and token accounting as required.
- Add a manifest writer for the agreed target schema.
- Document every intentional difference from Naveen's current process.

**Acceptance criterion:** the pipeline explains and reproduces the agreed reference output, or reports precise, reviewed differences.

### Phase 3: LoRA preparation pilot

- Add the task-specific record formatter.
- Validate structured outputs and completion-only loss masks.
- Generate reproducible training and validation artifacts.
- Pin the base model, tokenizer, seed, and adapter configuration.
- Run a small job on agreed compute.
- Publish an evaluation report with data revision, code revision, hardware, metrics, and limitations.

**Acceptance criterion:** another person can reproduce the same data artifacts, configuration, and evaluation result from the repository.

### Phase 4: Optional Meridian research collaboration

If Naveen and I decide to pursue the paper collaboration, my possible contribution would be:

- Independent reproduction of public Meridian release invariants.
- A known-answer OpenAlex evaluation set.
- Comparison of global dense retrieval with tier-routed local retrieval.
- Hit@k, MRR, memory, and latency measurements.
- Scaling curves, routing ablations, and error analysis.
- Assistance with evaluation writing and reproducibility materials.

Research questions, authorship expectations, publication rights, and division of work should be agreed explicitly. This phase should not delay the preparation pipeline.

## 7. Indicative four-week sequence

This sequence is adjustable after Phase 0:

| Week | Main outcome |
| --- | --- |
| 1 | OpenAlex engineering pilot, tests, report, and alignment on Naveen's dataset |
| 2 | Recipe-driven reproduction of the selected dataset preparation funnel |
| 3 | LoRA formatting, schema checks, loss-mask tests, and reproducible configuration |
| 4 | Small training run where feasible, evaluation report, documentation, and handover |

## 8. Non-goals for the first sprint

- Cleaning every document ingested by the AskClaire product.
- Building a universal framework for unknown future datasets.
- Training the full Clairvoyance E4B model.
- Downloading large model weights or embedding tables for the initial pilot.
- Claiming drop-in compatibility before reviewing Naveen's actual recipe and manifest variants.
- Starting the Meridian paper benchmark before the preparation pilot is stable.

## 9. What I need from Naveen

1. The preferred pilot dataset and initial slice.
2. The current `prepare.yaml`, preparation scripts, and representative manifest files.
3. Expected row counts, output files, and acceptance criteria.
4. Compute expectations: my Colab, Naveen's infrastructure, or a combination.
5. The target base model, LoRA configuration, and evaluation metrics.
6. For the optional Meridian collaboration: the paper draft, desired research question, and expected co-author contribution.

## 10. Definition of success

The collaboration is successful if Naveen receives:

- A working, tested preparation pipeline rather than a prototype notebook.
- Auditable data lineage from pinned source to training artifact.
- Clear quality, leakage, and schema reports.
- Reproducible LoRA-ready inputs and configuration.
- Measured evaluation results with stated limitations.
- Documentation that makes the work reusable by Naveen and visible in my engineering portfolio.

## 11. Suggested next message

> I drafted a proposal for a recipe-driven dataset and LoRA preparation pipeline. I would like to start with a small public OpenAlex shard to prove the engineering foundation, then apply it to a dataset and recipe you select. Could we confirm the pilot slice, your current `prepare.yaml`, expected outputs, compute, and evaluation criteria? I have kept the possible Meridian paper collaboration as a separate later workstream.

## 12. References

- [Meridian public dataset and methodology](https://huggingface.co/datasets/sumergoconicio/meridian)
- [Clairvoyance-2b public model and dataset manifests](https://huggingface.co/sumergoconicio/Clairvoyance-2b)
- [Clairvoyance-e4b public model](https://huggingface.co/sumergoconicio/Clairvoyance-e4b)
- [AskClaire-BE public repository](https://github.com/sumergoconicio/AskClaire-BE)

## 13. Data-use note

Review and preserve Meridian's `NOTICE` and per-shard provenance before redistributing derived artifacts. The public card identifies OpenAlex source metadata as CC0-1.0 and the combined Meridian release as CC-BY-SA-4.0, with additional source-specific terms. The initial repository should contain code, recipes, tests, and reports rather than republished dataset files.