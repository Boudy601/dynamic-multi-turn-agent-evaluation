# Dataset Generation

This repository generates synthetic golden evaluation data for a later
multi-turn agent evaluation pipeline. It does not run the agent evaluation
itself.

## Layout

- `src/dataset_generation/`: prompt preparation and LLM-backed dataset generation
- `config/`: judge definitions and guideline aliases
- `prompts/`: prompt templates used during generation
- `data/source/`: source AB-CD dataset files
- `data/generated/`: generated JSONL datasets and failure records
- `tools/`: dataset inspection utilities
- `reports/`: generated charts and other reports

## Setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

For LLM-backed generation, put the provider API key in `.env`, for example
`GEMINI_API_KEY=...`.

## Usage

Prepare injection prompts:

```powershell
python src\dataset_generation\prepare_prompts.py
```

For Data Judges prompts, control the injection-mechanism mix with percentages
that must total 100:

```powershell
python src\dataset_generation\prepare_prompts.py `
  --mutate-sop-percentage 70 `
  --inject-ask-percentage 30
```

Generate and validate the golden dataset:

```powershell
python src\dataset_generation\generate_golden_dataset.py
```

The scripts accept CLI options for alternate input, output, model, provider,
timeout, and concurrency settings. Generated files are written to
`data/generated/` by default.

## Action Accuracy Injection Pipeline

### Summary of Changes

- **Judge & Subflow Config (`config/`):**
  - `judges_definitions.json`: expanded `action_accuracy` `scope` and structured `logic` into 8 error categories with explicit boundaries against `procedure_following` and `factual_hallucination`.
  - `subflow_actions_schema.json`: contextual action and parameter schema per subflow aligned with `guidelines.json`.
  - `subflow_branches_flat.json` & `subflow_branches_tree.json`: flat and nested decision-tree branching rules (`branched`, `linear`, `unordered_pool`) across 10 flows / 55 subflows.
  - `injection_scenarios.json`: structured `action_accuracy` injection scenarios and compatibility requirements.
- **Prompt Template (`prompts/`):**
  - `action_accuracy_injection_prompt.txt`: prompt template for `action_accuracy` error injection.
- **Pipeline Modules (`src/`):**
  - `src/dataset_generation/branch_resolver.py`: `BranchResolver` resolves subflow branches and validates trajectory compliance.
  - `src/dataset_generation/scenario_validator_action_accuracy.py`: `ScenarioValidator` validates scenario compatibility against subflow schemas and resolved action sequences.
  - `src/dataset_generation/prepare_prompts_action_accuracy.py`: loads scenarios, resolves branches, validates compatibility, and renders prompts.
  - `src/llm_client.py`: shared async LLM client wrapper.
  - `src/dataset_generation/generate_golden_dataset_action_accuracy.py`: async dataset generator with Pydantic validation.
- **Tests (`tests_acction_accuracy/`):**
  - `test_action_accuracy_injection.py` and `test_branch_aware_action_sequence.py`.

### Architecture

```mermaid
flowchart LR
    A["ABCD Source & Guidelines"] --> B["BranchResolver<br/>(subflow_branches_*.json)"]
    C["config/injection_scenarios.json<br/>& subflow_actions_schema.json"] --> D["ScenarioValidator"]
    B --> D
    D --> E["prepare_prompts_action_accuracy.py<br/>(+ action_accuracy_injection_prompt.txt)"]
    E --> F["generate_golden_dataset_action_accuracy.py<br/>(via src/llm_client.py)"]
    F --> G["data/generated/"]
```

### Run Action Accuracy Tests

```powershell
python -m pytest tests_acction_accuracy/test_action_accuracy_injection.py tests_acction_accuracy/test_branch_aware_action_sequence.py -v
```
