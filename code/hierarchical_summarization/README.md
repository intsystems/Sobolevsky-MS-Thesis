# Hierarchical summarization of scientific papers

This directory contains thesis code for generating and evaluating hierarchical summaries of scientific papers. Each summary is a tree that starts with the paper title, branches into its main findings, and adds detail at deeper levels. The evaluation compares model-generated summaries with human references and measures summary quality against the source paper at different tree depths.

## Setup

Run the commands from this directory. The evaluation notebook was run with Python 3.10. The following setup commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For generation alone, installing `openai` and `PyYAML` in the virtual environment is sufficient.

## Generate a summary

1. Save the paper as a UTF-8 Markdown or plain-text file. The script reads the text directly.
2. Copy [`config.yml`](config.yml) to `my_config.yml` and set `model` to a model ID accepted by your provider. Remove the sample `api_key` entry and set `OPENAI_API_KEY` in your environment. Replace the sample `api_base` with your provider's OpenAI-compatible base URL, or remove it to use the SDK default. Git ignores `my_config.yml`.
3. Run the generator with the input and output paths. Pass `--config` explicitly because the script defaults to `config.yaml`.

```powershell
Copy-Item config.yml my_config.yml
# Edit my_config.yml and set OPENAI_API_KEY before running the next command.
.\.venv\Scripts\python.exe generation_pipeline.py --config my_config.yml --input paper.md --output summary.json
```

The generator appends the paper text to the [generation prompt](prompts/hierarchical_single.txt), sends it to the configured endpoint, and saves the parsed JSON. If the response fails JSON parsing or structure validation, the script makes one retry with the [repair prompt](prompts/repair_hierarchical_json.txt). CLI options such as `--model`, `--temperature`, and `--max-tokens` override YAML settings. Run `generation_pipeline.py --help` with Python for the full list.

## Summary format

Use a single top-level key for the paper title. Each key below it is the text of a summary node, and its value is an object containing its children. A leaf has the value `{}`.

```json
{
  "Paper title": {
    "The paper introduces a method for organizing summaries by depth.": {
      "The first level presents the main findings.": {}
    }
  }
}
```

## Evaluate and plot results

Install JupyterLab and the notebook's extra dependencies, then open [`summary_evaluation.ipynb`](summary_evaluation.ipynb).

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab ipywidgets python-dotenv
.\.venv\Scripts\python.exe -m jupyterlab summary_evaluation.ipynb
```

Set `papers`, `authors`, and `models` in the **Experiments** section. To recompute scores, place each candidate and human reference at `maps/<paper_id>/<paper_id>_<model_or_author>.json`. Comparative evaluation needs a candidate and at least one human reference for every paper. Reference-free evaluation also needs each source document at `input/<paper_id>.md`. Git ignores `input/`, so supply the source documents when working from a fresh checkout.

| Experiment | What it measures | Additional requirements |
| --- | --- | --- |
| Comparative | Text tree edit distance (TTED), structural TTED, alignment statistics, ROUGE-1/2/L, and BERTScore against human references | The sentence encoder and BERTScore model weights are downloaded on first use. |
| SummaC | Consistency with the source document | Install `summac` and use a CUDA-enabled PyTorch environment. The notebook runs the zero-shot variant. |
| G-Eval | Coherence, consistency, fluency, relevance, and overall quality against the source document | Install `deepeval` and set `OPENAI_API_KEY` in the environment or in a local `.env` file. The evaluator defaults to `gpt-4o-mini`. |

To reuse existing results, skip the experiment's scoring cell and run its saved-score loader. Set `models` to entries with matching JSON files in [`results/stats/`](results/stats/) before loading each experiment. For example, the saved SummaC results cover `deepseek_v3` and `mapify` among the notebook's default models. For TTED component plots, use model IDs present in the loaded comparative results. Scoring cells write to `results/stats/` and plotting cells write to [`results/img/`](results/img/).

## Directory guide

| Path | Contents |
| --- | --- |
| [`generation_pipeline.py`](generation_pipeline.py) | Command-line generator for one paper at a time. |
| [`config.yml`](config.yml) and [`prompts/`](prompts/) | Example generation settings and prompt templates. |
| [`maps/`](maps/) | Human and model summary trees grouped by paper ID. |
| [`summary_evaluation.ipynb`](summary_evaluation.ipynb) and [`evaluation.py`](evaluation.py) | Experiment workflow, batch scoring, and plotting. |
| [`metrics.py`](metrics.py) and [`tted/`](tted/) | Metric implementations, text-tree parsing, and tree edit distance. |
