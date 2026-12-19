# Text tree edit distance (TTED)

TTED compares trees whose nodes contain text, such as hierarchical summaries and sentence-based mind maps. It measures the cost of editing one tree into another. Replacing a node costs the distance between the two labels’ embeddings. Inserting or deleting a node costs the distance between its label’s embedding and the embedding of an empty string. The implementation uses `edist` for both ordered and unordered tree edit distance.

## Setup

Run the examples from `code/tted` so Python imports the implementation in this directory and can find the sample data. The notebook used Python 3.10. To run the quick start in a virtual environment, install the two dependencies below. These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install edist==1.2.2 sentence-transformers==4.1.0
```

[`requirements.txt`](requirements.txt) records the broader Windows experiment environment, including the notebook and plotting packages.

## Compare two trees

The example compares a bundled reference tree with a paraphrased variant using Euclidean distance between sentence embeddings. The encoder downloads its model weights on first use.

```python
from math import dist

from sentence_transformers import SentenceTransformer

from tted.computation import text_tree_distance
from tted.tree_format import TextTree

reference = TextTree.from_json("data/tted_test/size_5/set_0/base_tree.json")
candidate = TextTree.from_json("data/tted_test/size_5/set_0/paraphrase_0.json")
model = SentenceTransformer("sentence-transformers/paraphrase-distilroberta-base-v2")

score = text_tree_distance(
    reference,
    candidate,
    encoder=model.encode,
    embedding_dist=dist,
    unordered=False,
)
print(score)
```

Lower scores indicate cheaper edits under the chosen encoder and distance function. Scores are raw edit costs. Set `unordered=False` to account for sibling order, or use the default `unordered=True` to ignore it. Set `use_context=True` to prepend ancestor labels to each node’s text before encoding. A custom encoder must accept both a list of strings and a single string. The distance function must return a nonnegative scalar for a pair of embeddings.

## JSON tree format

Use a single top-level key for the root label. Each node’s value is an object mapping child labels to their subtrees. Use `{}` for a leaf. When computing ordered distance, the loader takes sibling order from the order of the keys in the file.

```json
{
  "The study introduces a hierarchical summarization method.": {
    "The first level presents the main findings.": {},
    "Deeper levels provide supporting details.": {}
  }
}
```

## Experiments

Open [`tted_tests.ipynb`](tted_tests.ipynb) to compare TTED with the ROUGE-based baseline in [`tted/baseline.py`](tted/baseline.py). The baseline compares parent–child label pairs using ROUGE-1, ROUGE-2, and ROUGE-L. The notebook varies the encoder, embedding distance, and use of ancestor context, and compares scores for paraphrases, meaning changes, and structural rearrangements.

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab ipywidgets matplotlib numpy pandas rouge==1.0.1 tqdm
New-Item -ItemType Directory -Path ../img -Force | Out-Null
.\.venv\Scripts\python.exe -m jupyterlab tted_tests.ipynb
```

The notebook’s plotting cells save figures to `../img/`. The timing section contains commented-out cells for running the benchmark on full binary trees.

| Path | Contents |
| --- | --- |
| [`tted/computation.py`](tted/computation.py) | Embedding-based edit costs and the `text_tree_distance` function. |
| [`tted/tree_format.py`](tted/tree_format.py) | `TextTree` representation, JSON loading, and ancestor context. |
| [`data/tted_test/`](data/tted_test/) | Reference trees and variants grouped by tree size and test set. |
| [`data/tted_time_test/`](data/tted_time_test/) | Binary trees grouped by depth for timing experiments. |
| [`data/results/`](data/results/) | Saved experiment scores. |
| [`prompts/size_modification_prompt.txt`](prompts/size_modification_prompt.txt) | Prompt template for adding five nodes to an existing mind map. |
