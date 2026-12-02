# RAGlens

![RAGlens banner](assets/raglens-readme.svg)

RAGlens is a local tool for exploring codebases through search and
questions. It indexes source files and documentation, ranks relevant
excerpts with BM25, and uses Qwen3 to answer from those excerpts. Search
and answer results include file paths and exact character spans so you
can inspect the evidence.

## Getting started

Install Git and uv, then run `uv sync` from the repository root to install
the locked dependencies with Python 3.12. The default inference stack uses CPU
PyTorch on Linux. Allow several gigabytes for the environment and model cache.
Qwen weights download on the first answer that has retrieved evidence. To use
the model offline after that download, set `HF_HUB_OFFLINE=1`. The `--model`
option also accepts a local Hugging Face model directory.

### Explore in the browser

Install Node.js 22.12 or newer with npm. Run the command below to install and
build the frontend and start the local server. Open
[RAGlens](http://127.0.0.1:8000).

```sh
make web
```

To use a different port, run `make web ARGS='--port 8080'`.

Choose **Add repository**, paste a public GitHub URL, and select
**Import and index**. You can choose a branch or tag before importing. Select
a snapshot, enter a question, and choose **Explore**. Turn on **Skip generation**
to search without asking the model to write an answer. A result or citation
opens the source drawer at the relevant lines. GitHub snapshots link to the
exact imported commit. Use **Find a symbol** to look up
definitions and candidate references in Python, JavaScript, JSX, TypeScript,
and TSX.

The trash icon in the top bar removes the selected local snapshot and its index.

Add a local folder through the CLI, then use **Refresh snapshots** in the
browser. Local imports capture current edits and non-ignored new files.

```sh
uv run python -m src import_repo /path/to/checkout
```

### Use snapshots from the CLI

```sh
uv run python -m src import_repo https://github.com/vitejs/vite --ref v6.0.0
snapshot_id=PASTE_SNAPSHOT_ID_HERE
uv run python -m src search 'Where does Vite load environment variables?' \
  --snapshot_id "$snapshot_id"
uv run python -m src answer 'Where does Vite load environment variables?' \
  --snapshot_id "$snapshot_id"
```

Snapshots live under `data/workspace/`. Pass the same `--workspace` to
`import_repo`, `serve`, and snapshot queries to use a different directory.
Each snapshot has its own index and copies of the indexed files. Reimporting
changed source creates a new snapshot. GitHub imports support public HTTPS
repositories. Imports include supported UTF-8 source and documentation files
up to 2 MiB each, with a 64 MiB total source limit.

### Use a standalone index

Use an existing local checkout or clone one with Git. This example uses
[vLLM v0.10.1](https://github.com/vllm-project/vllm/releases/tag/v0.10.1),
the repository used for the benchmark below. Skip the clone if you already
have the checkout.

```sh
mkdir -p data/raw
git clone --depth 1 --branch v0.10.1 https://github.com/vllm-project/vllm.git \
  data/raw/vllm-0.10.1

uv run python -m src index --raw_directory data/raw/vllm-0.10.1 \
  --index_directory data/processed/vllm
uv run python -m src search 'How do I configure LoRA?' --k 5 \
  --index_directory data/processed/vllm
uv run python -m src answer 'How do I configure LoRA?' --k 5 \
  --index_directory data/processed/vllm --raw_directory data/raw/vllm-0.10.1
```

The standalone indexer accepts Python, Markdown, and plain-text files. Give
each checkout its own `--index_directory` and keep its source available at
the same path for answer generation.

Single-query commands write `single.json` under `data/output/search_results/`
or `data/output/search_results_and_answer/`. Override the file with
`--output_path`. For batch use, `search_dataset` reads a question dataset,
`answer_dataset` reads saved search results, and `evaluate` compares those
results with reference source spans. Pass `-- --help` after a command to see
its options.

`make lint` runs flake8 and mypy. To run or debug a CLI command through Make,
use `make run ARGS='search LoRA --k 5'` or `make debug ARGS='search LoRA --k 5'`.
`make clean` clears development caches. Run `uv run pytest` for the offline
explorer tests.

## System architecture

The indexing, search, and answer services live in [`src/`](src/).
The browser interface lives in [`web/`](web/) and calls those same services.
FastAPI serves the React and Tailwind page built from
[`web/frontend/`](web/frontend/).

The indexer stores source coordinates and searchable tokens in SQLite.
Search joins ranked chunks to their original paths and spans. Pydantic
validates the JSON exchanged by commands. The answer generator reads the
original source spans, adds as many complete excerpts as fit in the prompt,
and batches generation through Qwen. The same ranked results and question IDs
are preserved in the answer JSON. The local evaluator compares file paths
and uses an interval intersection-over-union threshold of 0.05.

## Chunking strategy

Python files are partitioned around functions and classes using the AST.
Large classes are split around their methods, and invalid Python falls
back to line-based windows. Markdown and text use headings and paragraph
boundaries. Oversized sections use overlapping windows bounded by
`--max_chunk_size`. Chunk offsets are half-open character intervals into the
original decoded file, so Unicode characters and original line endings
retain their positions.

## Retrieval and design decisions

SQLite FTS5 provides a persistent BM25 index. The tokenizer keeps compounds
such as `kv_cache` searchable through both the compound and its components.
BM25 gives structural headings and symbols extra weight alongside the body
and path. Results with heavily overlapping spans in the same file are
suppressed to make room for other evidence. Search opens the database
read-only, and a successful rebuild replaces the previous database atomically.

Qwen runs locally with thinking mode disabled. The chat prompt asks for brief
answers grounded in numbered excerpts and for exact identifiers or values
when requested. Empty retrieval returns an insufficient-evidence message
without loading the model.

## Performance analysis

The explorer retrieved the expected span in its top five results for 15 of 20
questions on Vite v6.0.0. Docs recall@5 was 70% and code recall@5 was 80%.
Median retrieval latency was 8.1 ms, with a 10.6 ms p95 on the machine below.
The benchmark covers retrieval, including source excerpts and line ranges.

```sh
uv run python -m src import_repo https://github.com/vitejs/vite --ref v6.0.0
uv run python -m benchmarks.vite
```

Baseline results for vLLM v0.10.1 with 2,000-character chunks, measured on
a Linux machine with an Intel Core i7-8665U.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Docs | 100 | 67.0% | 85.0% | 89.0% | 91.0% |
| Code | 99 | 59.6% | 82.8% | 86.9% | 91.9% |

The full index build covered 1,969 source files and produced 25,594 chunks in
10.6 seconds. The two public searches took 16.5 seconds for docs and 21.1
seconds for code. A single batch of 200 questions, combining both public
sets and one extra smoke question, took 24.0 seconds.

With a 1,500-character limit, the local evaluator measured 88.0% docs recall@5
and 88.9% code recall@5, compared with 89.0% and 86.9% at 2,000 characters.
The default keeps the wider excerpts and the higher docs recall@5.

## Challenges faced

Parsing source structure while preserving exact offsets required keeping the
original decoded text separate from search normalization. Small structural
blocks can share the same identifiers, so overlapping results are filtered
after ranking. Qwen can still misread an excerpt or make unsupported claims,
so answer examples should be checked against the saved source spans.

## Resources

- [SQLite FTS5 and BM25](https://www.sqlite.org/fts5.html)
- [Python AST](https://docs.python.org/3/library/ast.html)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [uv and PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
