# RAGlens

![RAGlens banner](assets/raglens-readme.svg)

RAGlens is a local tool for exploring codebases through search and
questions. It indexes source files and documentation, ranks relevant
excerpts with BM25, TF-IDF, or SPLADE, and uses local models to answer from those
excerpts. Search and answer results include file paths and exact character
spans so you can inspect the evidence.

## Getting started

Install Git and uv, then run `uv sync` from the repository root to install
the locked dependencies with Python 3.12. The default inference stack uses CPU
PyTorch on Linux. Allow several gigabytes for the environment and model cache.
Answer model weights download on the first answer that uses the model with
retrieved evidence. To use a downloaded model offline, set `HF_HUB_OFFLINE=1`.
The `--model` option also accepts a local Hugging Face model directory.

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
to search without asking the model to write an answer. Under **Explore parameters**,
choose **TF-IDF**, **BM25** (default), or **SPLADE** as the ranking algorithm.
Set **Top K ranked excerpts** to a value from 5 to 30. The default is 5.
Choose **Answer generation model** to use Qwen3 0.6B (the default),
SmolLM2 360M Instruct, IBM Granite 4.0 1B, or SmolLM2 1.7B Instruct.
Each answer displays the model that produced it.
A result or citation opens the source drawer at the relevant lines.
GitHub snapshots link to the exact imported commit. Use **Find a symbol** to look up
definitions and candidate references in Python, JavaScript, JSX, TypeScript,
and TSX.

The trash icon in the top bar removes the selected local snapshot and its index.

Add a local folder through the CLI, then use **Refresh snapshots** in the
browser. Local imports capture current edits and non-ignored new files.

```sh
uv run python -m src import_repo /path/to/checkout
```

### Deploy the demo to Vercel

The hosted demo opens one read-only [vLLM v0.10.1 snapshot](https://github.com/vllm-project/vllm/releases/tag/v0.10.1).
It supports BM25, TF-IDF, source and symbol navigation, and answers from
Qwen3-0.6B. FastAPI serves the frontend and reads the bundled SQLite index.
On the first answer in a new function instance, it downloads the verified
quantized Qwen weights into temporary storage. Subsequent answers in the same
instance reuse the weights.

```sh
make web-build
uv run python -m web.prepare_demo /tmp/raglens-demo
vercel deploy --cwd /tmp/raglens-demo
```

Use a new staging directory for each build. For subsequent deployments, link
that directory to the existing demo project. Add `--prod` for its production URL.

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

`search`, `search_dataset`, and `answer` accept `--algorithm tfidf`,
`--algorithm bm25`, or `--algorithm splade`. Use separate output paths or
directories to keep results from each run.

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
and batches generation through the selected model. The ranked results and question IDs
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

TF-IDF uses cosine similarity over term counts with smoothed document
frequencies. SPLADE encodes the question and original excerpts with NAVER's
CoCondenser EnsembleDistil checkpoint and scores their learned sparse vectors
with a dot product. Its first search downloads about 439 MB of model files
and encodes all chunks in the selected snapshot on CPU. TF-IDF and SPLADE save
their derived indexes for reuse with the same base index. Existing snapshots
work with all three algorithms. Standalone SPLADE searches need the original
source files at their indexed paths. Recall and latency depend on the corpus.

Answer models run locally, with thinking mode disabled for Qwen3. The chat
prompt asks for brief answers grounded in numbered excerpts and for exact
identifiers or values when requested. Empty retrieval returns an
insufficient-evidence message without loading the model.

## Performance analysis

```sh
uv run python -m src import_repo https://github.com/vitejs/vite --ref v6.0.0
uv run python -m benchmarks.vite
```

The Vite benchmark runs all three retrievers on the same 20 questions and
reports recall@5, first-query time, and warmed retrieval latency, including
source excerpts and line ranges. It checks `data/workspace` and then
`data/benchmarks/explorer` for the pinned snapshot. Pass `--workspace` to
use a specific workspace. Use `--algorithm bm25` (or `tfidf` or
`splade`) to run one retriever. First-query time includes any model loading
and any derived index build required for that run.

Use the same Vite snapshot to compare answer generation:

```sh
uv run python -m benchmarks.vite_generation
```

The command retrieves the same BM25 Top 5 once per question for all four
models. It reports first-answer time and median and p95 warm answer times.
The JSON report at `data/output/benchmarks/vite-generation.json` contains the
generated text, ranked excerpts, excerpts included in each prompt, and
labeled source lines for manual review. Use `--model` with a Hugging Face
model ID to run one built-in model, or `--output` to choose the report path.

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
after ranking. Answer models can misread an excerpt or make unsupported claims,
so answer examples should be checked against the saved source spans.

## Resources

- [SQLite FTS5 and BM25](https://www.sqlite.org/fts5.html)
- [NAVER SPLADE checkpoint and license](https://huggingface.co/naver/splade-cocondenser-ensembledistil)
- [Python AST](https://docs.python.org/3/library/ast.html)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [uv and PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
