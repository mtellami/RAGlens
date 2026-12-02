*This project has been created as part of the 42 curriculum by mtellami.*

# RAGlens

## Description

RAGlens answers questions about the vLLM 0.10.1 codebase. It indexes the
supplied source and documentation, ranks source excerpts with BM25, and
passes the excerpts to a local Qwen3 model. The CLI writes JSON with exact
source locations so the supplied Moulinette can grade retrieval separately
from answer generation.

## Instructions

From the repository root, run `make install` to install the locked
dependencies with uv and Python 3.12. The default inference stack uses CPU
PyTorch on Linux. Allow several gigabytes for the environment and model cache.
Qwen weights download on the first answer that has retrieved evidence. To use
the model offline after that download, set `HF_HUB_OFFLINE=1`. The `--model`
option also accepts a local Hugging Face model directory.

Place the three assignment ZIP files in `data/starter/` and unpack them.

```sh
mkdir -p data/raw data/datasets data/grader
unzip -q data/starter/vllm-0.10.1.zip -d data/raw
unzip -q data/starter/datasets_public.zip -d data
mv data/datasets_public/public/AnsweredQuestions data/datasets/
mv data/datasets_public/public/UnansweredQuestions data/datasets/
unzip -q data/starter/moulinette.zip -d data/grader
```

Keep the `data/raw/vllm-0.10.1/` prefix when running the grader. Moulinette
compares source paths character for character. Use the Ubuntu or Fedora
executable supplied for your evaluation machine, and make it executable
with `chmod +x` if needed.

## Example usage

```sh
uv run python -m src index --max_chunk_size 2000
uv run python -m src search 'How do I configure LoRA?' --k 5
uv run python -m src answer 'How do I configure LoRA?' --k 5

dataset=dataset_docs_public.json
questions=data/datasets/UnansweredQuestions
references=data/datasets/AnsweredQuestions
results=data/output/search_results/UnansweredQuestions
answers=data/output/search_results_and_answer/UnansweredQuestions

uv run python -m src search_dataset --dataset_path "$questions/$dataset" \
  --k 10 --save_directory "$results"
uv run python -m src evaluate --student_search_results_path "$results/$dataset" \
  --dataset_path "$references/$dataset"
data/grader/moulinette-ubuntu evaluate_student_search_results \
  "$results/$dataset" "$references/$dataset" --k 10 --max_context_length 2000
uv run python -m src answer_dataset \
  --student_search_results_path "$results/$dataset" --save_directory "$answers"
```

Use `dataset_code_public.json` for the code questions. Batch output retains
the input filename. Use separate output directories for the two dataset
variants. The single-query commands write `single.json` in their respective
output directories by default. Override individual output files with
`--output_path`, the corpus with `--raw_directory`, and the index location with
`--index_directory` on commands that use them. Paths are interpreted from the
repository root. Use `--batch_size 1` to lower memory use during batch inference.

`make lint` runs flake8 and mypy with the required flags. To run or debug a CLI
command through Make, use `make run ARGS='search LoRA --k 5'` or
`make debug ARGS='search LoRA --k 5'`. `make clean` clears development caches.

## System architecture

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

Official Moulinette results with 2,000-character chunks on the supplied
public datasets, measured on a Linux machine with an Intel Core i7-8665U.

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

Parsing source structure while preserving grader offsets required keeping the
original decoded text separate from search normalization. Small structural
blocks can share the same identifiers, so overlapping results are filtered
after ranking. Qwen can still misread an excerpt or make unsupported claims,
so answer examples should be checked against the saved source spans.

## Resources

- [SQLite FTS5 and BM25](https://www.sqlite.org/fts5.html)
- [Python AST](https://docs.python.org/3/library/ast.html)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [uv and PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
- [Assignment requirements](assets/requirements.pdf)

AI assistance was used to interpret the brief, plan the pipeline, write
the Python implementation, add local regression checks, run the evaluator,
and draft this README.
