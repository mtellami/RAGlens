"""Validated data exchanged by the index, CLI and evaluator."""

from collections.abc import Callable
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

MAX_CHUNK_SIZE = 2000


class RetrievalAlgorithm(StrEnum):
    """Identifiers shared by the HTTP API, CLI and benchmark."""

    TFIDF = "tfidf"
    BM25 = "bm25"
    SPLADE = "splade"


class ImportStage(StrEnum):
    """Repository import stages reported to the browser."""

    READING = "reading"
    INDEXING = "indexing"
    SAVING = "saving"

    def __str__(self) -> str:
        """Keep import stage messages readable in the CLI and job status."""
        return {
            self.READING: "Reading source files",
            self.INDEXING: "Building search and symbol indexes",
            self.SAVING: "Saving the repository snapshot",
        }[self]


class SpladeIndexProgress(BaseModel):
    """Completed and total excerpt counts for an active SPLADE index build."""

    completed: int
    total: int

    def __str__(self) -> str:
        return (
            f"Indexing excerpts with SPLADE… "
            f"{self.completed:,} / {self.total:,}"
        )


ProgressUpdate = str | SpladeIndexProgress
ProgressReporter = Callable[[ProgressUpdate], None]


class MinimalSource(BaseModel):
    """A half-open character interval in a corpus file."""

    file_path: str = Field(min_length=1)
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(gt=0)

    @model_validator(mode="after")
    def check_range(self) -> "MinimalSource":
        """Reject empty or reversed spans."""
        if self.last_character_index <= self.first_character_index:
            raise ValueError("a source must end after its start")
        return self


class UnansweredQuestion(BaseModel):
    """A question and its stable dataset identifier."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A reference answer with supporting source spans."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """An ordered collection of answered or unanswered questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Ranked source spans for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]

    @model_validator(mode="after")
    def check_chunk_sizes(self) -> "MinimalSearchResults":
        """Enforce the grader's maximum retrieved source length."""
        if any(
            source.last_character_index - source.first_character_index
            > MAX_CHUNK_SIZE
            for source in self.retrieved_sources
        ):
            raise ValueError("a retrieved source exceeds 2000 characters")
        return self


class MinimalAnswer(MinimalSearchResults):
    """A question, its retrieval results and its generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Search output for one or more questions."""

    search_results: list[MinimalSearchResults]
    k: int = Field(ge=0)


class StudentSearchResultsAndAnswer(BaseModel):
    """Answer output for one or more questions."""

    search_results: list[MinimalAnswer]
    k: int = Field(ge=0)
