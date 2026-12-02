"""Measure retrieval recall using source paths and interval overlap."""

from collections.abc import Sequence

from pydantic import BaseModel

from .models import AnsweredQuestion, MinimalSource, StudentSearchResults


class ReferenceDataset(BaseModel):
    """Ground truth with answer and source fields required on every row."""

    rag_questions: list[AnsweredQuestion]


def matches(reference: MinimalSource, retrieved: MinimalSource) -> bool:
    """Check exact path equality and interval IoU of at least five percent."""
    if reference.file_path != retrieved.file_path:
        return False
    start = max(reference.first_character_index,
                retrieved.first_character_index)
    end = min(reference.last_character_index, retrieved.last_character_index)
    if end <= start:
        return False
    union = (
        max(reference.last_character_index, retrieved.last_character_index)
        - min(reference.first_character_index, retrieved.first_character_index)
    )
    return 20 * (end - start) >= union


def recall(
    results: StudentSearchResults, references: ReferenceDataset,
    cutoffs: Sequence[int],
) -> dict[int, float]:
    """Macro-average recall over questions with at least one reference."""
    by_id = {row.question_id: row.retrieved_sources
             for row in results.search_results}
    totals = dict.fromkeys(cutoffs, 0.0)
    count = 0
    for question in references.rag_questions:
        if not question.sources:
            continue
        count += 1
        candidates = by_id.get(question.question_id, [])
        for cutoff in cutoffs:
            retrieved = candidates[:cutoff]
            found = sum(
                any(matches(source, hit) for hit in retrieved)
                for source in question.sources
            )
            totals[cutoff] += found / len(question.sources)
    return {cutoff: value / count if count else 0.0
            for cutoff, value in totals.items()}
