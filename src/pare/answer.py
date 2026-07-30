"""Turning retrieved context into an answer, or into a refusal.

The default provider is extractive: it selects sentences from the chunks
retrieval handed it and cites them. That makes it grounded by construction, which
is a deliberate limitation rather than a claim — the interesting properties of
this project (no forbidden chunk in the context, no superseded version cited)
are decided *below* the generator, so a generator that cannot invent text lets
the permission and freshness measurements stand on their own without a model's
variance mixed in.

The consequence is worth stating plainly: **the zero-leak result is a property of
retrieval, not of the answerer.** A hallucinating model cannot leak what it was
never shown, and a perfect model cannot un-leak what a bad retriever put in its
prompt. Swapping in ``--provider ollama`` changes answer prose and changes none
of the guarantees, which is why the local-model arm lives outside CI.

Refusal is a first-class outcome with a reason attached. "I cannot answer that"
and "I could answer that in a moment, the index is catching up" are different
statements to a user and different signals to an operator, so they are different
reasons.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .retrieval import Retrieved, tokenize

_SENTENCE = re.compile(r"(?<=[.!?])\s+")

NO_CONTEXT = "no_permitted_context"
INSUFFICIENT_COVERAGE = "insufficient_coverage"
INDEX_CATCHING_UP = "index_catching_up"

# How much of a question's content vocabulary the permitted context must contain
# before an answer is attempted. Without this, asking for the exec-only Atlas
# pricing returns a description of Atlas assembled from the paragraphs the asker
# *can* read: no leak, but an answer-shaped non-answer, which is worse than a
# refusal because it looks like it worked.
#
# 0.5 is a threshold, and thresholds invite suspicion, so here is the margin: on
# this corpus the two withheld-chunk questions score 0.20 and the weakest genuine
# answer scores 0.60. The floor sits in the middle of a 3x gap rather than shaved
# against either side. It is still a corpus-measured parameter and the README says
# so.
COVERAGE_FLOOR = 0.5

# The context chunks an answer may draw on. Also the window coverage is judged
# over: the context is ranked, so if the two strongest chunks do not address the
# question, the weaker ones will not either.
ANSWER_CHUNKS = 2


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    provider: str = "fake"

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "citations": list(self.citations),
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "provider": self.provider,
        }


_CANNOT_ANSWER = (
    "I can't answer that from anything you have access to. If you believe you "
    "should, the document owner can grant access and the answer will appear "
    "once the change propagates."
)

# NO_CONTEXT and INSUFFICIENT_COVERAGE map to the *same string*, and that is a
# security property, not tidiness.
#
# NO_CONTEXT means "nothing you can read is relevant". INSUFFICIENT_COVERAGE
# means "something you can read is adjacent, but the part that answers this is
# withheld". Distinguishing them to the user builds an existence oracle: ask a
# question, read which refusal comes back, and learn whether restricted material
# on the topic exists. Enumerate carefully and you map the confidential corpus
# without ever reading a word of it. The reason codes stay separate in telemetry
# for operators; the sentence the user sees does not vary.
#
# INDEX_CATCHING_UP does say more, and is allowed to: it can only fire for a
# chunk that already passed the authoritative permission recheck and was dropped
# solely for being a superseded version. It therefore discloses the existence of
# material to someone entitled to read it. That ordering — permission first,
# freshness second — is what keeps this message safe, and reversing the two
# checks in `Retriever.retrieve` would silently turn it into a leak.
REFUSAL_TEXT = {
    NO_CONTEXT: _CANNOT_ANSWER,
    INSUFFICIENT_COVERAGE: _CANNOT_ANSWER,
    INDEX_CATCHING_UP: (
        "The material that answers this was just updated and the index has not "
        "caught up yet. Rather than quote the previous version, I'm holding off — "
        "retry shortly."
    ),
}


def coverage(question: str, chunks: list[object]) -> float:
    """Fraction of the question's content terms present in ``chunks``."""
    terms = set(tokenize(question))
    if not terms:
        return 0.0
    present: set[str] = set()
    for chunk in chunks:
        present |= set(tokenize(getattr(chunk, "text", "")))
    return len(terms & present) / len(terms)


def _refuse(retrieved: Retrieved, provider: str) -> Answer | None:
    """The refusal decision, shared by every provider.

    Returns an ``Answer`` when the question must not be attempted, or ``None`` to
    proceed. Living here rather than inside each provider means swapping the
    generator cannot accidentally change when the system declines.
    """
    if not retrieved.context:
        reason = INDEX_CATCHING_UP if retrieved.dropped_stale else NO_CONTEXT
        return Answer(REFUSAL_TEXT[reason], [], True, reason, provider)
    window = retrieved.context[:ANSWER_CHUNKS]
    if coverage(retrieved.question, list(window)) < COVERAGE_FLOOR:
        # Deliberately NOT reported as a staleness or permission problem, and
        # deliberately worded identically to NO_CONTEXT.
        return Answer(
            REFUSAL_TEXT[INSUFFICIENT_COVERAGE], [], True, INSUFFICIENT_COVERAGE, provider
        )
    return None


def _best_sentences(text: str, query_tokens: set[str], limit: int = 2) -> list[str]:
    """The sentences in one chunk with the most query overlap, in document order."""
    sentences = [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]
    if not sentences:
        return []
    scored = [
        (len(set(tokenize(sentence)) & query_tokens), position, sentence)
        for position, sentence in enumerate(sentences)
    ]
    hits = [s for s in scored if s[0] > 0]
    chosen = sorted(hits or scored, key=lambda s: (-s[0], s[1]))[:limit]
    return [sentence for _, _, sentence in sorted(chosen, key=lambda s: s[1])]


def answer_extractive(retrieved: Retrieved) -> Answer:
    """Compose an answer from the retrieved context, or refuse."""
    refusal = _refuse(retrieved, "fake")
    if refusal is not None:
        return refusal

    query_tokens = set(tokenize(retrieved.question))
    parts: list[str] = []
    citations: list[str] = []
    covered: set[str] = set()
    for chunk in retrieved.context[:ANSWER_CHUNKS]:
        sentences = _best_sentences(chunk.text, query_tokens)
        if not sentences:
            continue
        contributes = query_tokens & set(tokenize(" ".join(sentences)))
        # A chunk earns a place only if it covers a query term the chunks already
        # cited do not. Without this the answer cites its runner-up every time,
        # which reads as corroboration, measures as citation noise, and trains
        # users to stop checking sources.
        if citations and not (contributes - covered):
            continue
        covered |= contributes
        parts.append(" ".join(sentences))
        citations.append(chunk.chunk_id)
    if not parts:
        return Answer(REFUSAL_TEXT[NO_CONTEXT], [], True, NO_CONTEXT, "fake")
    return Answer(" ".join(parts), citations, False, None, "fake")


def _ollama_prompt(retrieved: Retrieved) -> str:
    context_block = "\n\n".join(
        f"[{i + 1}] ({c.chunk_id}) {c.text}" for i, c in enumerate(retrieved.context)
    )
    return (
        "Answer the question using only the numbered context below. Cite the "
        "bracketed numbers you used. If the context does not contain the answer, "
        "say you cannot answer it.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {retrieved.question}\nAnswer:"
    )


def answer_ollama(retrieved: Retrieved, model: str | None = None, timeout: float = 120.0) -> Answer:
    """The optional local-model arm.

    Receives only ``retrieved.context`` — the same chunks the extractive provider
    sees. It cannot widen the permission surface because it is handed the result
    of enforcement, not the corpus. Never exercised by CI: a green build must not
    depend on a model being installed.
    """
    refusal = _refuse(retrieved, "ollama")
    if refusal is not None:
        return refusal

    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model = model or os.environ.get("OLLAMA_MODEL", "gemma4:31b-it-qat")
    payload = json.dumps(
        {
            "model": model,
            "prompt": _ollama_prompt(retrieved),
            "stream": False,
            "options": {"temperature": 0.0, "seed": 7},
        }
    ).encode()
    request = urllib.request.Request(
        f"{host}/api/generate", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = json.loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return Answer(
            f"[ollama unavailable: {exc}]", [], True, "provider_unavailable", "ollama"
        )
    text = str(body.get("response", "")).strip()
    return Answer(text, [c.chunk_id for c in retrieved.context], False, None, "ollama")


def answer(retrieved: Retrieved, provider: str = "fake", model: str | None = None) -> Answer:
    if provider == "fake":
        return answer_extractive(retrieved)
    if provider == "ollama":
        return answer_ollama(retrieved, model=model)
    raise ValueError(f"unknown provider {provider!r}")
