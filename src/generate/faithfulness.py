from __future__ import annotations

from dataclasses import dataclass, field

from src.index.schema import CodeChunk
from src.llm_client import LLMClient

SUPPORTED_SENTINEL = "SUPPORTED"

SYSTEM_PROMPT = (
    "You check whether an AI-generated answer is fully grounded in the given source "
    "chunks — nothing else. Do not judge whether the answer is well-written or complete, "
    "only whether every factual claim it makes is actually stated or directly implied by "
    "the chunks. If the answer explicitly says information is missing (e.g. \"the chunks "
    "don't mention this\"), that is not an unsupported claim.\n"
    f"If every claim is grounded, reply with exactly: {SUPPORTED_SENTINEL}\n"
    "Otherwise, reply with one unsupported claim per line, quoting the claim from the "
    "answer verbatim. No other text, no explanation."
)


@dataclass
class FaithfulnessResult:
    supported: bool
    unsupported_claims: list[str] = field(default_factory=list)
    # True when the LLM call itself failed — supported=True in that case (fail open,
    # same as every other LLM-backed check in this codebase), but callers that want to
    # distinguish "checked and clean" from "couldn't check" can look here.
    checked: bool = True


class FaithfulnessChecker:
    """Catches claims a generated answer makes that the retrieved chunks don't actually
    support — the thing citation parsing used to guard against before it was removed.
    Answers are free-form prose now, so this checks the whole answer against the whole
    context rather than validating per-claim citation markers."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def check(self, question: str, answer_text: str, chunks: list[CodeChunk]) -> FaithfulnessResult:
        if not answer_text.strip() or not chunks:
            return FaithfulnessResult(supported=True)

        context = "\n\n".join(
            f"[{chunk.file_path}:L{chunk.start_line}-L{chunk.end_line}]\n{chunk.code}"
            for chunk in chunks
        )
        prompt = f"Source chunks:\n{context}\n\nQuestion: {question}\n\nAnswer:\n{answer_text}"
        try:
            reply = self.llm.complete(prompt, system=SYSTEM_PROMPT).strip()
        except RuntimeError:
            return FaithfulnessResult(supported=True, checked=False)

        if not reply or reply == SUPPORTED_SENTINEL:
            return FaithfulnessResult(supported=True)
        claims = [line.strip("-•* \t") for line in reply.splitlines() if line.strip()]
        return FaithfulnessResult(supported=False, unsupported_claims=claims)


SQL_SYSTEM_PROMPT = (
    "You check whether a generated SQL query actually answers the question correctly, "
    "given the database's own schema description below — nothing else. This is a "
    "correctness review, not a style review: judge whether the query's choice of "
    "table/column/aggregation/filter genuinely matches what the question asked for and "
    "what the schema description says those columns mean. Concretely look for:\n"
    "- Wrong column for the concept asked (e.g. a rate/instantaneous-reading column "
    "used where the schema says a different column holds the amount/total).\n"
    "- Wrong aggregation for the question's own wording (e.g. \"total\"/\"how much\" "
    "answered with a single reading instead of summing/aggregating across the relevant "
    "rows, when the schema says that's how a total is computed; or vice versa, an "
    "instantaneous reading summed when it shouldn't be).\n"
    "- Wrong table/device-type (e.g. inlet data used for a question that names outlet-"
    "only vocabulary, or the reverse) per the schema description's own guidance.\n"
    "- Filters that don't match the question (wrong place/device, wrong date range).\n"
    "Do not flag SQL style, formatting, or a missing LIMIT — only genuine correctness "
    "issues that would make the ANSWER wrong.\n"
    f"If the query is correct, reply with exactly: {SUPPORTED_SENTINEL}\n"
    "Otherwise, reply with one issue per line, each a short concrete sentence naming "
    "the specific problem. No other text, no explanation."
)


@dataclass
class SqlFaithfulnessResult:
    correct: bool
    issues: list[str] = field(default_factory=list)
    checked: bool = True  # False when the LLM call itself failed — fails open, same convention as FaithfulnessResult


class SqlAnswerFaithfulnessChecker:
    """The tool-calling analog of FaithfulnessChecker — for a report/SQL-agent answer
    there's no narrated answer text to check against source chunks (the table/chart is
    built directly from real query rows, never LLM-narrated), so what needs checking
    instead is whether the SQL itself actually answers the question the way the
    schema's own documented semantics say it should. Confirmed live as a real, recurring
    failure mode this session: right table, valid SQL, executes fine, but the wrong
    column/aggregation for what was actually asked (e.g. a rate column where the schema
    says a different column holds the summable amount) — a query that runs cleanly and
    still gives a wrong answer, which neither validate_sql (schema/safety only) nor a
    human skimming the result would necessarily catch without knowing the domain rules
    documented in schema_doc.

    Deliberately NOT wired into the live retry loop — this is a post-hoc, observability-
    only check (run once after an answer already exists, e.g. from the eval harness or
    on demand), not a pre-execution gate; the session already decided against adding an
    extra blocking LLM call to the generate/validate/retry path itself."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def check(self, question: str, schema_doc: str, sql: str, table: dict | None) -> SqlFaithfulnessResult:
        if not sql.strip():
            return SqlFaithfulnessResult(correct=True)
        table_preview = ""
        if table and table.get("rows"):
            cols = table["columns"]
            sample_rows = table["rows"][:5]
            table_preview = (
                "\n\nResult columns: " + ", ".join(cols) + "\nSample result rows:\n"
                + "\n".join(", ".join(str(v) for v in row) for row in sample_rows)
            )
        prompt = (
            f"Database schema:\n{schema_doc}\n\nQuestion: {question}\n\nGenerated SQL:\n{sql}{table_preview}"
        )
        try:
            reply = self.llm.complete(prompt, system=SQL_SYSTEM_PROMPT).strip()
        except RuntimeError:
            return SqlFaithfulnessResult(correct=True, checked=False)

        if not reply or reply == SUPPORTED_SENTINEL:
            return SqlFaithfulnessResult(correct=True)
        issues = [line.strip("-•* \t") for line in reply.splitlines() if line.strip()]
        return SqlFaithfulnessResult(correct=False, issues=issues)
