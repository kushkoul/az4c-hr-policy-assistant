"""Hybrid lexical retriever for the parsed HR handbook."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .parser import ParsedHandbook, Section

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
        "does", "for", "from", "get", "have", "how", "i", "if", "in", "is",
        "it", "its", "many", "may", "me", "much", "my", "of", "on", "or",
        "our", "per", "the", "their", "them", "there", "this", "to", "up",
        "us", "was", "we", "what", "when", "where", "which", "who", "will",
        "with", "you", "your",
    }
)

_SECTION_ID_RE = re.compile(r"\b([A-Z]\.\d+|\d+\.\d+)\b", re.IGNORECASE)
_CURRENCY_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.&][a-z0-9]+)*")
_HR_SYNONYMS: dict[str, tuple[str, ...]] = {
    "appraisal": ("performance", "review"),
    "appraisals": ("performance", "review"),
    "resign": ("notice", "period", "resignation"),
    "resigns": ("notice", "period", "resignation"),
    "resignation": ("notice", "period"),
    "quit": ("notice", "period", "resignation"),
    "yearly": ("year", "annual"),
    "annual": ("year",),
    "doctor": ("medical", "certificate"),
    "remote": ("work", "from", "home"),
    "remotely": ("work", "from", "home"),
}


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked handbook section with transparent component scores."""

    section: Section
    score: float
    bm25_score: float = 0.0
    title_score: float = 0.0
    keyword_score: float = 0.0
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    is_cross_ref: bool = False


def normalize_query(text: str) -> str:
    """Normalize case, currency symbols, numeric commas, and punctuation."""
    s = str(text or "").lower()
    s = _CURRENCY_COMMA_RE.sub("", s)
    s = s.replace("₹", " inr ")
    s = re.sub(r"\brs\.?\s*", " inr ", s)
    return " ".join(s.split())


def _light_stem(tok: str) -> str:
    """Lightly strip common English inflectional suffixes for lexical matching."""
    if len(tok) <= 4 or tok.isdigit():
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 6:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 5:
        return tok[:-2]
    if tok.endswith("ly") and len(tok) > 5:
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 5:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
        return tok[:-1]
    return tok


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Tokenize normalized text into searchable lexical terms."""
    norm = normalize_query(text)
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens: list[str] = []
    for t in raw_tokens:
        if drop_stopwords and t in _STOPWORDS:
            continue
        if len(t) > 1 or t.isdigit():
            tokens.append(t)
            stem = _light_stem(t)
            if stem != t and stem not in _STOPWORDS:
                tokens.append(stem)
    return tokens


def expand_abbreviations(tokens: list[str], abbreviations: dict[str, str]) -> list[str]:
    """Expand Appendix B abbreviations and common HR synonyms found in query tokens."""
    expanded: list[str] = list(tokens)
    seen = set(tokens)
    for tok in tokens:
        meaning = abbreviations.get(tok)
        if meaning:
            for exp_tok in tokenize(meaning, drop_stopwords=True):
                if exp_tok not in seen:
                    seen.add(exp_tok)
                    expanded.append(exp_tok)
        for syn in _HR_SYNONYMS.get(tok, ()):
            if syn not in seen:
                seen.add(syn)
                expanded.append(syn)
    return expanded


class HandbookRetriever:
    """Hybrid lexical retriever over non-superseded handbook sections."""

    def __init__(
        self,
        handbook: ParsedHandbook,
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: float = 3.0,
    ) -> None:
        self.handbook = handbook
        self.k1 = k1
        self.b = b
        self.title_weight = title_weight

        # Metadata-based exclusion: Appendix A is never indexed for current policy retrieval.
        self.active_sections: tuple[Section, ...] = tuple(
            sec for sec in handbook.sections if not sec.is_superseded
        )

        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._title_tokens: list[set[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for sec in self.active_sections:
            title_toks = tokenize(f"{sec.section_id} {sec.section_title} {sec.chapter_title}")
            body_toks = tokenize(sec.body)
            # Weight title/ID tokens higher in the BM25 term-frequency representation.
            weighted_toks = (title_toks * int(self.title_weight)) + body_toks
            tf = Counter(weighted_toks)
            self._doc_tokens.append(weighted_toks)
            self._doc_tf.append(tf)
            self._title_tokens.append(set(title_toks))
            self._doc_lens.append(len(weighted_toks))
            for term in tf:
                self._df[term] += 1

        n_docs = len(self.active_sections)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in self._df.items()
        }

    def _bm25(self, idx: int, query_terms: list[str]) -> tuple[float, list[str]]:
        tf = self._doc_tf[idx]
        dl = self._doc_lens[idx]
        score = 0.0
        matched: list[str] = []
        for term in dict.fromkeys(query_terms):
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            matched.append(term)
            idf = self._idf.get(term, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score, matched

    def _score_sections(self, query_text: str) -> list[RetrievalResult]:
        """Score all active sections for a single query or clause."""
        norm_q = normalize_query(query_text)
        base_tokens = tokenize(norm_q, drop_stopwords=True)
        if not base_tokens:
            return []

        query_terms = expand_abbreviations(base_tokens, self.handbook.abbreviations)
        explicit_ids = {m.group(1).upper() for m in _SECTION_ID_RE.finditer(query_text)}

        scored: list[RetrievalResult] = []
        for idx, sec in enumerate(self.active_sections):
            bm25_score, matched = self._bm25(idx, query_terms)

            # Exact section-ID and title matching
            title_score = 0.0
            if sec.section_id.upper() in explicit_ids:
                title_score += 12.0
            norm_title = normalize_query(sec.section_title)
            if norm_title and norm_title in norm_q:
                title_score += 6.0

            title_overlap = sum(1 for t in query_terms if t in self._title_tokens[idx])
            if title_overlap:
                title_score += 1.5 * title_overlap

            # Exact & partial keyword overlap ratio
            unique_q = set(query_terms)
            keyword_score = (len(set(matched)) / len(unique_q)) * 2.0 if unique_q else 0.0

            # Slight preference for numbered policy sections over chapter-intro summaries on ties
            intro_penalty = 0.25 if sec.is_chapter_intro else 0.0
            total = bm25_score + title_score + keyword_score - intro_penalty

            if bm25_score > 0 or title_score > 0:
                scored.append(
                    RetrievalResult(
                        section=sec,
                        score=round(total, 4),
                        bm25_score=round(bm25_score, 4),
                        title_score=round(title_score, 4),
                        keyword_score=round(keyword_score, 4),
                        matched_terms=tuple(matched),
                        is_cross_ref=False,
                    )
                )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored

    @staticmethod
    def _split_clauses(question: str) -> list[str]:
        """Split a multi-part question into clauses when ' and ' or ';' separates two substantive queries."""
        parts = [p.strip() for p in re.split(r"\s*;\s*|\s+\band\b\s+", question, flags=re.IGNORECASE) if p.strip()]
        if len(parts) < 2:
            return []
        # Only treat as multi-part if at least two clauses have >= 2 non-stopword tokens
        substantive = [p for p in parts if len(tokenize(p, drop_stopwords=True)) >= 2]
        return substantive if len(substantive) >= 2 else []

    def retrieve(
        self,
        question: str,
        top_k: int = 6,
        include_cross_refs: bool = True,
        max_cross_refs: int = 3,
    ) -> list[RetrievalResult]:
        """Rank active sections by hybrid lexical relevance and expand cross-references."""
        scored = self._score_sections(question)
        if not scored:
            return []

        clauses = self._split_clauses(question)
        if clauses:
            # Retrieve per clause and prioritize the first clause's top match at rank 1
            clause_rankings = [self._score_sections(c) for c in clauses]
            first_top = clause_rankings[0][0] if clause_rankings[0] else None
            if first_top is not None:
                merged: dict[str, RetrievalResult] = {}
                # Boost first clause's top match above the rest so multi-part citations favor part 1
                top_score = max(scored[0].score, first_top.score) + 1.0
                merged[first_top.section.section_id] = RetrievalResult(
                    section=first_top.section,
                    score=round(top_score, 4),
                    bm25_score=first_top.bm25_score,
                    title_score=first_top.title_score,
                    keyword_score=first_top.keyword_score,
                    matched_terms=first_top.matched_terms,
                    is_cross_ref=False,
                )
                for cr in clause_rankings[1:]:
                    for item in cr[:2]:
                        sid = item.section.section_id
                        if sid not in merged:
                            merged[sid] = item
                for item in scored:
                    sid = item.section.section_id
                    if sid not in merged:
                        merged[sid] = item
                scored = sorted(merged.values(), key=lambda r: r.score, reverse=True)

        top_results = scored[:top_k]

        if not include_cross_refs or not top_results:
            return top_results

        seen_ids = {r.section.section_id for r in top_results}
        extra: list[RetrievalResult] = []

        # Include chapter-intro context (e.g., Chapter 11 summary table) for retrieved sections
        for r in top_results:
            intro_id = f"{r.section.chapter_num}.0"
            if intro_id not in seen_ids and intro_id in self.handbook.by_id:
                intro_sec = self.handbook.by_id[intro_id]
                if not intro_sec.is_superseded and intro_sec.tables:
                    seen_ids.add(intro_id)
                    extra.append(
                        RetrievalResult(
                            section=intro_sec,
                            score=round(r.score * 0.5, 4),
                            is_cross_ref=True,
                        )
                    )

        # Expand 1-hop cross-references from top-3 results
        for r in top_results[:3]:
            for ref in r.section.cross_refs:
                if len(extra) >= max_cross_refs + 1:
                    break
                target_id = ref
                if ref.lower().startswith("chapter "):
                    chap_num = ref.split()[-1]
                    target_id = f"{chap_num}.0"
                sec = self.handbook.by_id.get(target_id)
                if sec and not sec.is_superseded and sec.section_id not in seen_ids:
                    seen_ids.add(sec.section_id)
                    extra.append(
                        RetrievalResult(
                            section=sec,
                            score=round(r.score * 0.4, 4),
                            is_cross_ref=True,
                        )
                    )

        return top_results + extra[: max_cross_refs + 1]
