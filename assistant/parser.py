"""Section-aware Markdown parser for the AZ4C HR handbook."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


_H2_RE = re.compile(r"^##\s+(.+?)\s*$")
_H3_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")
_CHAPTER_NUM_RE = re.compile(r"^(\d+)\.\s+(.+)$")
_APPENDIX_RE = re.compile(r"^Appendix\s+([A-Z]):\s+(.+)$", re.IGNORECASE)
_CROSS_REF_SEC_RE = re.compile(r"\b([A-Z]\.\d+|\d+\.\d+)\b")
_CROSS_REF_CHAP_RE = re.compile(r"\bchapter\s+(\d+)\b", re.IGNORECASE)
_ABBR_LINE_RE = re.compile(r"^-\s+([A-Za-z0-9&]+)\s*:\s*(.+)$")


@dataclass(frozen=True)
class ParsedTable:
    """Structured representation of a Markdown table."""

    headers: tuple[str, ...]
    rows: tuple[dict[str, str], ...]

    def format_rows(self) -> str:
        """Render rows as explicit 'Column=Value; ...' lines for unambiguous grounding."""
        lines = []
        for row in self.rows:
            parts = [f"{h}={row.get(h, '')}" for h in self.headers]
            lines.append("- " + "; ".join(parts))
        return "\n".join(lines)


@dataclass(frozen=True)
class Section:
    """A parsed handbook section or chapter-level introduction."""

    section_id: str
    section_title: str
    chapter_num: str
    chapter_title: str
    body: str
    tables: tuple[str, ...] = field(default_factory=tuple)
    parsed_tables: tuple[ParsedTable, ...] = field(default_factory=tuple)
    examples: tuple[str, ...] = field(default_factory=tuple)
    cross_refs: tuple[str, ...] = field(default_factory=tuple)
    is_superseded: bool = False
    is_chapter_intro: bool = False

    @property
    def heading(self) -> str:
        """Canonical section label, e.g. '4.2 Earned leave'."""
        return f"{self.section_id} {self.section_title}"


@dataclass(frozen=True)
class ParsedHandbook:
    """Structured representation of the entire employee handbook."""

    sections: tuple[Section, ...]
    by_id: dict[str, Section]
    chapter_intros: dict[str, str]
    abbreviations: dict[str, str]


def parse_markdown_table(table_md: str) -> ParsedTable | None:
    """Parse a Markdown pipe table into headers and row dictionaries."""
    lines = [ln.strip() for ln in table_md.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return None

    def _split_row(line: str) -> list[str]:
        stripped = line.strip("|")
        return [cell.strip() for cell in stripped.split("|")]

    headers = tuple(_split_row(lines[0]))
    if not headers or not any(headers):
        return None

    # Verify second line is a Markdown separator row (e.g. |---|---|)
    sep_cells = _split_row(lines[1])
    if not all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in sep_cells if c):
        return None

    rows: list[dict[str, str]] = []
    for line in lines[2:]:
        cells = _split_row(line)
        if len(cells) != len(headers):
            continue
        rows.append(dict(zip(headers, cells)))
    if not rows:
        return None
    return ParsedTable(headers=headers, rows=tuple(rows))


def _parse_tables(raw_tables: tuple[str, ...]) -> tuple[ParsedTable, ...]:
    """Parse all Markdown table blocks in a section into structured ParsedTable objects."""
    parsed = [parse_markdown_table(t) for t in raw_tables]
    return tuple(pt for pt in parsed if pt is not None)


def _extract_tables(body: str) -> tuple[str, ...]:
    """Extract contiguous Markdown table blocks from a section body."""
    tables: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        if line.lstrip().startswith("|"):
            current.append(line)
        else:
            if len(current) >= 2:
                tables.append("\n".join(current))
            current = []
    if len(current) >= 2:
        tables.append("\n".join(current))
    return tuple(tables)


def _extract_examples(body: str) -> tuple[str, ...]:
    """Extract worked examples and procedural 'How to ...' blocks."""
    examples: list[str] = []
    paragraphs = re.split(r"\n\s*\n", body.strip())
    for idx, para in enumerate(paragraphs):
        stripped = para.strip()
        if stripped.startswith("Example:") or re.match(r"^How to\b", stripped):
            if re.match(r"^How to\b", stripped) and idx + 1 < len(paragraphs):
                nxt = paragraphs[idx + 1].strip()
                if re.match(r"^\d+\.\s+", nxt):
                    examples.append(f"{stripped}\n\n{nxt}")
                    continue
            examples.append(stripped)
    return tuple(examples)


def _extract_cross_refs(body: str, own_id: str) -> tuple[str, ...]:
    """Extract referenced section IDs (e.g. '4.2') and chapter refs (e.g. 'chapter 6')."""
    refs: list[str] = []
    seen: set[str] = set()
    for match in _CROSS_REF_SEC_RE.finditer(body):
        ref = match.group(1)
        if ref != own_id and ref not in seen:
            seen.add(ref)
            refs.append(ref)
    for match in _CROSS_REF_CHAP_RE.finditer(body):
        ref = f"chapter {match.group(1)}"
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)
    return tuple(refs)


def _parse_abbreviations(body: str) -> dict[str, str]:
    """Parse Appendix B abbreviation definitions into a lowercase lookup map."""
    abbr: dict[str, str] = {}
    for line in body.splitlines():
        m = _ABBR_LINE_RE.match(line.strip())
        if not m:
            continue
        short = m.group(1).strip().lower()
        meaning = m.group(2).strip()
        # Strip trailing parenthetical section refs and period, e.g. "(4.1)."
        meaning = re.sub(r"\s*\([A-Z]?\d+\.\d+\)\.?\s*$", "", meaning)
        # For "cost to company, the annual fixed salary.", keep the core phrase too
        meaning = meaning.rstrip(".").strip()
        if short and meaning:
            abbr[short] = meaning
    return abbr


def _parse_h2_heading(raw: str) -> tuple[str, str, bool]:
    """Return (chapter_num, chapter_title, is_toc)."""
    if raw.strip().lower() == "contents":
        return ("", "Contents", True)
    m_num = _CHAPTER_NUM_RE.match(raw)
    if m_num:
        return (m_num.group(1), m_num.group(2).strip(), False)
    m_app = _APPENDIX_RE.match(raw)
    if m_app:
        return (m_app.group(1).upper(), f"Appendix {m_app.group(1).upper()}: {m_app.group(2).strip()}", False)
    return ("", raw.strip(), False)


def parse_handbook(markdown_text: str) -> ParsedHandbook:
    """Parse the handbook Markdown into chapters, sections, tables, and abbreviations."""
    lines = markdown_text.splitlines()
    sections: list[Section] = []
    chapter_intros: dict[str, str] = {}
    abbreviations: dict[str, str] = {}

    cur_chap_num = ""
    cur_chap_title = ""
    in_toc = False
    cur_sec_id: str | None = None
    cur_sec_title: str | None = None
    buf: list[str] = []

    def flush_intro() -> None:
        nonlocal buf
        text = "\n".join(buf).strip()
        buf = []
        if not text or in_toc or not cur_chap_num:
            return
        chapter_intros[cur_chap_num] = text
        intro_id = f"{cur_chap_num}.0"
        is_sup = cur_chap_num == "A"
        raw_tables = _extract_tables(text)
        sections.append(
            Section(
                section_id=intro_id,
                section_title=cur_chap_title,
                chapter_num=cur_chap_num,
                chapter_title=cur_chap_title,
                body=text,
                tables=raw_tables,
                parsed_tables=_parse_tables(raw_tables),
                examples=_extract_examples(text),
                cross_refs=_extract_cross_refs(text, intro_id),
                is_superseded=is_sup,
                is_chapter_intro=True,
            )
        )

    def flush_section() -> None:
        nonlocal buf, cur_sec_id, cur_sec_title
        if cur_sec_id is None or cur_sec_title is None:
            flush_intro()
            return
        text = "\n".join(buf).strip()
        buf = []
        is_sup = cur_chap_num == "A" or cur_sec_id.startswith("A.")
        raw_tables = _extract_tables(text)
        sec = Section(
            section_id=cur_sec_id,
            section_title=cur_sec_title,
            chapter_num=cur_chap_num,
            chapter_title=cur_chap_title,
            body=text,
            tables=raw_tables,
            parsed_tables=_parse_tables(raw_tables),
            examples=_extract_examples(text),
            cross_refs=_extract_cross_refs(text, cur_sec_id),
            is_superseded=is_sup,
            is_chapter_intro=False,
        )
        sections.append(sec)
        if cur_sec_id == "B.1":
            abbreviations.update(_parse_abbreviations(text))
        cur_sec_id = None
        cur_sec_title = None

    for line in lines:
        m_h2 = _H2_RE.match(line)
        if m_h2:
            flush_section()
            cur_chap_num, cur_chap_title, in_toc = _parse_h2_heading(m_h2.group(1))
            continue

        m_h3 = _H3_RE.match(line)
        if m_h3:
            flush_section()
            cur_sec_id = m_h3.group(1).strip()
            cur_sec_title = m_h3.group(2).strip()
            continue

        if not in_toc and cur_chap_num:
            buf.append(line)

    flush_section()

    by_id = {sec.section_id: sec for sec in sections}
    return ParsedHandbook(
        sections=tuple(sections),
        by_id=by_id,
        chapter_intros=chapter_intros,
        abbreviations=abbreviations,
    )
