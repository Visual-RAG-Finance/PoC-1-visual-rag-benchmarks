"""Opt-in contextual unit & single-column period inheritance for E8a V3-C and V3-BC.

Operates strictly on reader-visible text on the same cited page and on top of the
fixed table reconstruction produced by ``table_reconstructor.reconstruct_page_entries``.
Never invoked by V3-A or V3-B so those baselines remain byte-for-byte unchanged.

Strict safety invariants:
- Mere proximity, document defaults, and unrelated narrative NEVER govern a table.
- Footnotes must be immediately adjacent (at most 1 blank line) AND explicitly linked
  by table-referential wording or a matching footnote marker on the table.
- Prose reporting periods may establish alignment ONLY when the governed table has
  exactly one data column and lacks any column/row period (used solely for matching;
  never inserted into answers).
- Conflicts between contextual evidence and table/cell evidence reject inheritance.
- Never expands ambiguous symbols (such as ``$``) into country ISO codes.
- Every inherited span preserves exact verbatim character offsets into ``page.body``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from src.finance.table_reconstructor import (
    ReconstructedEntry,
    ReconstructorHelpers,
    _extract_period_tokens,
    _LineSlice,
    _split_block_into_panels,
)
from src.finance.types import extract_numeric_mentions

_CAPTION_PREFIX_RE = re.compile(
    r"^\s*(?:table|schedule|exhibit|appendix|statement|summary)\s+"
    r"(?:\d+(?:[.\-]\d+)*[A-Za-z]?|[A-Z](?:[\-.\s]?\d+)?|[IVX]+)\b",
    re.IGNORECASE,
)
_CAPTION_NUMBER_STRIP_RE = re.compile(
    r"\b(?:table|schedule|exhibit|note|appendix)\s+"
    r"(?:\d+(?:[.\-]\d+)*[A-Za-z]?|[A-Z]-\d+)\b",
    re.IGNORECASE,
)
_GOVERNING_PROSE_AMOUNTS_RE = re.compile(
    r"\b(?:all\s+)?(?:monetary\s+|financial\s+)?(?:amounts?|figures?|values?|numbers?|data)\s+"
    r"(?:(?:shown|presented|reported|set\s+forth)\s+)?"
    r"(?:(?:in\s+)?(?:the\s+)?(?:following\s+|above\s+)?(?:table|tables|schedule|schedules|statement|statements|summary)\s*)?"
    r"(?:(?:below|above|herein)\s+)?"
    r"(?:are\s+)?(?:expressed|stated|presented|reported|denominated|shown|given)?\s*in\b",
    re.IGNORECASE,
)
_GOVERNING_DEICTIC_CUE_RE = re.compile(
    r"\b(?:all\s+(?:monetary\s+|financial\s+)?(?:amounts?|figures?|values?|numbers?)|"
    r"below|following\s+(?:table|schedule|summary|statement)|"
    r"in\s+the\s+(?:table|schedule|summary|statement)\s+(?:below|above)|"
    r"in\s+the\s+above\s+(?:table|schedule|summary|statement)|"
    r"in\s+this\s+(?:table|schedule|summary|statement)|"
    r"table\s+below|schedule\s+below|summary\s+below)\b",
    re.IGNORECASE,
)
_GOVERNING_TABLE_SUBJECT_RE = re.compile(
    r"\b(?:the\s+)?(?:table|schedule|summary|statement)\s+(?:below|following)\s+"
    r"(?:presents?|shows?|summarizes?|reports?|details?|sets?\s+forth)\b",
    re.IGNORECASE,
)
_FOOTNOTE_ABOVE_LINK_RE = re.compile(
    r"\b(?:in\s+the\s+table\s+above|in\s+the\s+above\s+table|"
    r"all\s+(?:monetary\s+|financial\s+)?(?:amounts?|figures?|values?)\s+(?:in\s+the\s+table\s+)?above|"
    r"(?:amounts?|figures?|values?)\s+in\s+this\s+table|"
    r"table\s+above)\b",
    re.IGNORECASE,
)
_FOOTNOTE_MARKER_START_RE = re.compile(
    r"^\s*(\*{1,2}|[†‡]|\([a-zA-Z0-9]{1,2}\)|\[\d{1,2}\]|\d{1,2}\.)\s+"
)
_ROW_MARKER_OVERRIDE_RE = re.compile(
    r"^\s*(\*{1,2}|[†‡]|\([a-zA-Z0-9]{1,2}\)|\[\d{1,2}\])\s+"
    r"(?:amounts?|figures?|items?|line\s+items?|values?|rows?)\s+"
    r"(?:marked|denoted|labeled|indicated)\s+(?:\1)\s+"
    r"(?:are\s+)?(?:expressed|stated|presented|reported|denominated|in)\b",
    re.IGNORECASE,
)
_EXCHANGE_RATE_RE = re.compile(
    r"\b(?:exchange\s+rate|spot\s+rate|converted\s+at|translated\s+at|translated\s+from|"
    r"foreign\s+exchange\s+rate)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bU\.S)(?<!\bRs)(?<!\bLtd)(?<!\bInc)(?<!\bCorp)(?<!\bCo)"
    r"(?<!\bNo)(?<!\bSt)(?<!\bK\.K)(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\d)\.(?=\s|$)|\n+"
)
_PROSE_OCR_CORRUPT_WORD_RE = re.compile(
    r"\b(?:[A-Za-z]+[0-9$!@]+[A-Za-z]+|[A-Za-z]{1,2}[01]{2,})\b"
)


@dataclass(frozen=True)
class _PageBlock:
    block_idx: int
    start_line: int
    end_line: int
    abs_start: int
    abs_end: int
    blank_lines_before: int
    blank_lines_after: int
    lines: list[_LineSlice]
    is_multi_panel: bool


@dataclass(frozen=True)
class ContextualDeclaration:
    """One verified governing contextual declaration with exact verbatim offsets."""

    kind: str  # contextual_caption | contextual_prose | contextual_footnote
    scope: str  # next_table_only | preceding_table_only
    span: str
    offsets: tuple[int, int]
    currencies: tuple[tuple[str, str], ...]
    scales: tuple[str, ...]
    periods: tuple[str, ...]
    period_span: str | None
    period_offsets: tuple[int, int] | None
    exc_per_share: bool = False
    exc_share_count: bool = False
    exc_pct_ratio: bool = False
    conflicting: bool = False
    noisy_ocr: bool = False
    linked_marker: str | None = None


def _build_page_blocks(body: str, helpers: ReconstructorHelpers) -> list[_PageBlock]:
    raw_lines = body.splitlines(keepends=True)
    raw_blocks: list[tuple[list[_LineSlice], int]] = []
    cur: list[_LineSlice] = []
    blanks_before = 0
    cursor = 0

    for line_idx, raw in enumerate(raw_lines):
        stripped_nl = raw.rstrip("\r\n")
        if stripped_nl.strip():
            cur.append(
                _LineSlice(
                    line_idx=line_idx,
                    abs_start=cursor,
                    abs_end=cursor + len(stripped_nl),
                    text=stripped_nl,
                )
            )
        else:
            if cur:
                raw_blocks.append((cur, blanks_before))
                cur = []
                blanks_before = 1
            else:
                blanks_before += 1
        cursor += len(raw)

    trailing_blanks = blanks_before
    if cur:
        raw_blocks.append((cur, blanks_before))
        trailing_blanks = 0

    blocks: list[_PageBlock] = []
    for idx, (lines, b_before) in enumerate(raw_blocks):
        b_after = raw_blocks[idx + 1][1] if idx + 1 < len(raw_blocks) else trailing_blanks
        panels = _split_block_into_panels(lines, helpers)
        blocks.append(
            _PageBlock(
                block_idx=idx,
                start_line=lines[0].line_idx,
                end_line=lines[-1].line_idx,
                abs_start=lines[0].abs_start,
                abs_end=lines[-1].abs_end,
                blank_lines_before=b_before,
                blank_lines_after=b_after,
                lines=lines,
                is_multi_panel=len(panels) > 1,
            )
        )
    return blocks


def _has_corrupt_prose_ocr(text: str, route_hint: str, helpers: ReconstructorHelpers) -> bool:
    if route_hint != "image":
        return False
    if helpers.is_noisy_ocr_line(text):
        return True
    for m in _PROSE_OCR_CORRUPT_WORD_RE.finditer(text):
        tok = m.group(0)
        if re.match(r"^(?:Q[1-4]|FY\d{2,4}|[A-Z]\d)$", tok, re.IGNORECASE):
            continue
        return True
    return False


def _has_instantiated_non_year_numbers(text: str, helpers: ReconstructorHelpers) -> bool:
    cleaned = _CAPTION_NUMBER_STRIP_RE.sub("", text)
    cleaned = re.sub(r"^\s*(?:\([0-9]{1,2}\)|\[[0-9]{1,2}\]|[0-9]{1,2}\.)\s+", "", cleaned)
    masked = helpers.mask_date_days(cleaned)
    mentions = [m for m in extract_numeric_mentions(masked) if not m["is_year_like"]]
    return bool(mentions)


def _split_sentences_verbatim(
    text: str, base_abs_start: int, body: str
) -> list[tuple[str, tuple[int, int]]]:
    """Split block text into sentences preserving exact verbatim slices in ``body``."""
    out: list[tuple[str, tuple[int, int]]] = []
    pos = 0
    for m in _SENTENCE_SPLIT_RE.finditer(text):
        end = m.end() if m.group(0) == "." else m.start()
        seg = text[pos:end]
        lead = len(seg) - len(seg.lstrip())
        stripped = seg.strip()
        if stripped:
            s_abs = base_abs_start + pos + lead
            e_abs = s_abs + len(stripped)
            out.append((body[s_abs:e_abs], (s_abs, e_abs)))
        pos = m.end()
    if pos < len(text):
        seg = text[pos:]
        lead = len(seg) - len(seg.lstrip())
        stripped = seg.strip()
        if stripped:
            s_abs = base_abs_start + pos + lead
            e_abs = s_abs + len(stripped)
            out.append((body[s_abs:e_abs], (s_abs, e_abs)))
    return out


def _parse_declaration_span(
    *,
    span: str,
    offsets: tuple[int, int],
    kind: str,
    scope: str,
    route_hint: str,
    helpers: ReconstructorHelpers,
    linked_marker: str | None = None,
) -> ContextualDeclaration | None:
    """Validate and extract governing currency/scale/period/exceptions from one span."""
    norm = re.sub(r"\s+", " ", span).strip()
    if not norm or _EXCHANGE_RATE_RE.search(norm):
        return None
    if _has_instantiated_non_year_numbers(norm, helpers):
        return None

    noisy = _has_corrupt_prose_ocr(norm, route_hint, helpers)
    curs = tuple(helpers.extract_local_currencies(norm))
    scls = tuple(helpers.extract_local_scales(norm))
    period_toks = _extract_period_tokens(span, offsets[0])
    # Deduplicate periods preserving order; keep period ONLY if unambiguous single non-range period
    uniq_periods = list(dict.fromkeys(p_norm for _, p_norm, _, _, _, _ in period_toks))
    has_year_range = bool(re.search(r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)?\d{2}\b", norm))
    if len(uniq_periods) == 1 and not has_year_range:
        eff_periods: tuple[str, ...] = (uniq_periods[0],)
        p_span: str | None = period_toks[0][0]
        p_off: tuple[int, int] | None = (period_toks[0][4], period_toks[0][5])
    else:
        eff_periods = ()
        p_span = None
        p_off = None

    if not curs and not scls and not eff_periods and not noisy:
        return None

    _, cur_conflict = helpers.resolve_unique_currency(list(curs))
    scl_conflict = len(list(dict.fromkeys(scls))) > 1
    return ContextualDeclaration(
        kind=kind,
        scope=scope,
        span=span,
        offsets=offsets,
        currencies=curs,
        scales=scls,
        periods=eff_periods,
        period_span=p_span,
        period_offsets=p_off,
        exc_per_share=bool(helpers.exception_per_share_re.search(norm)),
        exc_share_count=bool(helpers.exception_share_count_re.search(norm)),
        exc_pct_ratio=bool(helpers.exception_percent_ratio_re.search(norm)),
        conflicting=cur_conflict or scl_conflict,
        noisy_ocr=noisy,
        linked_marker=linked_marker,
    )


def _extract_preceding_declaration(
    block: _PageBlock,
    body: str,
    route_hint: str,
    helpers: ReconstructorHelpers,
) -> ContextualDeclaration | None:
    """Extract a governing caption or immediately preceding prose declaration from a non-table block."""
    if block.is_multi_panel or not block.lines:
        return None
    block_text = body[block.abs_start : block.abs_end]

    # 1. Check table caption / titled unit header (e.g. "Table 4.2 — Regional Disbursements (in KHR millions)")
    for ls in reversed(block.lines):
        stripped = ls.text.strip()
        if not stripped:
            continue
        lead = len(ls.text) - len(ls.text.lstrip())
        s_off = (ls.abs_start + lead, ls.abs_start + lead + len(stripped))
        span = body[s_off[0] : s_off[1]]
        is_cap = bool(_CAPTION_PREFIX_RE.match(stripped)) and (
            "(" in stripped or bool(_GOVERNING_PROSE_AMOUNTS_RE.search(stripped))
        )
        if is_cap or helpers.is_governing_unit_header(stripped):
            decl = _parse_declaration_span(
                span=span,
                offsets=s_off,
                kind="contextual_caption",
                scope="next_table_only",
                route_hint=route_hint,
                helpers=helpers,
            )
            if decl is not None:
                return decl

    # 2. Check governing prose sentences (join wrapped lines inside paragraph first)
    # Split on sentence boundaries preserving verbatim offsets in body.
    raw_para = re.sub(r"\r?\n", " ", block_text)
    sentences = _split_sentences_verbatim(raw_para, block.abs_start, body)
    # Evaluate from nearest sentence to the table backward
    for sent_span, sent_off in reversed(sentences):
        norm = re.sub(r"\s+", " ", sent_span).strip()
        if _has_corrupt_prose_ocr(norm, route_hint, helpers):
            # If the preceding intro is OCR-damaged and resembles a governing statement,
            # return a noisy_ocr declaration so downstream stays conservative.
            if re.search(r"\b(?:in|below|table|schedule|amounts?|figures?|m1ll|th0us|am0unts?)\b", norm, re.IGNORECASE):
                return ContextualDeclaration(
                    kind="contextual_prose",
                    scope="next_table_only",
                    span=sent_span,
                    offsets=sent_off,
                    currencies=(),
                    scales=(),
                    periods=(),
                    period_span=None,
                    period_offsets=None,
                    noisy_ocr=True,
                )
        matches_amounts = bool(_GOVERNING_PROSE_AMOUNTS_RE.search(norm)) and bool(
            _GOVERNING_DEICTIC_CUE_RE.search(norm)
        )
        matches_table_subj = bool(_GOVERNING_TABLE_SUBJECT_RE.search(norm))
        if matches_amounts or matches_table_subj:
            decl = _parse_declaration_span(
                span=sent_span,
                offsets=sent_off,
                kind="contextual_prose",
                scope="next_table_only",
                route_hint=route_hint,
                helpers=helpers,
            )
            if decl is not None:
                return decl
    return None


def _extract_inline_preceding_declaration(
    lines_before_table: list[_LineSlice],
    body: str,
    route_hint: str,
    helpers: ReconstructorHelpers,
) -> ContextualDeclaration | None:
    """Check non-data lines immediately preceding table rows inside the same block."""
    if not lines_before_table:
        return None
    pseudo = _PageBlock(
        block_idx=-1,
        start_line=lines_before_table[0].line_idx,
        end_line=lines_before_table[-1].line_idx,
        abs_start=lines_before_table[0].abs_start,
        abs_end=lines_before_table[-1].abs_end,
        blank_lines_before=0,
        blank_lines_after=0,
        lines=lines_before_table,
        is_multi_panel=False,
    )
    return _extract_preceding_declaration(pseudo, body, route_hint, helpers)


def _extract_footnote_declarations(
    footnote_lines: list[_LineSlice],
    table_text_for_markers: str,
    body: str,
    route_hint: str,
    helpers: ReconstructorHelpers,
) -> tuple[ContextualDeclaration | None, set[str]]:
    """Extract linked governing footnote declaration AND row-marker currency override markers.

    Requires explicit linkage via table-referential wording OR a matching footnote marker
    already present on the table/caption/rows. Unlinked notes are strictly ignored.
    """
    governing_fn: ContextualDeclaration | None = None
    override_markers: set[str] = set()

    for ls in footnote_lines:
        stripped = ls.text.strip()
        if not stripped:
            continue
        lead = len(ls.text) - len(ls.text.lstrip())
        s_off = (ls.abs_start + lead, ls.abs_start + lead + len(stripped))
        span = body[s_off[0] : s_off[1]]

        # Check row-marker override footnote (e.g., "(a) Amounts marked (a) are denominated in EUR.")
        row_ov = _ROW_MARKER_OVERRIDE_RE.match(stripped)
        if row_ov:
            marker = row_ov.group(1)
            if marker in table_text_for_markers:
                override_markers.add(marker)
            continue

        # Check Linkage A: explicit table-referential wording ("in the table above", "table above", etc.)
        has_above_link = bool(_FOOTNOTE_ABOVE_LINK_RE.search(stripped))
        # Check Linkage B: matching footnote marker present on table/caption/header
        m_start = _FOOTNOTE_MARKER_START_RE.match(stripped)
        matched_marker: str | None = None
        if m_start:
            cand_marker = m_start.group(1)
            if cand_marker in table_text_for_markers:
                matched_marker = cand_marker

        if not has_above_link and matched_marker is None:
            continue

        # Must also express a governing unit statement (not random narrative with numbers)
        has_unit_verb = bool(
            re.search(
                r"\b(?:expressed|stated|presented|reported|denominated|shown|in)\b",
                stripped,
                re.IGNORECASE,
            )
        )
        if not has_unit_verb:
            continue

        decl = _parse_declaration_span(
            span=span,
            offsets=s_off,
            kind="contextual_footnote",
            scope="preceding_table_only",
            route_hint=route_hint,
            helpers=helpers,
            linked_marker=matched_marker,
        )
        if decl is not None and governing_fn is None:
            governing_fn = decl

    return governing_fn, override_markers


def _collect_table_groups(
    entries: list[ReconstructedEntry],
    blocks: list[_PageBlock],
) -> list[tuple[list[int], int, bool, int, int]]:
    """Group page entries into logical tables without altering V3-A/V3-B reconstruction.

    Returns list of ``(entry_indices, block_idx, is_single_col_unperioded, first_data_line, last_data_line)``.
    """
    line_to_block: dict[int, int] = {}
    for b in blocks:
        for ls in b.lines:
            line_to_block[ls.line_idx] = b.block_idx

    # 1. Reconstructed tables keyed by (panel_id, table_id)
    tbl_buckets: dict[tuple[int, int], list[int]] = {}
    prose_by_block: dict[int, list[int]] = {}
    for idx, e in enumerate(entries):
        b_idx = line_to_block.get(e.row_line_index, -1)
        if b_idx < 0:
            continue
        if e.in_table and e.table_id is not None:
            tbl_buckets.setdefault((e.panel_id, e.table_id), []).append(idx)
        else:
            prose_by_block.setdefault(b_idx, []).append(idx)

    groups: list[tuple[list[int], int, bool, int, int]] = []
    for (_pan, _tid), idxs in tbl_buckets.items():
        first_line = min(entries[i].row_line_index for i in idxs)
        last_line = max(entries[i].row_line_index for i in idxs)
        b_idx = line_to_block.get(first_line, -1)
        if b_idx < 0:
            continue
        # Check if reconstructed table has exactly 1 column and lacks periods
        col_indices = {entries[i].col_index for i in idxs if entries[i].col_index is not None}
        all_no_period = all(not entries[i].periods for i in idxs)
        is_single_unp = len(col_indices) == 1 and all_no_period
        groups.append((idxs, b_idx, is_single_unp, first_line, last_line))

    # 2. Unperioded single-column tables that fell into Case D in fixed reconstructor
    for b_idx, idxs in prose_by_block.items():
        block = blocks[b_idx]
        if block.is_multi_panel:
            continue
        # Only qualify if block has no reconstructed table already and each data line has <= 1 entry
        if any(g[1] == b_idx for g in groups):
            continue
        rows_count: dict[int, int] = {}
        for i in idxs:
            rows_count[entries[i].row_line_index] = rows_count.get(entries[i].row_line_index, 0) + 1
        # A single caption line (e.g. "Table 4.2 — ... (in KHR millions)") is NEVER a data table!
        if len(block.lines) == 1 and _CAPTION_PREFIX_RE.match(block.lines[0].text.strip()):
            continue
        all_single_val_rows = bool(rows_count) and all(cnt == 1 for cnt in rows_count.values())
        all_no_period = all(not entries[i].periods for i in idxs)
        if all_single_val_rows and all_no_period and len(block.lines) >= 2:
            first_line = min(entries[i].row_line_index for i in idxs)
            last_line = max(entries[i].row_line_index for i in idxs)
            groups.append((idxs, b_idx, True, first_line, last_line))

    groups.sort(key=lambda g: (g[1], g[3]))
    return groups


def apply_contextual_inheritance(
    *,
    body: str,
    route_hint: str,
    entries: list[ReconstructedEntry],
    helpers: ReconstructorHelpers,
) -> list[ReconstructedEntry]:
    """Attach verified same-page contextual currency, scale, and single-column period metadata.

    Returns a new list of ``ReconstructedEntry`` objects without mutating fixed table parsing
    or ever overwriting explicit cell, column, row, or table-banner evidence.
    """
    if not body.strip() or not entries:
        return entries

    blocks = _build_page_blocks(body, helpers)
    if not blocks:
        return entries

    groups = _collect_table_groups(entries, blocks)
    if not groups:
        return entries

    table_block_indices = {g[1] for g in groups}
    result = list(entries)
    consumed_preceding_blocks: set[int] = set()

    for entry_idxs, b_idx, is_single_col_unperioded, first_data_line, last_data_line in groups:
        block = blocks[b_idx]
        if block.is_multi_panel:
            # Never cross-bleed contextual prose in side-by-side multi-panel blocks.
            continue

        # --- Gather Preceding Declaration (inline before rows OR immediately preceding block) ---
        inline_before = [ls for ls in block.lines if ls.line_idx < first_data_line]
        prec_decl = _extract_inline_preceding_declaration(inline_before, body, route_hint, helpers)
        if prec_decl is None and b_idx > 0:
            prev_idx = b_idx - 1
            prev_block = blocks[prev_idx]
            if (
                prev_idx not in table_block_indices
                and prev_idx not in consumed_preceding_blocks
                and prev_block.blank_lines_after <= 1
                and not prev_block.is_multi_panel
            ):
                prec_decl = _extract_preceding_declaration(prev_block, body, route_hint, helpers)
                if prec_decl is not None:
                    # Single-table expiration: consume so Table 2 never reuses Table 1's declaration!
                    consumed_preceding_blocks.add(prev_idx)

        # --- Gather Adjacent Trailing Footnotes (at most 1 blank line after table!) ---
        table_lines_only = [ls for ls in block.lines if ls.line_idx <= last_data_line]
        table_text_for_markers = (
            body[table_lines_only[0].abs_start : table_lines_only[-1].abs_end]
            if table_lines_only
            else ""
        )
        fn_lines: list[_LineSlice] = [ls for ls in block.lines if ls.line_idx > last_data_line]
        if b_idx + 1 < len(blocks):
            next_block = blocks[b_idx + 1]
            if (
                (b_idx + 1) not in table_block_indices
                and block.blank_lines_after <= 1
                and not next_block.is_multi_panel
            ):
                fn_lines = fn_lines + next_block.lines

        fn_decl, override_markers = _extract_footnote_declarations(
            fn_lines, table_text_for_markers, body, route_hint, helpers
        )

        # Combine preceding & footnote declarations, checking for conflicts between them
        decls = [d for d in (prec_decl, fn_decl) if d is not None]
        if not decls and not override_markers:
            continue

        any_noisy = any(d.noisy_ocr for d in decls)
        any_conflicting = any(d.conflicting for d in decls)
        exc_ps = any(d.exc_per_share for d in decls)
        exc_sc = any(d.exc_share_count for d in decls)
        exc_pr = any(d.exc_pct_ratio for d in decls)

        # Resolve contextual currency across preceding + footnote declarations
        cur_decls = [d for d in decls if d.currencies]
        ctx_cur_pairs = [pair for d in cur_decls for pair in d.currencies]
        _, ctx_cur_conflict = helpers.resolve_unique_currency(ctx_cur_pairs)
        ctx_cur_decl = cur_decls[0] if (cur_decls and not ctx_cur_conflict) else None

        # Resolve contextual scale across preceding + footnote declarations
        scl_decls = [d for d in decls if d.scales]
        all_ctx_scls = list(dict.fromkeys(s for d in scl_decls for s in d.scales))
        ctx_scl_conflict = len(all_ctx_scls) > 1
        ctx_scl_decl = scl_decls[0] if (scl_decls and not ctx_scl_conflict) else None

        # Resolve contextual period (ONLY for single-column unperioded tables!)
        per_decls = [d for d in decls if d.periods]
        all_ctx_pers = list(dict.fromkeys(p for d in per_decls for p in d.periods))
        ctx_per_decl = (
            per_decls[0]
            if (is_single_col_unperioded and per_decls and len(all_ctx_pers) == 1)
            else None
        )

        # Table-wide currency conflict check against explicit table/cell currencies
        explicit_tbl_curs = [
            pair
            for i in entry_idxs
            for pair in (result[i].currencies or result[i].explicit_cell_currencies)
        ]
        table_vs_ctx_cur_conflict = False
        if ctx_cur_decl is not None and explicit_tbl_curs:
            _, table_vs_ctx_cur_conflict = helpers.resolve_unique_currency(
                list(ctx_cur_decl.currencies) + explicit_tbl_curs
            )

        # Table-wide scale conflict check against explicit table/cell scales
        explicit_tbl_scls = list(dict.fromkeys(s for i in entry_idxs for s in result[i].scales))
        table_vs_ctx_scl_conflict = bool(
            ctx_scl_decl is not None
            and explicit_tbl_scls
            and set(ctx_scl_decl.scales) != set(explicit_tbl_scls)
        )

        for i in entry_idxs:
            e = result[i]
            row_text_check = f"{e.label_span or ''} {e.evidence_span or ''}"
            row_exempted = any(mk in row_text_check for mk in override_markers)

            if any_noisy:
                result[i] = replace(e, header_noisy_ocr=True)
                continue

            if row_exempted and not e.explicit_cell_currencies:
                # Row-marker exception footnote explicitly overrides table-wide unit for this row.
                result[i] = replace(
                    e,
                    currencies=(),
                    currency_source_span=None,
                    currency_source_offsets=None,
                    header_conflicting=True,
                )
                continue

            if any_conflicting or ctx_cur_conflict or ctx_scl_conflict or table_vs_ctx_cur_conflict:
                # Reject conflicting contextual currency (and block V3-BC from bypassing the conflict!)
                if table_vs_ctx_cur_conflict or ctx_cur_conflict:
                    result[i] = replace(e, header_conflicting=True)
                continue

            eff_qclass = e.quantity_class
            if eff_qclass == "monetary" and exc_ps and helpers.per_share_context_re.search(row_text_check):
                eff_qclass = "per_share"
            elif (
                (exc_sc and helpers.count_label_re.search(row_text_check))
                or (
                    exc_pr
                    and (
                        helpers.percent_or_bps_re.search(row_text_check)
                        or helpers.ratio_or_multiple_re.search(row_text_check)
                    )
                )
            ):
                eff_qclass = "count_or_unscaled"

            if eff_qclass in ("percent", "count_or_unscaled", "ratio", "date_or_code"):
                continue

            new_curs = e.currencies
            new_cur_span = e.currency_source_span
            new_cur_off = e.currency_source_offsets
            new_cur_mode = e.contextual_currency_mode
            ctx_src_span = e.context_source_span
            ctx_src_off = e.context_source_offsets
            ctx_scope = e.context_scope

            if not new_curs and ctx_cur_decl is not None and not row_exempted:
                new_curs = ctx_cur_decl.currencies
                new_cur_span = ctx_cur_decl.span
                new_cur_off = ctx_cur_decl.offsets
                new_cur_mode = ctx_cur_decl.kind
                ctx_src_span = ctx_cur_decl.span
                ctx_src_off = ctx_cur_decl.offsets
                ctx_scope = ctx_cur_decl.scope

            new_scls = e.scales
            new_scl_span = e.scale_source_span
            new_scl_off = e.scale_source_offsets
            new_scl_mode = e.contextual_scale_mode

            if (
                eff_qclass == "monetary"
                and not new_scls
                and ctx_scl_decl is not None
                and not table_vs_ctx_scl_conflict
                and not row_exempted
            ):
                new_scls = ctx_scl_decl.scales
                new_scl_span = ctx_scl_decl.span
                new_scl_off = ctx_scl_decl.offsets
                new_scl_mode = ctx_scl_decl.kind
                if ctx_src_span is None:
                    ctx_src_span = ctx_scl_decl.span
                    ctx_src_off = ctx_scl_decl.offsets
                    ctx_scope = ctx_scl_decl.scope

            new_periods = e.periods
            new_per_span = e.period_span
            new_per_off = e.period_offsets
            new_per_mode = e.contextual_period_mode

            if is_single_col_unperioded and not new_periods and ctx_per_decl is not None:
                new_periods = ctx_per_decl.periods
                new_per_span = ctx_per_decl.period_span
                new_per_off = ctx_per_decl.period_offsets
                new_per_mode = "contextual_intro"
                if ctx_src_span is None:
                    ctx_src_span = ctx_per_decl.span
                    ctx_src_off = ctx_per_decl.offsets
                    ctx_scope = ctx_per_decl.scope

            has_gov = e.has_governing_unit_source or bool(new_curs or new_scls)
            gov_span = e.header_span or new_cur_span or new_scl_span
            gov_off = e.header_offsets or new_cur_off or new_scl_off

            result[i] = replace(
                e,
                quantity_class=eff_qclass,
                currencies=new_curs,
                scales=new_scls if eff_qclass == "monetary" else (),
                periods=new_periods,
                period_span=new_per_span,
                period_offsets=new_per_off,
                header_span=gov_span,
                header_offsets=gov_off,
                currency_source_span=new_cur_span,
                currency_source_offsets=new_cur_off,
                scale_source_span=new_scl_span if eff_qclass == "monetary" else None,
                scale_source_offsets=new_scl_off if eff_qclass == "monetary" else None,
                has_governing_unit_source=has_gov,
                contextual_currency_mode=new_cur_mode,
                contextual_scale_mode=new_scl_mode if eff_qclass == "monetary" else None,
                contextual_period_mode=new_per_mode,
                context_source_span=ctx_src_span,
                context_source_offsets=ctx_src_off,
                context_scope=ctx_scope,
            )

    return result
