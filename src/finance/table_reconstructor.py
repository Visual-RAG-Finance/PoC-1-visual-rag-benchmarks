"""Deterministic table, adjacent-panel, and multi-line header reconstruction for E8a V3.

Operates strictly on reader-visible page text already supplied to the text reader.
Preserves exact verbatim character offsets into ``page.body`` for every label,
amount, period, unit header, and currency anchor. Contains zero benchmark names,
question IDs, issuer tables, or model calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable

from src.finance.types import extract_numeric_mentions, extract_periods, normalize_period

_DASH_TOKEN_RE = re.compile(r"^(?:[-–—]{1,3}|nil|n/?a)$", re.IGNORECASE)
_NOTE_HEADER_RE = re.compile(r"^(?:notes?|ref\.?)$", re.IGNORECASE)
_LABEL_COL_HEADER_RE = re.compile(
    r"^(?:line\s+items?|items?|metric|metrics|description|particulars|account|accounts|"
    r"category|categories|segment|segments|in\s+\w+)$",
    re.IGNORECASE,
)
_TABLE_TITLE_HINT_RE = re.compile(
    r"\b(?:table|schedule|statement|statements|summary|supplemental|consolidated|note\s+\d+)\b",
    re.IGNORECASE,
)
_SCOPE_CHANGE_LINE_RE = re.compile(
    r"^(?:per[\s\-]+share(?:\s+data|\s+amounts?)?|earnings\s+per\s+share|shares\s+used|"
    r"supplemental\s+data|other\s+data|ratios?|percentages?)\s*:?$",
    re.IGNORECASE,
)
_BANNER_LEADIN_RE = re.compile(
    r"(?:\b(?:in|amounts?|figures?|values?|expressed|stated|reported)\s*$|,\s*except\s*$)",
    re.IGNORECASE,
)
_PERIOD_TOKEN_RE = re.compile(
    r"\bQ[1-4]\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|\b[1-4]Q\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|\bFY\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|(?<![\d.,])(?:19\d{2}|20\d{2})(?!\d)",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_LEADING_CURRENCY_PREFIX_RE = re.compile(
    r"(?:^|\s)((?:US|S|HK|CA?|AU?|NZ|NT)?\$|[€£¥₹₩฿₫₱₦₴₪₺₽৳៛]|Rs\.?|RMB|RM|Frw|kr\.?|[A-Z]{3})\s*$"
)
_SUBCOL_UNIT_NOISE_RE = re.compile(r"^[(\[\s]*\d[\d,.\s)]*$")


@dataclass(frozen=True)
class ReconstructedEntry:
    """One verified table/panel/prose numeric entry with exact verbatim offsets."""

    evidence_id: str
    route_hint: str
    decimal: Decimal
    abs_decimal: Decimal
    is_negative: bool
    is_percent: bool
    periods: tuple[str, ...]
    currencies: tuple[tuple[str, str], ...]
    scales: tuple[str, ...]
    label_tokens: frozenset[str]
    quantity_class: str
    evidence_span: str
    evidence_offsets: tuple[int, int]
    header_span: str | None
    header_offsets: tuple[int, int] | None
    currency_source_span: str | None = None
    currency_source_offsets: tuple[int, int] | None = None
    scale_source_span: str | None = None
    scale_source_offsets: tuple[int, int] | None = None
    header_conflicting: bool = False
    header_noisy_ocr: bool = False
    has_governing_unit_source: bool = False
    # V3 structural & exact verbatim fields
    label_span: str | None = None
    label_offsets: tuple[int, int] | None = None
    amount_span: str | None = None
    amount_offsets: tuple[int, int] | None = None
    period_span: str | None = None
    period_offsets: tuple[int, int] | None = None
    subcolumn_tokens: frozenset[str] = frozenset()
    subcolumn_span: str | None = None
    subcolumn_offsets: tuple[int, int] | None = None
    explicit_cell_currencies: tuple[tuple[str, str], ...] = ()
    cell_span: str | None = None
    cell_offsets: tuple[int, int] | None = None
    in_table: bool = False
    table_id: int | None = None
    panel_id: int = 0
    scope_id: int = 0
    col_index: int | None = None
    row_index: int | None = None
    row_line_index: int = 0
    alignment_uncertain: bool = False


@dataclass(frozen=True)
class _LineSlice:
    line_idx: int
    abs_start: int
    abs_end: int
    text: str


@dataclass
class _ColHeader:
    col_index: int
    x0: int
    x1: int
    periods: tuple[str, ...]
    period_span: str | None
    period_offsets: tuple[int, int] | None
    subcolumn_tokens: frozenset[str] = frozenset()
    subcolumn_span: str | None = None
    subcolumn_offsets: tuple[int, int] | None = None
    currencies: tuple[tuple[str, str], ...] = ()
    currency_span: str | None = None
    currency_offsets: tuple[int, int] | None = None
    scales: tuple[str, ...] = ()
    scale_span: str | None = None
    scale_offsets: tuple[int, int] | None = None
    header_span: str | None = None
    header_offsets: tuple[int, int] | None = None
    noisy_ocr: bool = False


@dataclass(frozen=True)
class _RowCell:
    kind: str  # amount | dash
    x0: int
    x1: int
    raw_text: str
    abs_start: int
    abs_end: int
    amount_text: str | None = None
    amount_offsets: tuple[int, int] | None = None
    decimal: Decimal | None = None
    abs_decimal: Decimal | None = None
    is_negative: bool = False
    is_percent: bool = False
    explicit_currencies: tuple[tuple[str, str], ...] = ()
    explicit_scales: tuple[str, ...] = ()
    scale_span: str | None = None
    scale_offsets: tuple[int, int] | None = None


@dataclass(frozen=True)
class _TableBanner:
    currencies: tuple[tuple[str, str], ...] = ()
    scales: tuple[str, ...] = ()
    span: str | None = None
    offsets: tuple[int, int] | None = None
    conflicting: bool = False
    noisy: bool = False
    exc_per_share: bool = False
    exc_share_count: bool = False
    exc_pct_ratio: bool = False


@dataclass
class _PendingDataRow:
    line_slice: _LineSlice
    row_index: int
    scope_id: int
    label_text: str
    label_offsets: tuple[int, int] | None
    label_tokens: frozenset[str]
    row_qclass: str
    row_noisy: bool
    banner: _TableBanner
    cells: list[_RowCell]


@dataclass(frozen=True)
class ReconstructorHelpers:
    """Injected shared parsers from ``unit_completer`` to avoid circular imports."""

    extract_local_currencies: Callable[[str], list[tuple[str, str]]]
    resolve_unique_currency: Callable[[list[tuple[str, str]]], tuple[str | None, bool]]
    extract_local_scales: Callable[[str], list[str]]
    extract_label_tokens: Callable[[str], frozenset[str]]
    is_noisy_ocr_line: Callable[[str], bool]
    is_governing_unit_header: Callable[[str], bool]
    classify_row_or_context: Callable[..., str]
    mask_date_days: Callable[[str], str]
    split_md_cells_with_offsets: Callable[[str, int], list[tuple[str, int, int]]]
    standalone_unit_header_token_re: re.Pattern[str]
    exception_per_share_re: re.Pattern[str]
    exception_share_count_re: re.Pattern[str]
    exception_percent_ratio_re: re.Pattern[str]
    per_share_context_re: re.Pattern[str]
    count_label_re: re.Pattern[str]
    percent_or_bps_re: re.Pattern[str]
    ratio_or_multiple_re: re.Pattern[str]


def _non_range_periods(periods: list[str]) -> list[str]:
    return [p for p in periods if "-" not in p]


def _split_chunks_with_x(text: str, abs_start: int) -> list[tuple[str, int, int, int, int]]:
    """Split line by 2+ spaces or tab into ``(chunk, x0, x1, abs_s, abs_e)``."""
    chunks: list[tuple[str, int, int, int, int]] = []
    pos = 0
    length = len(text)
    while pos < length:
        while pos < length and text[pos] in " \t":
            pos += 1
        if pos >= length:
            break
        m = re.search(r" {2,}|\t", text[pos:])
        end = pos + m.start() if m else length
        chunk = text[pos:end].rstrip()
        if chunk:
            chunks.append((chunk, pos, pos + len(chunk), abs_start + pos, abs_start + pos + len(chunk)))
        pos = pos + m.end() if m else length
    return chunks


def _extract_period_tokens(text: str, abs_start: int) -> list[tuple[str, str, int, int, int, int]]:
    """Return ``(raw_span, normalized_period, x0, x1, abs_s, abs_e)`` left-to-right."""
    out: list[tuple[str, str, int, int, int, int]] = []
    for m in _PERIOD_TOKEN_RE.finditer(text):
        raw = m.group(0)
        norm = normalize_period(raw)
        if norm and "-" not in norm:
            out.append((raw, norm, m.start(), m.end(), abs_start + m.start(), abs_start + m.end()))
    return out


def _looks_like_label_and_number(text: str, helpers: ReconstructorHelpers) -> bool:
    stripped = text.strip()
    if not stripped or not re.match(r"^[A-Za-z]{2,}", stripped):
        return False
    masked = helpers.mask_date_days(stripped)
    nums = [m for m in extract_numeric_mentions(masked) if not m["is_year_like"]]
    return bool(nums)


def _split_block_into_panels(
    block: list[_LineSlice],
    helpers: ReconstructorHelpers,
) -> list[list[_LineSlice]]:
    """Segment side-by-side adjacent panels separated by a clean vertical whitespace gutter."""
    if len(block) < 2:
        return [block]
    # Never split Markdown pipe tables horizontally.
    if any("|" in ls.text for ls in block):
        return [block]

    max_len = max(len(ls.text) for ls in block)
    if max_len < 20:
        return [block]

    # Columns that are space (or beyond line end) on EVERY line in the block.
    is_space_col = [
        all(c >= len(ls.text) or ls.text[c] == " " for ls in block)
        for c in range(max_len)
    ]

    # Collect contiguous gutter intervals of width >= 4 strictly interior to the block.
    gutters: list[tuple[int, int]] = []
    c = 0
    while c < max_len:
        if is_space_col[c]:
            g0 = c
            while c < max_len and is_space_col[c]:
                c += 1
            g1 = c
            if g0 > 0 and g1 < max_len and (g1 - g0) >= 4:
                gutters.append((g0, g1))
        else:
            c += 1

    for g0, g1 in gutters:
        left_lines: list[_LineSlice] = []
        right_lines: list[_LineSlice] = []
        left_label_num = 0
        right_label_num = 0
        right_alpha_starts = 0
        both_nonempty = 0

        for ls in block:
            l_part = ls.text[: min(g0, len(ls.text))].rstrip()
            r_raw = ls.text[g1:] if len(ls.text) > g1 else ""
            r_lead = len(r_raw) - len(r_raw.lstrip(" "))
            r_part = r_raw.strip()
            if l_part and r_part:
                both_nonempty += 1
            if l_part:
                left_lines.append(
                    _LineSlice(
                        line_idx=ls.line_idx,
                        abs_start=ls.abs_start,
                        abs_end=ls.abs_start + len(l_part),
                        text=l_part,
                    )
                )
                if _looks_like_label_and_number(l_part, helpers):
                    left_label_num += 1
            if r_part:
                r_abs_s = ls.abs_start + g1 + r_lead
                right_lines.append(
                    _LineSlice(
                        line_idx=ls.line_idx,
                        abs_start=r_abs_s,
                        abs_end=r_abs_s + len(r_part),
                        text=r_part,
                    )
                )
                if re.match(r"^[A-Za-z]{2,}", r_part):
                    right_alpha_starts += 1
                if _looks_like_label_and_number(r_part, helpers):
                    right_label_num += 1

        # Require BOTH sides to have actual label+number data rows and right side
        # to have >= 2 alphabetic-leading lines (header + data row) so single-table
        # numeric columns are NEVER falsely split!
        if both_nonempty >= 2 and left_label_num >= 1 and right_label_num >= 1 and right_alpha_starts >= 2:
            return _split_block_into_panels(left_lines, helpers) + _split_block_into_panels(
                right_lines, helpers
            )

    return [block]


def _tokenize_data_row(
    ls: _LineSlice,
    body: str,
    helpers: ReconstructorHelpers,
) -> tuple[str, tuple[int, int] | None, list[_RowCell]]:
    """Extract row label (verbatim) and ordered numeric/dash cell tokens with x-spans."""
    text = ls.text
    masked = helpers.mask_date_days(text)
    raw_mentions = [m for m in extract_numeric_mentions(masked) if not m["is_year_like"]]
    tokens: list[_RowCell] = []
    occupied: list[tuple[int, int]] = []

    for m in raw_mentions:
        raw_sl = text[m["start"] : m["end"]]
        lws = len(raw_sl) - len(raw_sl.lstrip())
        tws = len(raw_sl) - len(raw_sl.rstrip())
        num_s = m["start"] + lws
        num_e = m["end"] - tws
        if num_s >= num_e:
            continue

        cell_s = num_s
        cell_e = num_e
        # Check for a separated leading currency symbol/code (e.g. "$  5,408.8", "€  5,408.8")
        prev_end = occupied[-1][1] if occupied else 0
        prefix_slice = text[prev_end:num_s]
        pre_match = _LEADING_CURRENCY_PREFIX_RE.search(prefix_slice)
        if pre_match:
            cand_cur_text = pre_match.group(1)
            # Only absorb as currency prefix if recognized by our general currency extractor
            if helpers.extract_local_currencies(cand_cur_text):
                cand_s = prev_end + pre_match.start(1)
                # Ensure we didn't steal a normal word from a label (ISO codes must be uppercase and recognized)
                if cand_s == 0 or text[cand_s - 1].isspace():
                    cell_s = cand_s

        cell_raw = text[cell_s:cell_e]
        cell_curs = tuple(helpers.extract_local_currencies(cell_raw))

        # Check immediate right within same cell (before 2+ spaces) for explicit inline scale
        tail_limit = len(text)
        gap_m = re.search(r" {2,}|\t", text[cell_e:])
        if gap_m:
            tail_limit = cell_e + gap_m.start()
        local_tail = text[cell_e : min(tail_limit, cell_e + 12)]
        local_scales = tuple(helpers.extract_local_scales(cell_raw + local_tail))
        scl_span: str | None = None
        scl_off: tuple[int, int] | None = None
        if local_scales:
            span_end = min(tail_limit, cell_e + 12)
            cand_scl_raw = text[cell_s:span_end].rstrip()
            scl_span = body[ls.abs_start + cell_s : ls.abs_start + cell_s + len(cand_scl_raw)]
            scl_off = (ls.abs_start + cell_s, ls.abs_start + cell_s + len(cand_scl_raw))

        amt_abs_s = ls.abs_start + num_s
        amt_abs_e = ls.abs_start + num_e
        cell_abs_s = ls.abs_start + cell_s
        cell_abs_e = ls.abs_start + cell_e

        occupied.append((cell_s, cell_e))
        tokens.append(
            _RowCell(
                kind="amount",
                x0=cell_s,
                x1=cell_e,
                raw_text=body[cell_abs_s:cell_abs_e],
                abs_start=cell_abs_s,
                abs_end=cell_abs_e,
                amount_text=body[amt_abs_s:amt_abs_e],
                amount_offsets=(amt_abs_s, amt_abs_e),
                decimal=m["decimal"],
                abs_decimal=m["abs_decimal"],
                is_negative=m["is_negative"],
                is_percent=m["is_percent"],
                explicit_currencies=cell_curs,
                explicit_scales=local_scales,
                scale_span=scl_span,
                scale_offsets=scl_off,
            )
        )

    # Also detect standalone dash/nil/N/A placeholders separated by 2+ spaces or tabs
    for chunk, cx0, cx1, c_abs_s, c_abs_e in _split_chunks_with_x(text, ls.abs_start):
        if cx0 == 0:
            continue
        if _DASH_TOKEN_RE.match(chunk):
            if not any(not (cx1 <= os or cx0 >= oe) for os, oe in occupied):
                tokens.append(
                    _RowCell(
                        kind="dash",
                        x0=cx0,
                        x1=cx1,
                        raw_text=body[c_abs_s:c_abs_e],
                        abs_start=c_abs_s,
                        abs_end=c_abs_e,
                    )
                )

    tokens.sort(key=lambda t: t.x0)

    if tokens:
        label_region = text[: tokens[0].x0]
    else:
        label_region = text
    lead_ws = len(label_region) - len(label_region.lstrip())
    label_stripped = label_region.strip()
    if label_stripped:
        lbl_s = ls.abs_start + lead_ws
        lbl_e = lbl_s + len(label_stripped)
        label_span = body[lbl_s:lbl_e]
        label_offsets: tuple[int, int] | None = (lbl_s, lbl_e)
    else:
        label_span = ""
        label_offsets = None

    return label_span, label_offsets, tokens


def _filter_note_cell(
    cells: list[_RowCell],
    note_span: tuple[int, int] | None,
    data_cols: list[_ColHeader],
) -> list[_RowCell]:
    """Remove note reference cells sitting in a detected Note column."""
    if not cells or note_span is None or not data_cols:
        return cells
    nx0, nx1 = note_span
    first_data_x0 = data_cols[0].x0
    filtered: list[_RowCell] = []
    for idx, cell in enumerate(cells):
        in_note_zone = (
            cell.x0 >= nx0 - 3
            and cell.x1 <= max(nx1 + 3, first_data_x0 - 2)
            and abs(cell.x0 - nx0) < abs(cell.x0 - first_data_x0)
        )
        is_extra_leading_note = (
            idx == 0
            and len(cells) == len(data_cols) + 1
            and cell.kind == "amount"
            and not cell.explicit_currencies
            and not cell.is_negative
            and not cell.is_percent
            and cell.x0 < first_data_x0 - 1
            and cell.decimal is not None
            and cell.decimal == int(cell.decimal)
            and 1 <= int(cell.decimal) <= 199
            and "," not in cell.raw_text
        )
        if in_note_zone or is_extra_leading_note:
            continue
        filtered.append(cell)
    return filtered


def _horizontal_match_row(
    cells: list[_RowCell],
    col_bounds: list[tuple[int, int]],
    header_well_separated: bool,
) -> list[int] | None:
    """Assign each cell to a unique column index using horizontal x-span bounds.

    Returns a strictly increasing list of column indices (one per cell), or ``None``
    when alignment is uncertain or collides.
    """
    k = len(col_bounds)
    if k == 0 or not cells or len(cells) > k:
        return None
    if k == 1:
        return [0] if len(cells) == 1 else None
    if not header_well_separated:
        return None

    assigned: list[int] = []
    for cell in cells:
        best_j: int | None = None
        best_dist = 10**9
        for j, (bx0, bx1) in enumerate(col_bounds):
            if cell.x1 >= bx0 and cell.x0 <= bx1:
                dist = 0
            elif cell.x1 < bx0:
                dist = bx0 - cell.x1
            else:
                dist = cell.x0 - bx1
            if dist < best_dist:
                best_dist = dist
                best_j = j
        # Require cell to be within tight horizontal tolerance of its column zone.
        if best_j is None or best_dist > 5:
            return None
        assigned.append(best_j)

    # Must be strictly left-to-right with zero column collisions.
    if len(set(assigned)) != len(assigned) or assigned != sorted(assigned):
        return None
    return assigned


def _finalize_table_rows(
    *,
    page_evidence_id: str,
    page_route_hint: str,
    body: str,
    table_id: int,
    panel_id: int,
    data_cols: list[_ColHeader],
    note_span: tuple[int, int] | None,
    pending_rows: list[_PendingDataRow],
    helpers: ReconstructorHelpers,
) -> list[ReconstructedEntry]:
    """Resolve column alignment (horizontal first, verified ordinal fallback) for a table."""
    if not pending_rows or not data_cols:
        return []

    k = len(data_cols)
    # Strip note reference cells before counting or aligning data columns.
    cleaned_rows: list[tuple[_PendingDataRow, list[_RowCell]]] = [
        (pr, _filter_note_cell(pr.cells, note_span, data_cols)) for pr in pending_rows
    ]

    # Header is well-separated if adjacent columns have >= 2 chars gap between their x-spans.
    header_well_separated = k == 1 or all(
        data_cols[j + 1].x0 - data_cols[j].x1 >= 2 for j in range(k - 1)
    )

    # Expand empirical column bounds using full-count rows that already overlap headers horizontally.
    col_bounds = [(c.x0, c.x1) for c in data_cols]
    if header_well_separated and k >= 2:
        for _pr, cells in cleaned_rows:
            if len(cells) == k:
                # Check if cells loosely track header order & positions (not OCR shifted far right)
                overlaps_ok = all(
                    cells[j].x0 <= col_bounds[j][1] + 8 and cells[j].x1 >= col_bounds[j][0] - 8
                    for j in range(k)
                )
                if overlaps_ok:
                    for j in range(k):
                        col_bounds[j] = (
                            min(col_bounds[j][0], cells[j].x0),
                            max(col_bounds[j][1], cells[j].x1),
                        )

    # Count repeated agreeing rows for OCR spacing-shift ordinal fallback:
    # Require K >= 2 columns AND >= 2 distinct data rows with exact cell count == K.
    agreeing_full_rows = sum(1 for _pr, cells in cleaned_rows if len(cells) == k)
    ordinal_allowed = k >= 2 and agreeing_full_rows >= 2

    entries: list[ReconstructedEntry] = []
    for pr, cells in cleaned_rows:
        if not cells:
            continue
        col_map = _horizontal_match_row(cells, col_bounds, header_well_separated)
        alignment_uncertain = False
        if col_map is None:
            if ordinal_allowed and len(cells) == k:
                col_map = list(range(k))
            else:
                # Competing / uncertain alignment inside a multi-column table!
                alignment_uncertain = True
                col_map = [-1] * len(cells)

        for cell, c_idx in zip(cells, col_map, strict=True):
            if cell.kind != "amount" or cell.decimal is None or cell.abs_decimal is None:
                continue
            col_hdr = data_cols[c_idx] if (0 <= c_idx < k) else None
            qclass = "percent" if cell.is_percent else pr.row_qclass
            banner = pr.banner

            if qclass == "monetary" and col_hdr and col_hdr.header_span:
                qclass = helpers.classify_row_or_context(
                    f"{pr.label_text} {col_hdr.header_span} {cell.raw_text}"
                )

            # Priority: cell > column header > table banner (NEVER infer '$' here!)
            if cell.explicit_currencies:
                eff_curs = cell.explicit_currencies
                cur_span: str | None = cell.raw_text
                cur_off: tuple[int, int] | None = (cell.abs_start, cell.abs_end)
            elif col_hdr and col_hdr.currencies:
                eff_curs = col_hdr.currencies
                cur_span = col_hdr.currency_span
                cur_off = col_hdr.currency_offsets
            elif banner.currencies:
                eff_curs = banner.currencies
                cur_span = banner.span
                cur_off = banner.offsets
            else:
                eff_curs = ()
                cur_span = None
                cur_off = None

            if qclass == "per_share" or (
                banner.exc_per_share and helpers.per_share_context_re.search(pr.label_text)
            ):
                qclass = "per_share"
                if cell.explicit_scales:
                    eff_scls = cell.explicit_scales
                    scl_span = cell.scale_span
                    scl_off = cell.scale_offsets
                elif col_hdr and col_hdr.scales:
                    eff_scls = col_hdr.scales
                    scl_span = col_hdr.scale_span
                    scl_off = col_hdr.scale_offsets
                else:
                    eff_scls = ()
                    scl_span = None
                    scl_off = None
            elif (
                qclass in ("percent", "count_or_unscaled", "ratio", "date_or_code")
                or (banner.exc_share_count and helpers.count_label_re.search(pr.label_text))
                or (
                    banner.exc_pct_ratio
                    and (
                        helpers.percent_or_bps_re.search(pr.label_text)
                        or helpers.ratio_or_multiple_re.search(pr.label_text)
                    )
                )
            ):
                eff_curs, cur_span, cur_off = (), None, None
                eff_scls, scl_span, scl_off = (), None, None
            else:
                if cell.explicit_scales:
                    eff_scls = cell.explicit_scales
                    scl_span = cell.scale_span
                    scl_off = cell.scale_offsets
                elif col_hdr and col_hdr.scales:
                    eff_scls = col_hdr.scales
                    scl_span = col_hdr.scale_span
                    scl_off = col_hdr.scale_offsets
                elif banner.scales:
                    eff_scls = banner.scales
                    scl_span = banner.span
                    scl_off = banner.offsets
                else:
                    eff_scls = ()
                    scl_span = None
                    scl_off = None

            gov_span = cur_span or scl_span
            gov_off = cur_off or scl_off
            has_gov = bool(eff_curs or eff_scls)
            banner_conflict = banner.conflicting and (
                cur_off == banner.offsets or scl_off == banner.offsets
            )
            noisy = pr.row_noisy or banner.noisy or (bool(col_hdr and col_hdr.noisy_ocr))
            amt_off = cell.amount_offsets or (cell.abs_start, cell.abs_end)
            amt_span = cell.amount_text or cell.raw_text

            entries.append(
                ReconstructedEntry(
                    evidence_id=page_evidence_id,
                    route_hint=page_route_hint,
                    decimal=cell.decimal,
                    abs_decimal=cell.abs_decimal,
                    is_negative=cell.is_negative,
                    is_percent=cell.is_percent,
                    periods=col_hdr.periods if col_hdr else (),
                    currencies=eff_curs if qclass in ("monetary", "per_share") else (),
                    scales=eff_scls if qclass == "monetary" else (),
                    label_tokens=pr.label_tokens | (col_hdr.subcolumn_tokens if col_hdr else frozenset()),
                    quantity_class=qclass,
                    evidence_span=pr.line_slice.text.strip(),
                    evidence_offsets=amt_off,
                    header_span=gov_span,
                    header_offsets=gov_off,
                    currency_source_span=cur_span if qclass in ("monetary", "per_share") else None,
                    currency_source_offsets=cur_off if qclass in ("monetary", "per_share") else None,
                    scale_source_span=scl_span if qclass == "monetary" else None,
                    scale_source_offsets=scl_off if qclass == "monetary" else None,
                    header_conflicting=banner_conflict,
                    header_noisy_ocr=noisy,
                    has_governing_unit_source=has_gov,
                    label_span=pr.label_text or None,
                    label_offsets=pr.label_offsets,
                    amount_span=amt_span,
                    amount_offsets=amt_off,
                    period_span=col_hdr.period_span if col_hdr else None,
                    period_offsets=col_hdr.period_offsets if col_hdr else None,
                    subcolumn_tokens=col_hdr.subcolumn_tokens if col_hdr else frozenset(),
                    subcolumn_span=col_hdr.subcolumn_span if col_hdr else None,
                    subcolumn_offsets=col_hdr.subcolumn_offsets if col_hdr else None,
                    explicit_cell_currencies=(
                        cell.explicit_currencies if qclass in ("monetary", "per_share") else ()
                    ),
                    cell_span=cell.raw_text,
                    cell_offsets=(cell.abs_start, cell.abs_end),
                    in_table=True,
                    table_id=table_id,
                    panel_id=panel_id,
                    scope_id=pr.scope_id,
                    col_index=c_idx if (0 <= c_idx < k) else None,
                    row_index=pr.row_index,
                    row_line_index=pr.line_slice.line_idx,
                    alignment_uncertain=alignment_uncertain,
                )
            )
    return entries


def _reconstruct_markdown_table(
    *,
    page_evidence_id: str,
    page_route_hint: str,
    body: str,
    panel_lines: list[_LineSlice],
    hdr_idx: int,
    table_id: int,
    panel_id: int,
    helpers: ReconstructorHelpers,
) -> tuple[list[ReconstructedEntry], int]:
    """Parse a Markdown table block with exact verbatim spans and table coordinates."""
    entries: list[ReconstructedEntry] = []
    tbl_banner_cur: list[tuple[str, str]] = []
    tbl_banner_scl: list[str] = []
    tbl_banner_bounds: list[tuple[int, int]] = []
    tbl_exc_ps = False
    tbl_exc_sc = False
    tbl_exc_pr = False
    tbl_noisy = False

    for back in range(hdr_idx - 1, max(-1, hdr_idx - 5), -1):
        b_ls = panel_lines[back]
        b_strip = b_ls.text.strip()
        if not b_strip or "|" in b_strip:
            break
        b_nums = [
            m for m in extract_numeric_mentions(helpers.mask_date_days(b_strip)) if not m["is_year_like"]
        ]
        if b_nums:
            break
        if helpers.is_governing_unit_header(b_strip):
            lead_ws = len(b_ls.text) - len(b_ls.text.lstrip())
            bs = b_ls.abs_start + lead_ws
            be = bs + len(b_strip)
            tbl_banner_bounds.append((bs, be))
            tbl_banner_cur.extend(helpers.extract_local_currencies(b_strip))
            tbl_banner_scl.extend(helpers.extract_local_scales(b_strip))
            tbl_exc_ps = tbl_exc_ps or bool(helpers.exception_per_share_re.search(b_strip))
            tbl_exc_sc = tbl_exc_sc or bool(helpers.exception_share_count_re.search(b_strip))
            tbl_exc_pr = tbl_exc_pr or bool(helpers.exception_percent_ratio_re.search(b_strip))
            if page_route_hint == "image" and helpers.is_noisy_ocr_line(b_strip):
                tbl_noisy = True

    tbl_banner_bounds.reverse()
    if tbl_banner_bounds:
        tbl_hdr_off: tuple[int, int] | None = (tbl_banner_bounds[0][0], tbl_banner_bounds[-1][1])
        tbl_hdr_span: str | None = body[tbl_hdr_off[0] : tbl_hdr_off[1]]
    else:
        tbl_hdr_off = None
        tbl_hdr_span = None
    _, tbl_cur_conflict = helpers.resolve_unique_currency(tbl_banner_cur)
    tbl_conflict = tbl_cur_conflict or len(list(dict.fromkeys(tbl_banner_scl))) > 1

    hdr_ls = panel_lines[hdr_idx]
    hdr_cells = helpers.split_md_cells_with_offsets(hdr_ls.text, hdr_ls.abs_start)
    md_col_periods = [tuple(_non_range_periods(extract_periods(c))) for c, _, _ in hdr_cells]
    md_col_period_spans: list[tuple[str | None, tuple[int, int] | None]] = []
    for c_txt, cs, _ce in hdr_cells:
        ptoks = _extract_period_tokens(c_txt, cs)
        if ptoks:
            md_col_period_spans.append((ptoks[0][0], (ptoks[0][4], ptoks[0][5])))
        else:
            md_col_period_spans.append((None, None))
    md_col_curs = [tuple(helpers.extract_local_currencies(c)) for c, _, _ in hdr_cells]
    md_col_scls = [tuple(helpers.extract_local_scales(c)) for c, _, _ in hdr_cells]
    md_is_note = [bool(_NOTE_HEADER_RE.match(c.strip())) for c, _, _ in hdr_cells]

    idx = hdr_idx + 2
    row_counter = 0
    while idx < len(panel_lines):
        r_ls = panel_lines[idx]
        r_strip = r_ls.text.strip()
        if not r_strip or "|" not in r_strip:
            break
        row_cells = helpers.split_md_cells_with_offsets(r_ls.text, r_ls.abs_start)
        row_label = row_cells[0][0] if row_cells else ""
        row_label_off = (row_cells[0][1], row_cells[0][2]) if (row_cells and row_label) else None
        row_label_tokens = helpers.extract_label_tokens(row_label)
        row_periods = tuple(_non_range_periods(extract_periods(row_label)))
        row_curs = tuple(helpers.extract_local_currencies(row_label))
        row_scls = tuple(helpers.extract_local_scales(row_label))
        row_qclass = helpers.classify_row_or_context(row_label)

        for c_idx, (cell_text, cell_s, cell_e) in enumerate(row_cells):
            if c_idx == 0 and len(row_cells) > 1:
                continue
            if c_idx < len(md_is_note) and md_is_note[c_idx]:
                continue
            masked = helpers.mask_date_days(cell_text)
            mentions = [m for m in extract_numeric_mentions(masked) if not m["is_year_like"]]
            if not mentions:
                continue
            c_per = md_col_periods[c_idx] if c_idx < len(md_col_periods) else ()
            c_per_span, c_per_off = md_col_period_spans[c_idx] if c_idx < len(md_col_period_spans) else (None, None)
            c_cur = md_col_curs[c_idx] if c_idx < len(md_col_curs) else ()
            c_scl = md_col_scls[c_idx] if c_idx < len(md_col_scls) else ()
            col_hdr_text = hdr_cells[c_idx][0] if c_idx < len(hdr_cells) else ""
            col_hdr_off = (hdr_cells[c_idx][1], hdr_cells[c_idx][2]) if c_idx < len(hdr_cells) else None

            cell_curs = tuple(helpers.extract_local_currencies(cell_text))
            cell_scls = tuple(helpers.extract_local_scales(cell_text))
            cell_pers = tuple(_non_range_periods(extract_periods(cell_text)))
            eff_periods = cell_pers or c_per or row_periods
            eff_qclass = row_qclass
            if eff_qclass == "monetary":
                eff_qclass = helpers.classify_row_or_context(f"{row_label} {col_hdr_text} {cell_text}")

            if cell_curs:
                eff_curs, cur_span, cur_off = cell_curs, cell_text, (cell_s, cell_e)
            elif c_cur:
                eff_curs, cur_span, cur_off = c_cur, col_hdr_text, col_hdr_off
            elif row_curs:
                eff_curs, cur_span, cur_off = row_curs, row_label, row_label_off
            elif tbl_banner_cur:
                eff_curs, cur_span, cur_off = tuple(tbl_banner_cur), tbl_hdr_span, tbl_hdr_off
            else:
                eff_curs, cur_span, cur_off = (), None, None

            if eff_qclass == "per_share" or (tbl_exc_ps and helpers.per_share_context_re.search(row_label)):
                eff_qclass = "per_share"
                if cell_scls:
                    eff_scls, scl_span, scl_off = cell_scls, cell_text, (cell_s, cell_e)
                elif c_scl:
                    eff_scls, scl_span, scl_off = c_scl, col_hdr_text, col_hdr_off
                elif row_scls:
                    eff_scls, scl_span, scl_off = row_scls, row_label, row_label_off
                else:
                    eff_scls, scl_span, scl_off = (), None, None
            elif (
                eff_qclass in ("percent", "count_or_unscaled", "ratio")
                or (tbl_exc_sc and helpers.count_label_re.search(row_label))
                or (
                    tbl_exc_pr
                    and (
                        helpers.percent_or_bps_re.search(row_label)
                        or helpers.ratio_or_multiple_re.search(row_label)
                    )
                )
            ):
                eff_curs, cur_span, cur_off = (), None, None
                eff_scls, scl_span, scl_off = (), None, None
            else:
                if cell_scls:
                    eff_scls, scl_span, scl_off = cell_scls, cell_text, (cell_s, cell_e)
                elif c_scl:
                    eff_scls, scl_span, scl_off = c_scl, col_hdr_text, col_hdr_off
                elif row_scls:
                    eff_scls, scl_span, scl_off = row_scls, row_label, row_label_off
                elif tbl_banner_scl:
                    eff_scls, scl_span, scl_off = tuple(tbl_banner_scl), tbl_hdr_span, tbl_hdr_off
                else:
                    eff_scls, scl_span, scl_off = (), None, None

            gov_span = cur_span or scl_span
            gov_off = cur_off or scl_off
            gov_conflict = tbl_conflict and (cur_off == tbl_hdr_off or scl_off == tbl_hdr_off)
            has_gov = bool(eff_curs or eff_scls)
            line_noisy = tbl_noisy or (
                page_route_hint == "image"
                and (helpers.is_noisy_ocr_line(r_strip) or helpers.is_noisy_ocr_line(col_hdr_text))
            )
            for m in mentions:
                qclass_m = "percent" if m["is_percent"] else eff_qclass
                raw_sl = cell_text[m["start"] : m["end"]]
                lws = len(raw_sl) - len(raw_sl.lstrip())
                tws = len(raw_sl) - len(raw_sl.rstrip())
                amt_off = (cell_s + m["start"] + lws, cell_s + m["end"] - tws)
                entries.append(
                    ReconstructedEntry(
                        evidence_id=page_evidence_id,
                        route_hint=page_route_hint,
                        decimal=m["decimal"],
                        abs_decimal=m["abs_decimal"],
                        is_negative=m["is_negative"],
                        is_percent=m["is_percent"],
                        periods=eff_periods,
                        currencies=eff_curs if qclass_m in ("monetary", "per_share") else (),
                        scales=eff_scls if qclass_m == "monetary" else (),
                        label_tokens=row_label_tokens | helpers.extract_label_tokens(col_hdr_text),
                        quantity_class=qclass_m,
                        evidence_span=f"{row_label} | {col_hdr_text} | {cell_text}",
                        evidence_offsets=amt_off,
                        header_span=gov_span,
                        header_offsets=gov_off,
                        currency_source_span=cur_span if qclass_m in ("monetary", "per_share") else None,
                        currency_source_offsets=cur_off if qclass_m in ("monetary", "per_share") else None,
                        scale_source_span=scl_span if qclass_m == "monetary" else None,
                        scale_source_offsets=scl_off if qclass_m == "monetary" else None,
                        header_conflicting=gov_conflict,
                        header_noisy_ocr=line_noisy,
                        has_governing_unit_source=has_gov,
                        label_span=row_label or None,
                        label_offsets=row_label_off,
                        amount_span=body[amt_off[0] : amt_off[1]],
                        amount_offsets=amt_off,
                        period_span=c_per_span,
                        period_offsets=c_per_off,
                        explicit_cell_currencies=cell_curs if qclass_m in ("monetary", "per_share") else (),
                        cell_span=cell_text,
                        cell_offsets=(cell_s, cell_e),
                        in_table=True,
                        table_id=table_id,
                        panel_id=panel_id,
                        scope_id=0,
                        col_index=c_idx,
                        row_index=row_counter,
                        row_line_index=r_ls.line_idx,
                        alignment_uncertain=False,
                    )
                )
        row_counter += 1
        idx += 1
    return entries, idx


def _try_merge_multiline_banner(
    panel_lines: list[_LineSlice],
    idx: int,
    body: str,
    allow_cross_line_slice: bool,
    helpers: ReconstructorHelpers,
) -> tuple[str, tuple[int, int], int] | None:
    """Link compatible 2-3 line governing unit banners preserving verbatim offsets."""
    if not allow_cross_line_slice or idx + 1 >= len(panel_lines):
        return None
    first = panel_lines[idx]
    f_strip = first.text.strip()
    if not f_strip or "|" in f_strip:
        return None
    f_nums = [
        m for m in extract_numeric_mentions(helpers.mask_date_days(f_strip)) if not m["is_year_like"]
    ]
    if f_nums:
        return None

    unclosed_paren = f_strip.count("(") > f_strip.count(")")
    # Never merge an already-complete single-line governing unit header into the following line.
    if not unclosed_paren and helpers.is_governing_unit_header(f_strip):
        return None
    has_leadin = bool(_BANNER_LEADIN_RE.search(f_strip)) or bool(helpers.extract_local_currencies(f_strip))
    if not (unclosed_paren or has_leadin):
        return None

    lead_ws = len(first.text) - len(first.text.lstrip())
    start_off = first.abs_start + lead_ws
    max_j = min(len(panel_lines), idx + 3)

    for j in range(idx + 1, max_j):
        nxt = panel_lines[j]
        if nxt.line_idx != panel_lines[j - 1].line_idx + 1:
            break
        n_strip = nxt.text.strip()
        if not n_strip or "|" in n_strip:
            break
        # Never swallow a period column header line into a unit banner.
        if _extract_period_tokens(nxt.text, nxt.abs_start):
            break
        n_nums = [
            m for m in extract_numeric_mentions(helpers.mask_date_days(n_strip)) if not m["is_year_like"]
        ]
        if n_nums:
            break
        n_trail_ws = len(nxt.text) - len(nxt.text.rstrip())
        end_off = nxt.abs_end - n_trail_ws
        verbatim = body[start_off:end_off]
        normalized = re.sub(r"\s+", " ", verbatim).strip()
        if unclosed_paren:
            if normalized.count(")") >= normalized.count("("):
                if helpers.is_governing_unit_header(normalized):
                    return verbatim, (start_off, end_off), j + 1
                return None
        else:
            if helpers.is_governing_unit_header(normalized):
                return verbatim, (start_off, end_off), j + 1
    return None


def _reconstruct_panel(
    *,
    page_evidence_id: str,
    page_route_hint: str,
    body: str,
    panel_lines: list[_LineSlice],
    panel_id: int,
    start_table_id: int,
    allow_cross_line_banner: bool,
    initial_banner: _TableBanner | None,
    helpers: ReconstructorHelpers,
    initial_cols: list[_ColHeader] | None = None,
    initial_note_span: tuple[int, int] | None = None,
    initial_had_data: bool = False,
    mask_fiscal_year_ranges: bool = False,
) -> tuple[list[ReconstructedEntry], int, _TableBanner, bool, list[_ColHeader], tuple[int, int] | None, bool]:
    """Reconstruct tables, multi-line headers, and prose inside one panel."""
    entries: list[ReconstructedEntry] = []
    table_id = start_table_id
    scope_id = 0
    banner = initial_banner if initial_banner is not None else _TableBanner()
    active_cols: list[_ColHeader] = list(initial_cols) if initial_cols else []
    note_span: tuple[int, int] | None = initial_note_span
    pending_rows: list[_PendingDataRow] = []
    had_data_rows = False
    table_had_data = initial_had_data

    def _flush_table() -> None:
        nonlocal pending_rows
        if pending_rows and active_cols:
            entries.extend(
                _finalize_table_rows(
                    page_evidence_id=page_evidence_id,
                    page_route_hint=page_route_hint,
                    body=body,
                    table_id=table_id,
                    panel_id=panel_id,
                    data_cols=active_cols,
                    note_span=note_span,
                    pending_rows=pending_rows,
                    helpers=helpers,
                )
            )
        pending_rows = []

    idx = 0
    while idx < len(panel_lines):
        ls = panel_lines[idx]
        stripped = ls.text.strip()
        lead_ws = len(ls.text) - len(ls.text.lstrip())
        stripped_off = (ls.abs_start + lead_ws, ls.abs_start + lead_ws + len(stripped))

        # --- Case A: Markdown Table Block ---
        if (
            "|" in stripped
            and idx + 1 < len(panel_lines)
            and _MD_TABLE_SEP_RE.match(panel_lines[idx + 1].text.strip())
        ):
            _flush_table()
            table_id += 1
            md_entries, next_idx = _reconstruct_markdown_table(
                page_evidence_id=page_evidence_id,
                page_route_hint=page_route_hint,
                body=body,
                panel_lines=panel_lines,
                hdr_idx=idx,
                table_id=table_id,
                panel_id=panel_id,
                helpers=helpers,
            )
            entries.extend(md_entries)
            if md_entries:
                had_data_rows = True
            active_cols = []
            note_span = None
            idx = next_idx
            continue

        # --- Check Multi-Line Split Governing Unit Banner First ---
        merged_banner = _try_merge_multiline_banner(
            panel_lines, idx, body, allow_cross_line_banner, helpers
        )
        if merged_banner is not None:
            b_span, b_off, next_idx = merged_banner
            b_norm = re.sub(r"\s+", " ", b_span).strip()
            b_curs = tuple(helpers.extract_local_currencies(b_norm))
            b_scls = tuple(helpers.extract_local_scales(b_norm))
            _, cur_conf = helpers.resolve_unique_currency(list(b_curs))
            b_noisy = page_route_hint == "image" and helpers.is_noisy_ocr_line(b_norm)
            if pending_rows:
                _flush_table()
                table_id += 1
                scope_id += 1
                active_cols = []
                note_span = None
            banner = _TableBanner(
                currencies=b_curs,
                scales=b_scls,
                span=b_span,
                offsets=b_off,
                conflicting=cur_conf or len(b_scls) > 1,
                noisy=b_noisy,
                exc_per_share=bool(helpers.exception_per_share_re.search(b_norm)),
                exc_share_count=bool(helpers.exception_share_count_re.search(b_norm)),
                exc_pct_ratio=bool(helpers.exception_percent_ratio_re.search(b_norm)),
            )
            idx = next_idx
            continue

        masked_line = helpers.mask_date_days(stripped)
        if mask_fiscal_year_ranges:
            masked_line = re.sub(r"\b((?:19|20)\d{2})[-–/]\d{2}\b", r"\1   ", masked_line)
        cleaned_for_hdr = re.sub(
            r"\b(?:table|schedule|exhibit|note|appendix)\s+\d+[A-Za-z]?\b",
            "",
            masked_line,
            flags=re.IGNORECASE,
        )
        line_mentions = [m for m in extract_numeric_mentions(masked_line) if not m["is_year_like"]]
        hdr_mentions = [m for m in extract_numeric_mentions(cleaned_for_hdr) if not m["is_year_like"]]
        line_period_toks = _extract_period_tokens(ls.text, ls.abs_start)
        line_curs = tuple(helpers.extract_local_currencies(stripped))
        line_scls = tuple(helpers.extract_local_scales(stripped))
        line_noisy = page_route_hint == "image" and helpers.is_noisy_ocr_line(stripped)

        # --- Case B: Header / Banner / Subheader / Section Break Line (no numeric data) ---
        if not line_mentions or (not hdr_mentions and helpers.is_governing_unit_header(stripped)):
            chunks = _split_chunks_with_x(ls.text, ls.abs_start)

            # 1. Governing unit header (column unit subheader vs table-level banner)
            if helpers.is_governing_unit_header(stripped):
                unit_chunks = [
                    ch for ch in chunks if helpers.standalone_unit_header_token_re.match(ch[0])
                ]
                non_note_unit_chunks = [
                    ch for ch in unit_chunks if not _NOTE_HEADER_RE.match(ch[0])
                ]
                if (
                    active_cols
                    and not pending_rows
                    and not table_had_data
                    and non_note_unit_chunks
                    and len(non_note_unit_chunks) == len(active_cols)
                    and len(unit_chunks) == len(chunks)
                ):
                    for col, (c_txt, _cx0, _cx1, c_as, c_ae) in zip(
                        active_cols, non_note_unit_chunks, strict=True
                    ):
                        c_cur = tuple(helpers.extract_local_currencies(c_txt))
                        c_scl = tuple(helpers.extract_local_scales(c_txt))
                        if c_cur:
                            col.currencies = c_cur
                            col.currency_span = body[c_as:c_ae]
                            col.currency_offsets = (c_as, c_ae)
                        if c_scl:
                            col.scales = c_scl
                            col.scale_span = body[c_as:c_ae]
                            col.scale_offsets = (c_as, c_ae)
                        col.noisy_ocr = col.noisy_ocr or line_noisy
                    idx += 1
                    continue

                if pending_rows or table_had_data:
                    _flush_table()
                    table_id += 1
                    scope_id += 1
                    active_cols = []
                    note_span = None
                    table_had_data = False
                _, cur_conf = helpers.resolve_unique_currency(list(line_curs))
                banner = _TableBanner(
                    currencies=line_curs,
                    scales=line_scls,
                    span=body[stripped_off[0] : stripped_off[1]],
                    offsets=stripped_off,
                    conflicting=cur_conf or len(line_scls) > 1,
                    noisy=line_noisy,
                    exc_per_share=bool(helpers.exception_per_share_re.search(stripped)),
                    exc_share_count=bool(helpers.exception_share_count_re.search(stripped)),
                    exc_pct_ratio=bool(helpers.exception_percent_ratio_re.search(stripped)),
                )
                idx += 1
                continue

            if line_noisy and (line_curs or line_scls):
                if pending_rows or table_had_data:
                    _flush_table()
                    table_id += 1
                    scope_id += 1
                    active_cols = []
                    note_span = None
                    table_had_data = False
                banner = _TableBanner(
                    currencies=line_curs,
                    scales=line_scls,
                    span=body[stripped_off[0] : stripped_off[1]],
                    offsets=stripped_off,
                    conflicting=True,
                    noisy=True,
                )
                idx += 1
                continue

            # 2. Period column header line (1+ period tokens, preserving exact left-to-right order)
            if line_period_toks:
                if pending_rows or table_had_data:
                    _flush_table()
                    table_id += 1
                    scope_id += 1
                    table_had_data = False
                new_note_span: tuple[int, int] | None = None
                for c_txt, cx0, cx1, _cas, _cae in chunks:
                    if _NOTE_HEADER_RE.match(c_txt):
                        new_note_span = (cx0, cx1)
                note_span = new_note_span
                active_cols = []
                for c_idx, (p_raw, p_norm, px0, px1, p_as, p_ae) in enumerate(line_period_toks):
                    active_cols.append(
                        _ColHeader(
                            col_index=c_idx,
                            x0=px0,
                            x1=px1,
                            periods=(p_norm,),
                            period_span=body[p_as:p_ae],
                            period_offsets=(p_as, p_ae),
                            header_span=body[p_as:p_ae],
                            header_offsets=(p_as, p_ae),
                            noisy_ocr=line_noisy,
                        )
                    )
                idx += 1
                continue

            # 3. Subcolumn label line right beneath active_cols before data rows begin
            if active_cols and not pending_rows and not table_had_data and chunks:
                sub_chunks: list[tuple[str, int, int, int, int]] = []
                for c_txt, cx0, cx1, c_as, c_ae in chunks:
                    if _NOTE_HEADER_RE.match(c_txt):
                        note_span = (cx0, cx1)
                        continue
                    if _LABEL_COL_HEADER_RE.match(c_txt) and cx0 < active_cols[0].x0 - 2:
                        continue
                    if _SUBCOL_UNIT_NOISE_RE.match(c_txt):
                        continue
                    sub_chunks.append((c_txt, cx0, cx1, c_as, c_ae))

                if len(sub_chunks) == len(active_cols):
                    for col, (c_txt, cx0, cx1, c_as, c_ae) in zip(active_cols, sub_chunks, strict=True):
                        col.x0 = min(col.x0, cx0)
                        col.x1 = max(col.x1, cx1)
                        col.subcolumn_tokens = col.subcolumn_tokens | helpers.extract_label_tokens(c_txt)
                        col.subcolumn_span = body[c_as:c_ae]
                        col.subcolumn_offsets = (c_as, c_ae)
                        c_cur = tuple(helpers.extract_local_currencies(c_txt))
                        c_scl = tuple(helpers.extract_local_scales(c_txt))
                        if c_cur and not col.currencies:
                            col.currencies = c_cur
                            col.currency_span = body[c_as:c_ae]
                            col.currency_offsets = (c_as, c_ae)
                        if c_scl and not col.scales:
                            col.scales = c_scl
                            col.scale_span = body[c_as:c_ae]
                            col.scale_offsets = (c_as, c_ae)
                    idx += 1
                    continue
                if len(active_cols) == 1 and len(sub_chunks) >= 2:
                    base = active_cols[0]
                    expanded: list[_ColHeader] = []
                    for c_idx, (c_txt, cx0, cx1, c_as, c_ae) in enumerate(sub_chunks):
                        expanded.append(
                            _ColHeader(
                                col_index=c_idx,
                                x0=cx0,
                                x1=cx1,
                                periods=base.periods,
                                period_span=base.period_span,
                                period_offsets=base.period_offsets,
                                subcolumn_tokens=helpers.extract_label_tokens(c_txt),
                                subcolumn_span=body[c_as:c_ae],
                                subcolumn_offsets=(c_as, c_ae),
                                currencies=tuple(helpers.extract_local_currencies(c_txt)) or base.currencies,
                                currency_span=body[c_as:c_ae] if helpers.extract_local_currencies(c_txt) else base.currency_span,
                                currency_offsets=(c_as, c_ae) if helpers.extract_local_currencies(c_txt) else base.currency_offsets,
                                scales=tuple(helpers.extract_local_scales(c_txt)) or base.scales,
                                scale_span=body[c_as:c_ae] if helpers.extract_local_scales(c_txt) else base.scale_span,
                                scale_offsets=(c_as, c_ae) if helpers.extract_local_scales(c_txt) else base.scale_offsets,
                                header_span=base.header_span,
                                header_offsets=base.header_offsets,
                                noisy_ocr=base.noisy_ocr or line_noisy,
                            )
                        )
                    active_cols = expanded
                    idx += 1
                    continue

            # 4. Mid-table scope / table break lines
            if pending_rows:
                if _SCOPE_CHANGE_LINE_RE.match(stripped):
                    scope_id += 1
                elif _TABLE_TITLE_HINT_RE.search(stripped):
                    _flush_table()
                    table_id += 1
                    scope_id += 1
                    active_cols = []
                    note_span = None
            idx += 1
            continue

        # --- Case C: Data Row Inside Active Reconstructed Table ---
        if active_cols and not line_period_toks and re.search(r"[A-Za-z]{2,}", stripped):
            lbl_text, lbl_off, row_cells = _tokenize_data_row(ls, body, helpers)
            if row_cells:
                had_data_rows = True
                table_had_data = True
                pending_rows.append(
                    _PendingDataRow(
                        line_slice=ls,
                        row_index=len(pending_rows),
                        scope_id=scope_id,
                        label_text=lbl_text,
                        label_offsets=lbl_off,
                        label_tokens=helpers.extract_label_tokens(lbl_text or stripped),
                        row_qclass=helpers.classify_row_or_context(lbl_text or stripped),
                        row_noisy=line_noisy,
                        banner=banner,
                        cells=row_cells,
                    )
                )
                idx += 1
                continue

        # --- Case D: General Line / Prose / Single-Line Metric ---
        if pending_rows:
            _flush_table()
        if line_mentions:
            had_data_rows = True
        eff_periods = tuple(p_norm for _, p_norm, _, _, _, _ in line_period_toks) or (
            active_cols[0].periods if len(active_cols) == 1 else ()
        )
        p_span = line_period_toks[0][0] if len(line_period_toks) == 1 else (
            active_cols[0].period_span if (not line_period_toks and len(active_cols) == 1) else None
        )
        p_off = (
            (line_period_toks[0][4], line_period_toks[0][5])
            if len(line_period_toks) == 1
            else (active_cols[0].period_offsets if (not line_period_toks and len(active_cols) == 1) else None)
        )
        row_labels = helpers.extract_label_tokens(stripped)
        for m in line_mentions:
            before_m = stripped[: m["start"]]
            after_m = stripped[m["end"] :]
            qclass_m = "percent" if m["is_percent"] else helpers.classify_row_or_context(
                stripped, after_text=after_m, before_text=before_m
            )
            raw_digits = m["raw"].lstrip("($+-").rstrip(")")
            if raw_digits.startswith("0") and len(raw_digits) > 1 and "." not in raw_digits:
                qclass_m = "date_or_code"

            win_s = max(0, m["start"] - 10)
            win_e = min(len(stripped), m["end"] + 16)
            local_win = stripped[win_s:win_e]
            local_win_off = (ls.abs_start + lead_ws + win_s, ls.abs_start + lead_ws + win_e)
            local_curs = tuple(helpers.extract_local_currencies(local_win))
            local_scls = tuple(helpers.extract_local_scales(local_win))

            if local_curs:
                eff_curs, cur_span, cur_off = local_curs, body[local_win_off[0] : local_win_off[1]], local_win_off
            elif line_curs:
                eff_curs, cur_span, cur_off = line_curs, body[stripped_off[0] : stripped_off[1]], stripped_off
            elif banner.currencies:
                eff_curs, cur_span, cur_off = banner.currencies, banner.span, banner.offsets
            else:
                eff_curs, cur_span, cur_off = (), None, None

            if qclass_m == "per_share" or (
                banner.exc_per_share and helpers.per_share_context_re.search(stripped)
            ):
                qclass_m = "per_share"
                if local_scls:
                    eff_scls, scl_span, scl_off = local_scls, body[local_win_off[0] : local_win_off[1]], local_win_off
                elif line_scls:
                    eff_scls, scl_span, scl_off = line_scls, body[stripped_off[0] : stripped_off[1]], stripped_off
                else:
                    eff_scls, scl_span, scl_off = (), None, None
            elif qclass_m in ("percent", "count_or_unscaled", "ratio", "date_or_code"):
                eff_curs, cur_span, cur_off = (), None, None
                eff_scls, scl_span, scl_off = (), None, None
            else:
                if local_scls:
                    eff_scls, scl_span, scl_off = local_scls, body[local_win_off[0] : local_win_off[1]], local_win_off
                elif line_scls:
                    eff_scls, scl_span, scl_off = line_scls, body[stripped_off[0] : stripped_off[1]], stripped_off
                elif banner.scales:
                    eff_scls, scl_span, scl_off = banner.scales, banner.span, banner.offsets
                else:
                    eff_scls, scl_span, scl_off = (), None, None

            has_gov = bool(local_curs or local_scls or banner.span)
            gov_span = cur_span or scl_span
            gov_off = cur_off or scl_off
            raw_sl = stripped[m["start"] : m["end"]]
            lws = len(raw_sl) - len(raw_sl.lstrip())
            tws = len(raw_sl) - len(raw_sl.rstrip())
            amt_off = (ls.abs_start + lead_ws + m["start"] + lws, ls.abs_start + lead_ws + m["end"] - tws)
            entries.append(
                ReconstructedEntry(
                    evidence_id=page_evidence_id,
                    route_hint=page_route_hint,
                    decimal=m["decimal"],
                    abs_decimal=m["abs_decimal"],
                    is_negative=m["is_negative"],
                    is_percent=m["is_percent"],
                    periods=eff_periods,
                    currencies=eff_curs if qclass_m in ("monetary", "per_share") else (),
                    scales=eff_scls if qclass_m == "monetary" else (),
                    label_tokens=row_labels,
                    quantity_class=qclass_m,
                    evidence_span=stripped,
                    evidence_offsets=amt_off,
                    header_span=gov_span,
                    header_offsets=gov_off,
                    currency_source_span=cur_span if qclass_m in ("monetary", "per_share") else None,
                    currency_source_offsets=cur_off if qclass_m in ("monetary", "per_share") else None,
                    scale_source_span=scl_span if qclass_m == "monetary" else None,
                    scale_source_offsets=scl_off if qclass_m == "monetary" else None,
                    header_conflicting=banner.conflicting and (cur_off == banner.offsets or scl_off == banner.offsets),
                    header_noisy_ocr=line_noisy or banner.noisy,
                    has_governing_unit_source=has_gov,
                    label_span=body[stripped_off[0] : stripped_off[1]],
                    label_offsets=stripped_off,
                    amount_span=body[amt_off[0] : amt_off[1]],
                    amount_offsets=amt_off,
                    period_span=p_span,
                    period_offsets=p_off,
                    in_table=False,
                    table_id=None,
                    panel_id=panel_id,
                    scope_id=scope_id,
                    col_index=None,
                    row_index=None,
                    row_line_index=ls.line_idx,
                    alignment_uncertain=False,
                )
            )
        idx += 1

    _flush_table()
    return entries, table_id + 1, banner, had_data_rows, active_cols, note_span, table_had_data


def _block_breaks_carried_table(block: list[_LineSlice], helpers: ReconstructorHelpers) -> bool:
    """True when a new block begins with a table title, Markdown table, or prose sentence."""
    if not block:
        return True
    first = block[0].text.strip()
    if not first or "|" in first:
        return True
    if _TABLE_TITLE_HINT_RE.search(first):
        return True
    if helpers.is_governing_unit_header(first) or _extract_period_tokens(block[0].text, block[0].abs_start):
        return False
    nums = [
        m for m in extract_numeric_mentions(helpers.mask_date_days(first)) if not m["is_year_like"]
    ]
    if not nums and (len(first.split()) >= 10 or first.endswith(".")):
        return True
    return False


def _block_starts_with_new_title(block: list[_LineSlice], helpers: ReconstructorHelpers) -> bool:
    if not block:
        return False
    first = block[0].text.strip()
    if not first or "|" in first:
        return False
    if helpers.is_governing_unit_header(first):
        return False
    if _extract_period_tokens(block[0].text, block[0].abs_start):
        return False
    nums = [
        m for m in extract_numeric_mentions(helpers.mask_date_days(first)) if not m["is_year_like"]
    ]
    return not nums


def reconstruct_page_entries(
    *,
    evidence_id: str,
    route_hint: str,
    body: str,
    usable_text: bool,
    helpers: ReconstructorHelpers,
    preserve_headers_across_blanks: bool = False,
    max_blank_gap: int = 4,
) -> list[ReconstructedEntry]:
    """Reconstruct all vertical tables and side-by-side panels from one verified page."""
    if not usable_text or not body.strip():
        return []

    raw_lines = body.splitlines(keepends=True)
    blocks: list[list[_LineSlice]] = []
    cur_block: list[_LineSlice] = []
    cursor = 0
    for line_idx, raw in enumerate(raw_lines):
        stripped_nl = raw.rstrip("\r\n")
        if stripped_nl.strip():
            cur_block.append(
                _LineSlice(
                    line_idx=line_idx,
                    abs_start=cursor,
                    abs_end=cursor + len(stripped_nl),
                    text=stripped_nl,
                )
            )
        else:
            if cur_block:
                blocks.append(cur_block)
                cur_block = []
        cursor += len(raw)
    if cur_block:
        blocks.append(cur_block)

    all_entries: list[ReconstructedEntry] = []
    next_table_id = 0
    next_panel_id = 0
    pending_banner: _TableBanner | None = None
    pending_cols: list[_ColHeader] | None = None
    pending_note_span: tuple[int, int] | None = None
    pending_table_had_data = False
    prev_block_end_line: int | None = None

    for block in blocks:
        panels = _split_block_into_panels(block, helpers)
        allow_cross_line = len(panels) == 1
        blank_gap = (
            block[0].line_idx - prev_block_end_line - 1
            if prev_block_end_line is not None
            else 0
        )
        can_carry_table = (
            preserve_headers_across_blanks
            and allow_cross_line
            and pending_cols is not None
            and blank_gap <= max_blank_gap
            and not _block_breaks_carried_table(block, helpers)
        )
        if can_carry_table:
            use_banner = pending_banner
            use_cols = pending_cols
            use_note_span = pending_note_span
            use_table_had_data = pending_table_had_data
        else:
            use_banner = (
                pending_banner
                if (
                    allow_cross_line
                    and pending_banner is not None
                    and not pending_table_had_data
                    and (not preserve_headers_across_blanks or blank_gap <= max_blank_gap)
                    and not _block_starts_with_new_title(block, helpers)
                )
                else None
            )
            use_cols = None
            use_note_span = None
            use_table_had_data = False
        pending_banner = None
        pending_cols = None
        pending_note_span = None
        pending_table_had_data = False
        for panel in panels:
            (
                panel_entries,
                next_table_id,
                end_banner,
                had_data,
                end_cols,
                end_note_span,
                end_table_had_data,
            ) = _reconstruct_panel(
                page_evidence_id=evidence_id,
                page_route_hint=route_hint,
                body=body,
                panel_lines=panel,
                panel_id=next_panel_id,
                start_table_id=next_table_id,
                allow_cross_line_banner=allow_cross_line,
                initial_banner=use_banner if allow_cross_line else None,
                helpers=helpers,
                initial_cols=use_cols if allow_cross_line else None,
                initial_note_span=use_note_span if allow_cross_line else None,
                initial_had_data=use_table_had_data if allow_cross_line else False,
                mask_fiscal_year_ranges=preserve_headers_across_blanks,
            )
            all_entries.extend(panel_entries)
            if allow_cross_line and preserve_headers_across_blanks and end_cols:
                pending_cols = end_cols
                pending_note_span = end_note_span
                pending_table_had_data = end_table_had_data
                pending_banner = end_banner if end_banner.span is not None else None
            elif allow_cross_line and not had_data and end_banner.span is not None:
                pending_banner = end_banner
            next_panel_id += 1
        prev_block_end_line = block[-1].line_idx

    return all_entries


def resolve_bracketed_dollar_anchors(
    target: ReconstructedEntry,
    page_entries: list[ReconstructedEntry],
) -> tuple[tuple[str, tuple[int, int]], tuple[str, tuple[int, int]]] | None:
    """V3-B ONLY: resolve literal ``$`` when nearest explicit anchors above AND below agree.

    Strict invariants:
    - Same verified ``(evidence_id, table_id, panel_id, scope_id, col_index, periods,
      subcolumn_tokens, scales, quantity_class)``.
    - Distinct original rows for upper anchor, target, and lower anchor.
    - Both nearest explicit cell currency anchors above and below show ONLY literal ``$``
      (never inferred/banner currencies, never ``US$``/``€``/``S$``/mixed).
    - Zero competing non-``$`` explicit currencies in the same column scope.
    - Zero uncertain alignment, noisy OCR, or conflicting headers.
    """
    if (
        not target.in_table
        or target.table_id is None
        or target.col_index is None
        or target.row_index is None
        or target.alignment_uncertain
        or target.header_noisy_ocr
        or target.header_conflicting
        or not target.periods
        or target.quantity_class not in ("monetary", "per_share")
        or bool(target.currencies)
    ):
        return None

    same_col = [
        e
        for e in page_entries
        if e.evidence_id == target.evidence_id
        and e.in_table
        and e.table_id == target.table_id
        and e.panel_id == target.panel_id
        and e.col_index == target.col_index
        and e.periods == target.periods
        and e.subcolumn_tokens == target.subcolumn_tokens
        and e.row_index is not None
    ]

    # Reject if any cell in the same column/scope/scale exhibits a competing non-'$' explicit currency.
    for e in same_col:
        if e.scope_id == target.scope_id and e.scales == target.scales and e.explicit_cell_currencies:
            if e.explicit_cell_currencies != (("$", "AMBIG:$"),):
                return None

    above = sorted(
        (e for e in same_col if e.row_index is not None and e.row_index < target.row_index),
        key=lambda e: e.row_index or 0,
        reverse=True,
    )
    below = sorted(
        (e for e in same_col if e.row_index is not None and e.row_index > target.row_index),
        key=lambda e: e.row_index or 0,
    )

    def _find_nearest_literal_dollar(rows: list[ReconstructedEntry]) -> ReconstructedEntry | None:
        for e in rows:
            if e.scope_id != target.scope_id:
                return None
            if e.alignment_uncertain or e.header_noisy_ocr or e.header_conflicting:
                return None
            if e.explicit_cell_currencies:
                if e.row_line_index == target.row_line_index:
                    return None
                if e.explicit_cell_currencies != (("$", "AMBIG:$"),):
                    return None
                if e.quantity_class != target.quantity_class or e.scales != target.scales:
                    return None
                if not e.cell_span or not e.cell_offsets or "$" not in e.cell_span:
                    return None
                return e
        return None

    upper = _find_nearest_literal_dollar(above)
    lower = _find_nearest_literal_dollar(below)
    if upper is None or lower is None:
        return None
    if upper.row_line_index == lower.row_line_index:
        return None
    assert upper.cell_span is not None and upper.cell_offsets is not None
    assert lower.cell_span is not None and lower.cell_offsets is not None
    return (upper.cell_span, upper.cell_offsets), (lower.cell_span, lower.cell_offsets)
