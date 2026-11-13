import re
import statistics

_HEADING = re.compile(r"^\s*Chapter\s+(\d+)\s*(?:[:.]\s*(.+?))?\s*$")
_TOC_GAP = 40


class BadSplit(ValueError):
    pass


def _number(match: re.Match) -> int:
    return int(match.group(1))


def _drop_toc(starts: list[tuple[int, re.Match]]) -> list[tuple[int, re.Match]]:
    if len(starts) < 2:
        return starts
    prefix_end = 1
    while prefix_end < len(starts):
        gap = starts[prefix_end][0] - starts[prefix_end - 1][0]
        increasing = _number(starts[prefix_end][1]) > _number(starts[prefix_end - 1][1])
        if gap >= _TOC_GAP or not increasing:
            break
        prefix_end += 1
    first_number = _number(starts[0][1])
    repeats = any(_number(match) == first_number for _, match in starts[prefix_end:])
    if prefix_end >= 2 and repeats:
        return starts[prefix_end:]
    return starts


def _drop_open_chapter_repeats(
    starts: list[tuple[int, re.Match]],
) -> list[tuple[int, re.Match]]:
    kept = []
    open_number = None
    for start, match in starts:
        number = _number(match)
        if number != open_number:
            kept.append((start, match))
            open_number = number
    return kept


def _in_run(starts: list[tuple[int, re.Match]]) -> list[tuple[int, re.Match]]:
    accepted = []
    expected = 1
    for start, match in starts:
        if _number(match) == expected:
            accepted.append((start, match))
            expected += 1
    if accepted and any(_number(match) > expected - 1 for _, match in starts):
        raise BadSplit(f"missing chapter {expected}")
    return accepted


def oversized(
    chapters: list[tuple[str, str]], factor: float = 5
) -> list[tuple[str, int]]:
    if not chapters:
        return []
    median = statistics.median(len(body) for _, body in chapters)
    return [
        (title, len(body))
        for title, body in chapters
        if len(body) > factor * median
    ]


def split_chapters(text: str, min_body: int = 0) -> list[tuple[str, str]]:
    lines = text.splitlines()
    matches = [(index, _HEADING.match(line)) for index, line in enumerate(lines)]
    starts = [(index, match) for index, match in matches if match]
    starts = _in_run(_drop_open_chapter_repeats(_drop_toc(starts)))
    if not starts:
        if text.strip():
            raise BadSplit("no chapter headings found")
        return []
    chapters = []
    for position, (start, match) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        if match.group(2) is not None:
            title = match.group(2).strip()
            body_start = start + 1
        else:
            title_index = start + 1
            while title_index < end and not lines[title_index].strip():
                title_index += 1
            title = lines[title_index].strip() if title_index < end else ""
            body_start = title_index + 1
        body = "\n".join(lines[body_start:end]).strip()
        chapters.append((title, body))
    for title, body in chapters:
        if min_body > 0 and len(body) < min_body:
            raise BadSplit(f"chapter {title!r} is shorter than {min_body} characters")
    return chapters
