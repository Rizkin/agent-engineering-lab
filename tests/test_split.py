import subprocess
import sys
from pathlib import Path

import pytest

from books.split import BadSplit, oversized, split_chapters

ROOT = Path(__file__).resolve().parents[1]


def test_empty_text_has_no_chapters():
    assert split_chapters("") == []


def test_number_line_with_title_on_next_line_is_one_chapter():
    text = "Chapter 1\nAlpha\n\nFirst paragraph.\n"
    assert split_chapters(text) == [("Alpha", "First paragraph.")]


def test_two_number_line_chapters_keep_their_order_and_bodies():
    text = (
        "Chapter 1\nAlpha\n\nFirst paragraph.\n\n"
        "Chapter 2\nBeta\n\nSecond paragraph.\n"
    )
    assert split_chapters(text) == [
        ("Alpha", "First paragraph."),
        ("Beta", "Second paragraph."),
    ]


def test_inline_titles_follow_colon_or_period():
    text = (
        "Chapter 1: Gamma\n\nThird paragraph.\n\n"
        "Chapter 2. Delta\n\nFourth paragraph.\n"
    )
    assert split_chapters(text) == [
        ("Gamma", "Third paragraph."),
        ("Delta", "Fourth paragraph."),
    ]


def test_repeated_running_header_for_the_open_chapter_starts_no_new_chapter():
    text = (
        "Chapter 1\nAlpha\n\nFirst paragraph.\n\n"
        "Chapter 1\n\nStill the first chapter.\n\n"
        "Chapter 2\nBeta\n\nSecond paragraph.\n"
    )
    assert split_chapters(text) == [
        ("Alpha", "First paragraph.\n\nChapter 1\n\nStill the first chapter."),
        ("Beta", "Second paragraph."),
    ]


def test_close_toc_entries_before_the_first_chapter_are_ignored():
    text = (
        "Contents\n"
        "Chapter 1: Alpha\n"
        "Chapter 2: Beta\n"
        "\n"
        "Chapter 1: Alpha\n"
        "\n"
        "First paragraph.\n"
        "\n"
        "Chapter 2: Beta\n"
        "\n"
        "Second paragraph.\n"
    )
    assert split_chapters(text) == [
        ("Alpha", "First paragraph."),
        ("Beta", "Second paragraph."),
    ]


def test_cli_writes_one_zero_padded_slug_file_per_chapter(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text(
        "Chapter 1: Alpha\n\n"
        + "First.\n" * 200
        + "\nChapter 2. Beta Two!\n\n"
        + "Second.\n" * 200,
        encoding="utf-8",
    )
    out = tmp_path / "chapters"
    result = subprocess.run(
        [sys.executable, "tools/split_books.py", str(source), str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "2"
    assert sorted(path.name for path in out.iterdir()) == [
        "01-alpha.txt",
        "02-beta-two.txt",
    ]


def test_cli_refuses_an_output_directory_inside_the_git_repo(tmp_path):
    import shutil
    import tempfile

    source = tmp_path / "book.txt"
    source.write_text("Chapter 1: Alpha\n\nFirst.\n", encoding="utf-8")
    out = Path(tempfile.mkdtemp(dir=ROOT, prefix="out-check-"))
    try:
        result = subprocess.run(
            [sys.executable, "tools/split_books.py", str(source), str(out)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert list(out.iterdir()) == []
    finally:
        shutil.rmtree(out)


def test_cli_bad_split_exits_two_without_creating_the_output_directory(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text(
        "Chapter 1: Alpha\n\n"
        + "a" * 2000
        + "\n\nChapter 3: Gamma\n\n"
        + "c" * 2000
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "chapters"
    result = subprocess.run(
        [sys.executable, "tools/split_books.py", str(source), str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert not out.exists()
    assert f"cannot split {source}" in result.stderr
    assert "missing chapter 2" in result.stderr


def test_cli_warns_about_an_oversized_chapter_but_still_succeeds(tmp_path):
    normal = "n" * 1024
    source = tmp_path / "book.txt"
    source.write_text(
        f"Chapter 1: Alpha\n\n{normal}\n\n"
        f"Chapter 2: Beta\n\n{normal}\n\n"
        f"Chapter 3: Gamma\n\n{'h' * 6144}\n",
        encoding="utf-8",
    )
    out = tmp_path / "chapters"
    result = subprocess.run(
        [sys.executable, "tools/split_books.py", str(source), str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert (
        "warning: Gamma is 6 KB, much larger than the median" in result.stderr
    )
    assert len(list(out.iterdir())) == 3


def test_leading_text_spaces_and_page_break_before_first_chapter_are_dropped():
    text = "Unrelated opening.\n\n  \f  Chapter 1. Epsilon\n\nFifth paragraph.\n"
    assert split_chapters(text) == [("Epsilon", "Fifth paragraph.")]


def test_cross_reference_line_inside_a_chapter_is_not_a_heading():
    text = (
        "Chapter 1: Alpha\n\n"
        "Chapter 5: Something\n\n"
        "Still alpha.\n\n"
        "Chapter 2: Beta\n\nSecond.\n\n"
        "Chapter 3: Gamma\n\nThird.\n\n"
        "Chapter 4: Delta\n\nFourth.\n\n"
        "Chapter 5: Epsilon\n\nFifth.\n"
    )
    chapters = split_chapters(text)
    assert [title for title, _ in chapters] == [
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
        "Epsilon",
    ]
    assert "Chapter 5: Something" in chapters[0][1]


def test_out_of_run_chapter_number_stays_in_the_open_chapter_body():
    text = (
        "Chapter 1: Alpha\n\nFirst.\n\n"
        "Chapter 2: Beta\n\nSecond.\n\n"
        "Chapter 3: Gamma\n\n"
        "Chapter 2: Beta\n\n"
        "Still gamma.\n"
    )
    chapters = split_chapters(text)
    assert [title for title, _ in chapters] == ["Alpha", "Beta", "Gamma"]
    assert "Chapter 2: Beta" in chapters[2][1]


def test_gap_in_chapter_numbers_raises_bad_split_naming_the_missing_chapter():
    text = (
        "Chapter 1: Alpha\n\nFirst.\n\n"
        "Chapter 2: Beta\n\nSecond.\n\n"
        "Chapter 4: Delta\n\nFourth.\n"
    )
    with pytest.raises(BadSplit, match="3"):
        split_chapters(text)


def test_min_body_rejects_a_short_chapter_and_names_it():
    text = (
        "Chapter 1: Alpha\n\n"
        + "a" * 10
        + "\n\nChapter 2: Beta\n\n"
        + "b" * 50
        + "\n"
    )
    with pytest.raises(BadSplit, match="Alpha"):
        split_chapters(text, min_body=40)


def test_non_empty_text_without_chapter_headings_raises():
    with pytest.raises(BadSplit, match="no chapter headings found"):
        split_chapters("Just prose, no chapter headings here.\n")
    assert split_chapters("") == []


def test_oversized_flags_a_chapter_six_times_the_median():
    from books.split import oversized

    chapters = [("Alpha", "a" * 100), ("Beta", "b" * 100), ("Huge", "c" * 600)]
    assert oversized(chapters) == [("Huge", 600)]


def test_cli_near_empty_chapter_exits_two_without_creating_the_output_directory(
    tmp_path,
):
    normal = "n" * 1024
    source = tmp_path / "book.txt"
    source.write_text(
        f"Chapter 1: Alpha\n\n{normal}\n\nChapter 2: Beta\n\ntiny\n",
        encoding="utf-8",
    )
    out = tmp_path / "chapters"
    result = subprocess.run(
        [sys.executable, "tools/split_books.py", str(source), str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "Beta" in result.stderr
    assert not out.exists()


def test_oversized_does_not_flag_a_chapter_exactly_five_times_the_median():
    chapters = [("a", "x" * 10), ("b", "x" * 10), ("c", "x" * 50)]
    assert oversized(chapters) == []
