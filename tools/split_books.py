import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from books.split import BadSplit, oversized, split_chapters


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "untitled"


def _inside_git_repo(path: Path) -> bool:
    resolved = path.resolve()
    return any((parent / ".git").exists() for parent in (resolved, *resolved.parents))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("outdir")
    args = parser.parse_args(argv)
    outdir = Path(args.outdir)
    if _inside_git_repo(outdir):
        parser.error(f"refusing to write inside the git repo: {outdir}")

    text = Path(args.input).read_text(encoding="utf-8")
    try:
        chapters = split_chapters(text, min_body=1024)
    except BadSplit as error:
        print(f"cannot split {args.input}: {error}", file=sys.stderr)
        return 2
    outdir.mkdir(parents=True, exist_ok=True)
    for index, (title, body) in enumerate(chapters, start=1):
        (outdir / f"{index:02d}-{_slug(title)}.txt").write_text(body, encoding="utf-8")
    for title, size in oversized(chapters):
        print(
            f"warning: {title} is {round(size / 1024)} KB, much larger than the median",
            file=sys.stderr,
        )
    print(len(chapters))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
