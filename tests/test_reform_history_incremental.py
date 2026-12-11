"""Every version of a law must land where the source gives them all one id.

Chile's BCN publishes no amending acts: it returns one consolidated document per
law in which each article carries the date of the version it is on. The reforms
are derived by grouping articles by that date, and every one of them names the
law's own id as its ``Source-Id`` — so all of a law's versions share the
``(Source-Id, Norm-Id)`` pair.

``commit_one`` keyed its idempotency check on that pair, and ``GitRepo.commit``
adds each pair to its cache as it commits. The first version landed and every
later one was skipped as already published — on an empty repo too, and without a
word. ``commit_one`` is what ``commit_all`` (``--no-fast``), ``reprocess`` and
``bootstrap_from_local_xml`` go through. ``commit_all_fast`` keys on the date via
``_published`` and never had it.
"""

from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path

import pytest

from legalize.config import load_config
from legalize.models import (
    Block,
    NormMetadata,
    NormStatus,
    Paragraph,
    ParsedNorm,
    Rank,
    Reform,
    Version,
)
from legalize.pipeline import UndatedHistory, commit_all, reprocess
from legalize.storage import save_structured_json
from legalize.transformer.slug import norm_to_filepath

IDENTIFIER = "CL-213004"
VERSIONS = [date(2003, 7, 30), date(2023, 12, 11), date(2025, 7, 11), date(2026, 2, 5)]


def _norm(dates: list[date]) -> ParsedNorm:
    """A law whose every version is reported under the law's own id, as BCN does."""
    return ParsedNorm(
        metadata=NormMetadata(
            title="Ley de bases sobre contratos administrativos de suministro",
            short_title="Ley 19.886",
            identifier=IDENTIFIER,
            country="cl",
            rank=Rank.LEY,
            publication_date=dates[0],
            status=NormStatus.IN_FORCE,
            department="Ministerio de Hacienda",
            source="https://www.bcn.cl/leychile/navegar?idNorma=213004",
        ),
        blocks=(
            Block(
                id="a1",
                block_type="precepto",
                title="Artículo 1",
                versions=tuple(
                    Version(
                        norm_id=IDENTIFIER,
                        publication_date=when,
                        effective_date=when,
                        paragraphs=(Paragraph(css_class="parrafo", text=f"texto de {when}"),),
                    )
                    for when in dates
                ),
            ),
        ),
        reforms=tuple(
            Reform(date=when, norm_id=IDENTIFIER, affected_blocks=("a1",)) for when in dates
        ),
    )


FILE = norm_to_filepath(_norm(VERSIONS).metadata)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _subjects(repo: Path) -> list[str]:
    log = _git(repo, "log", "--reverse", "--format=%s", "main")
    return [line for line in log.splitlines() if line.startswith(("[bootstrap]", "[reform]"))]


def _text_by_date(repo: Path) -> dict[str, str]:
    """The law's text at each of its commits, keyed by the commit's date."""
    log = _git(repo, "log", "--reverse", "--format=%H %ad", "--date=short", "main", "--", FILE)
    return {
        day: _git(repo, "show", f"{sha}:{FILE}")
        for sha, day in (line.split() for line in log.splitlines())
    }


def _leave_only_the_bootstrap(repo: Path) -> None:
    """What the bug left behind: the law's first commit and none of its reforms."""
    first = _git(repo, "rev-list", "--max-parents=0", "main")
    _git(repo, "reset", "-q", "--hard", first)


@pytest.fixture
def corpus(tmp_path):
    """A config pointing at an empty repo, an empty data dir and a private state file."""
    data, repo, state = tmp_path / "data", tmp_path / "repo", tmp_path / "state.json"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    config = tmp_path / "config.yaml"
    config.write_text(
        f'countries:\n  cl:\n    repo_path: "{repo}"\n    data_dir: "{data}"\n'
        f'    state_path: "{state}"\n'
    )
    return load_config(str(config)), repo, data


def test_every_version_lands_when_the_source_gives_them_one_id(corpus):
    config, repo, data = corpus
    save_structured_json(data, _norm(VERSIONS))

    assert commit_all(config, "cl") == 4

    subjects = _subjects(repo)
    assert len(subjects) == 4, "a law's later versions were dropped as already published"
    assert subjects[0].startswith("[bootstrap]")
    assert [s[:8] for s in subjects[1:]] == ["[reform]"] * 3


def test_a_new_version_lands_on_a_repo_that_already_holds_the_earlier_ones(corpus):
    """The incremental case: the law is published, and one more reform arrives."""
    config, repo, data = corpus
    save_structured_json(data, _norm(VERSIONS[:3]))
    assert commit_all(config, "cl") == 3

    save_structured_json(data, _norm(VERSIONS))
    assert commit_all(config, "cl") == 1, "the new version was skipped as already published"

    assert len(_subjects(repo)) == 4
    assert _git(repo, "log", "-1", "--format=%ad", "--date=short", "main") == "2026-02-05"


def test_republishing_the_same_versions_adds_nothing(corpus):
    config, repo, data = corpus
    save_structured_json(data, _norm(VERSIONS))
    commit_all(config, "cl")

    assert commit_all(config, "cl") == 0, "idempotency was traded away for the fix"
    assert len(_subjects(repo)) == 4


def test_a_repo_the_bug_left_with_only_the_bootstrap_gets_its_reforms(corpus):
    """Committing on top of the bug's output rebuilds the same history, date by date."""
    config, repo, data = corpus
    save_structured_json(data, _norm(VERSIONS))
    commit_all(config, "cl")
    expected = _text_by_date(repo)

    _leave_only_the_bootstrap(repo)
    assert len(_subjects(repo)) == 1

    assert commit_all(config, "cl") == 3
    assert _text_by_date(repo) == expected


def test_reprocess_restores_the_reforms_of_a_law_the_bug_left_bare(corpus, monkeypatch):
    """The only repair path the commit-integrity rule allows goes through commit_one."""
    config, repo, data = corpus
    save_structured_json(data, _norm(VERSIONS))
    commit_all(config, "cl")
    _leave_only_the_bootstrap(repo)

    # The re-download is not what is under test: the JSON on disk is already current.
    monkeypatch.setattr("legalize.pipeline.generic_fetch_one", lambda *a, **k: object())

    assert reprocess(config, "cl", [IDENTIFIER], "reform history") == 3
    assert len(_subjects(repo)) == 4


def test_history_without_source_date_stops_instead_of_guessing(corpus):
    """A commit with no Source-Date matches no dated version.

    Committing on top would re-render the law's first version over its own
    published text — ``git commit`` then fails on an empty change — so the run
    stops with a message that names the law and the way out.
    """
    config, repo, data = corpus
    save_structured_json(data, _norm(VERSIONS))
    commit_all(config, "cl")
    _leave_only_the_bootstrap(repo)

    message = _git(repo, "log", "-1", "--format=%B", "main")
    undated = "\n".join(
        line for line in message.splitlines() if not line.startswith("Source-Date:")
    )
    _git(
        repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--amend", "-m", undated
    )

    with pytest.raises(UndatedHistory, match=IDENTIFIER):
        commit_all(config, "cl")
    assert len(_subjects(repo)) == 1, "it committed on top of a history it could not read"


def test_two_reforms_on_one_date_collapse_into_one_commit(corpus):
    """Two versions dated the same day render the same text, so one commit.

    The key is counted, like ``_published``, so it lets the second one reach
    the renderer. It is ``write_and_add`` that finds the text unchanged and
    skips it. Pinned so the counted key is not read as a promise of two commits.
    """
    config, repo, data = corpus
    same_day = [date(2003, 7, 30), date(2023, 12, 11), date(2023, 12, 11)]
    save_structured_json(data, _norm(same_day))

    assert commit_all(config, "cl") == 2
    assert len(_subjects(repo)) == 2
