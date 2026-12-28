"""CLI mode boundaries. Replace only input loading for synthetic execution."""

import runpy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from al_discovery.cache import FeatureCache
from al_discovery.study_config import StudyConfig

ROOT = Path(__file__).resolve().parents[1]
MAIN = runpy.run_path(str(ROOT / "scripts/run_study.py"))["main"]
CONFIG = ["--config", str(ROOT / "configs/pilot.yaml")]


@pytest.mark.parametrize(
    "arguments,status",
    [
        (["--help"], 0),
        ([], 2),
        (["start"], 2),
        (["resume", *CONFIG], 2),
        (["invalid", *CONFIG], 2),
        (["dry-run", *CONFIG, "--synthetic"], 2),
        (["check-config", "--config", "nonexistent.yaml"], 1),
    ],
)
def test_argument_handling(
    arguments: list[str], status: int, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as exc:
        MAIN(arguments)
    assert exc.value.code == status
    if not status:
        output = capsys.readouterr().out
        for word in ("start", "resume", "validate", "summarize", "--source-commit"):
            assert word in output


@pytest.mark.parametrize("mode", ["check-config", "dry-run"])
def test_inspection_is_offline(
    tmp_path: Path, mode: str, capsys: pytest.CaptureFixture
) -> None:
    bomb = Mock(side_effect=AssertionError)
    with patch.dict(MAIN.__globals__, load_cache=bomb, run_study=bomb):
        MAIN([mode, *CONFIG, "--output-root", str(tmp_path / "offline")])
    assert not list(tmp_path.iterdir())
    output = capsys.readouterr().out
    assert "pilot" in output
    if mode == "dry-run":
        assert "runs=5 pairs=1 checkpoints_per_run=21 checkpoints=105" in output


def test_explicit_operations(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache
) -> None:
    args = [
        *CONFIG,
        "--cache-root",
        "fixture",
        "--output-root",
        str(tmp_path),
        "--study-id",
        "id",
    ]
    loader = Mock(return_value=study_cache)
    with patch.dict(
        MAIN.__globals__, load_cache=loader, load_study_config=lambda _: study_config
    ):
        with pytest.raises(SystemExit) as missing:
            MAIN(["resume", *args])
        assert missing.value.code == 1
        with patch("al_discovery.study.run_experiment", side_effect=KeyboardInterrupt):
            with pytest.raises(SystemExit) as interrupt:
                MAIN(["start", *args])
            assert interrupt.value.code == 130
        with pytest.raises(SystemExit) as incomplete:
            MAIN(["validate", *args])
        assert incomplete.value.code == 1
        MAIN(["resume", *args])
        with patch("al_discovery.study.run_experiment", side_effect=AssertionError):
            for mode in ("validate", "summarize", "resume"):
                MAIN([mode, *args])
        assert loader.call_count == 7
    assert (tmp_path / "synthetic/id/summaries/runs.csv").is_file()


def test_bad_cache_exits_without_results(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        MAIN(
            [
                "start",
                *CONFIG,
                "--cache-root",
                str(tmp_path / "missing"),
                "--output-root",
                str(tmp_path),
                "--study-id",
                "id",
            ]
        )
    assert exc.value.code == 1
    assert not list(tmp_path.iterdir())


def test_validation_statuses(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache,
    capsys: pytest.CaptureFixture,
) -> None:
    args = [
        *CONFIG, "--cache-root", "fixture", "--output-root", str(tmp_path),
        "--study-id", "id",
    ]
    folder = tmp_path / "synthetic/id/summaries"
    with patch.dict(
        MAIN.__globals__, load_cache=lambda _: study_cache,
        load_study_config=lambda _: study_config,
    ):
        MAIN(["start", *args])
        MAIN(["validate", *args])
        assert "Verified complete records and summaries" in capsys.readouterr().out
        for message in ("Corrupt summaries", "Incomplete summary", "No summaries"):
            if message.startswith("Corrupt"):
                (folder / "complete.json").write_text("{}")
            elif message.startswith("Incomplete"):
                (folder / "complete.json").unlink()
            else:
                for file in folder.glob("*.csv"):
                    file.unlink()
            with pytest.raises(SystemExit) as exc:
                MAIN(["validate", *args])
            assert exc.value.code == 1
            error = capsys.readouterr().err
            assert message in error and "Regenerate with summarize" in error
