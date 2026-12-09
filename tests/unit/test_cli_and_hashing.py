from __future__ import annotations

from pathlib import Path

import pytest

from opticast.cli import build_parser
from opticast.utils.hashing import sha256_file, sha256_mapping


def test_parser_knows_day1_commands() -> None:
    parser = build_parser()
    assert parser.parse_args(["data"]).command == "data"
    args = parser.parse_args(["data-synthetic", "--days", "90", "--seed", "3"])
    assert (args.days, args.seed) == (90, 3)


def test_parser_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_file_hash_known_value(tmp_path: Path) -> None:
    path = tmp_path / "x.txt"
    path.write_bytes(b"abc")
    assert sha256_file(path) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_mapping_hash_ignores_key_order() -> None:
    assert sha256_mapping({"a": 1, "b": [2, 3]}) == sha256_mapping({"b": [2, 3], "a": 1})
    assert sha256_mapping({"a": 1}) != sha256_mapping({"a": 2})
