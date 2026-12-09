# Contributing

1. Branch from `main`: `feat/…`, `fix/…`, `docs/…` or `chore/…`. Never commit to `main`.
2. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/).
3. `make check` (lint, types, tests) must pass before opening a PR.
4. PR description: what, why, testing, screenshots if relevant, linked issue.
5. Scientific rules in `CLAUDE.md` apply to every change: in particular, nothing may read
   the test fold (F4) except `scripts/evaluate_test.py` after the pre-registration tag.
