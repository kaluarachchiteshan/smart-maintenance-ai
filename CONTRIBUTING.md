# Contributing

## Branching strategy

The project uses **trunk-based development** with short-lived branches,
the workflow used by most industrial ML and platform teams.

| Branch            | Purpose                                   |
|-------------------|-------------------------------------------|
| `main`            | Always releasable. Protected; changes land only via pull request after CI passes. |
| `feature/<scope>` | New functionality, e.g. `feature/lstm-model` |
| `fix/<scope>`     | Bug fixes                                 |
| `docs/<scope>`    | Documentation only                        |
| `chore/<scope>`   | Tooling, dependencies, refactors          |
| `ci/<scope>`      | Pipelines and automation                  |
| `test/<scope>`    | Test-only changes                         |
| `release/vX.Y.Z`  | Release preparation when a hardening period is needed |

Releases are cut from `main` with semantic-version tags (`v1.2.0`).

## Commit messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(models): add LSTM RUL regressor
fix(data): handle missing operating settings
docs: describe the work-order lifecycle
```

## Pull requests

1. Branch from the latest `main`.
2. Keep each PR focused on one change.
3. Fill in the PR template and make sure CI is green.
4. PRs are squash-merged to keep `main` linear.

## Local checks

```bash
ruff check . && ruff format --check .
pytest
```
