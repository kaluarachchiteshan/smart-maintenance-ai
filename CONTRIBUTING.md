# Contributing

## Branching strategy

The project follows **GitFlow**, a branching model widely used for industrial
software with planned releases.

```
main      ●─────────────────────●──────────────●   (production, tagged vX.Y.Z)
           \                   / \            /
release     \          ●──────●   \  hotfix ●
             \        /             \      /
develop       ●──●──●──●──●──●──●──●──●──●──●   (integration, default branch)
                 \  /     \    /
feature           ●●        ●●●
```

| Branch            | Created from | Merges into          | Purpose |
|-------------------|--------------|----------------------|---------|
| `main`            | -            | -                    | Production-ready code. Every merge is a tagged release. Protected. |
| `develop`         | `main`       | -                    | Integration branch and **default branch**. Protected; CI must pass. |
| `feature/<scope>` | `develop`    | `develop` (squash)   | New functionality, e.g. `feature/lstm-model` |
| `fix/<scope>`     | `develop`    | `develop` (squash)   | Non-urgent bug fixes |
| `docs/`, `chore/`, `ci/`, `test/` | `develop` | `develop` (squash) | Docs, tooling, pipelines, tests |
| `release/vX.Y.Z`  | `develop`    | `main` (merge commit) and back to `develop` | Release hardening: version bump, changelog |
| `hotfix/<scope>`  | `main`       | `main` and `develop` | Urgent production fixes |

Rules:

- Never commit directly to `main` or `develop`; open a pull request.
- Feature PRs are **squash-merged** to keep `develop` linear.
- Release and hotfix PRs into `main` use a **merge commit** and are tagged
  with a semantic version (`v1.2.0`).

## Commit messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(models): add LSTM RUL regressor
fix(data): handle missing operating settings
docs: describe the work-order lifecycle
```

## Pull requests

1. Branch from the latest `develop` (or `main` for hotfixes).
2. Keep each PR focused on one change.
3. Fill in the PR template and make sure CI is green.
4. PRs are squash-merged to keep `main` linear.

## Local checks

```bash
ruff check . && ruff format --check .
pytest
```
