# Contributing

Scientific changes need a stated estimand, model assumptions, and validation against known
ground truth. A heatmap or a file-existence assertion is not sufficient evidence.

```bash
uv sync --all-groups
uv run ruff format .
uv run ruff check .
uv run pytest
uv run zensical build
uv run python tools/build_llms.py   # after changing the API, docstrings or docs
python3 tools/build_brand.py   # only when the artwork changes
uv build
```

Add deterministic tests for numerical changes. For stochastic recovery tests, use error
metrics and tolerances justified by sample size rather than exact floating-point equality.
Public APIs require type hints and NumPy-style docstrings. New dependencies need a concrete
reason and should remain optional when they serve only one integration.

Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Releasing

One-time setup, outside this repository: a PyPI trusted publisher for owner `bibymaths`,
repository `noisecov`, workflow `release.yml` and environment `pypi` (or no environment), and
the repository switched on in Zenodo's GitHub settings.

1. In one pull request, set the version in `pyproject.toml`, `src/noisecov/__init__.py` and
   `CITATION.cff`, set `date-released` in `CITATION.cff`, run `uv lock`, and date the entry in
   `CHANGELOG.md`.
2. Optionally run the *Release* workflow by hand on `main`; it checks and builds without
   publishing.
3. After merging, tag the commit on `main` and push the tag:
   `git tag v0.1.0 && git push origin v0.1.0`.
4. The workflow publishes to PyPI and then creates the GitHub release. Check that Zenodo
   archived it, and add the DOI to `CITATION.cff` and the README.

A PyPI version cannot be uploaded twice. If publishing succeeded and a later step failed, fix
it by hand instead of re-tagging.
