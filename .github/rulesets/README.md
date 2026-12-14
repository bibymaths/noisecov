# Repository rulesets

The source of the rulesets configured on GitHub. Editing these files changes nothing by
itself; apply them with the GitHub CLI.

```bash
gh api repos/bibymaths/noisecov/rulesets                      # list, with ids
gh api --method POST repos/bibymaths/noisecov/rulesets --input .github/rulesets/main.json
gh api --method PUT repos/bibymaths/noisecov/rulesets/ID --input .github/rulesets/main.json
```

- **Protect main:** no deletion or force push; pull request with the CI checks. Repository
  admins can bypass.
- **Protect release tags:** `v*` tags cannot be moved or deleted, by anyone. To redo a release
  that failed before publishing, disable the ruleset in the repository settings first.

If a CI job is renamed, update `required_status_checks` and apply again.
