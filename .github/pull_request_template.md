<!-- Read CONTRIBUTING.md first. Open this pull request as a draft, and click Ready for review when every box is ticked. -->

## What it changes


## Results on the public sample

<!-- For a provider: parser version, the score per track for each config, coverage and cost. Delete this section for other changes. -->

## Checklist

- [ ] The branch is rebased on the latest `main`.
- [ ] `uv run pre-commit run --all-files`, `uv run pytest` and `uv run pyright` on the changed files pass.
- [ ] `git diff origin/main -- uv.lock | grep -E '^-(name|version) = '` prints nothing, or the description says which package moves and why.
- [ ] For a provider: every file in [Add a provider](https://github.com/PSPDFKit-labs/wholedoc-bench/blob/main/CONTRIBUTING.md#add-a-provider) is there, and the tests cover `fetch`, `normalize`, `usage` and `prepare`.
