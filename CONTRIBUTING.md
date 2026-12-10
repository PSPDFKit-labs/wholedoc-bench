# Contributing

This guide is for parser vendors who add or change a provider, and for any other pull request.
Read it before you open the pull request.

## How a pull request moves

1. Open the pull request as a **draft** while you work on it.
2. When it is ready, click **Ready for review**. A workflow then adds the `ready for review`
   label. Maintainers review only pull requests with this label.
3. If a maintainer requests changes, the label changes to `waiting on author`.
4. Push the fixes as new commits, answer each comment, and click **Re-request review**. The
   workflow adds `ready for review` again.

Do not force-push while a review is open. A force-push detaches the review comments from the
code.

### Labels

| Label | Who sets it | Meaning |
|---|---|---|
| `ready for review` | The author, with **Ready for review** or **Re-request review** | A maintainer reviews it next. |
| `waiting on author` | A maintainer | The maintainer requested changes. The author acts next. |
| `blocked` | A maintainer | It waits on a maintainer decision, for example a schema change. |
| `provider` | A maintainer | It adds or changes a parser adapter. |
| `dependencies` | A maintainer | It changes `pyproject.toml` or `uv.lock`. |

GitHub does not let authors from a fork set labels. The
[review labels workflow](.github/workflows/review-labels.yml) sets `ready for review` for them.
Converting the pull request back to a draft removes the label.

Maintainers find the review queue with
[`is:pr is:open label:"ready for review"`](https://github.com/PSPDFKit-labs/wholedoc-bench/pulls?q=is%3Apr+is%3Aopen+label%3A%22ready+for+review%22).

## Add a provider

One pull request adds one provider. Look at an existing provider of the same kind first:
`reducto.py` for a cloud API, `anthropic.py` for an SDK, `local.py` for a local parser.

| File | What to add |
|---|---|
| `src/wholedoc_bench/providers/<name>.py` | The `Provider` subclass: `fetch`, `normalize`, and `usage` and `meters` if the parser costs money |
| `src/wholedoc_bench/providers/__init__.py` | The class in `PROVIDERS` and `__all__` |
| `tests/providers/test_<name>.py` | The tests below |
| `tests/test_cli.py` | The name in the registry list |
| `configs/<name>/*.json` | One file for each setting you want ranked |
| `prices/<name>.toml` | A rate for every meter |
| `pyproject.toml` and `uv.lock` | An extra, only if the provider needs a package |
| `README.md` | A row in [Supported parsers](README.md#supported-parsers), and the key in [API keys](README.md#api-keys) |
| `.env.example` | The key, if the provider needs one |

### Provider rules

- **`prepare` stops a bad run early.** It checks every key with `require_env`, and checks that
  the extra is installed. Without the check, `run` writes the manifest and then every document
  fails at fetch.
- **The default config is the one to rank.** A run without `--config` must use the setting you
  want on the leaderboard. Put the other settings in `configs/<name>/`.
- **Price every token and page.** Give each model or add-on with its own rate a separate meter.
  If the parser sends some pages to a second model, count those tokens on their own meters. Give
  each rate `effective`, `checked` and a `source` URL.
- **Keep the raw response.** `fetch` saves everything that `normalize` and `usage` read, so
  `run --from-raw` can convert the response again offline.

### Tests

- `normalize` on a raw response that has each element type the parser returns.
- `fetch` with a fake client or a fake module in `sys.modules`. The test checks the call
  arguments and the saved payload. `fetch` is the only code that calls the parser's API.
- `usage` with every meter, including a response that uses more than one model.
- `prepare` without the key and without the extra.

## Dependencies and `uv.lock`

All extras share one `uv.lock`. A careless lock change can move another parser to a different
version, and its results then change.

- **Pin a local parser exactly** (`==`), as `docling` and `pymupdf` are. A package that parses
  documents in the benchmark process needs the same pin. A version bump comes as its own pull
  request.
- **Do not change another provider's stack.** Your extra can need a newer version of a package
  that another extra uses. Then pin that package at its current version in the other extra.
  Also declare the two extras as conflicting, so that uv resolves them separately:

  ```toml
  [tool.uv]
  conflicts = [[{ extra = "parsers" }, { extra = "<name>" }]]
  ```

- **Do not resolve a `uv.lock` conflict by hand.** Take the lock from main and make it again:

  ```bash
  git fetch origin
  git rebase origin/main
  git checkout origin/main -- uv.lock   # when the rebase stops on uv.lock
  uv lock
  git add uv.lock
  git rebase --continue
  ```

- **Check that no existing package moved.** This command must print nothing:

  ```bash
  git diff origin/main -- uv.lock | grep -E '^-(name|version) = '
  ```

  A line here means that your change removed a package or changed its version.

## Before you click Ready for review

Rebase on the latest `main`, and run:

```bash
uv sync --extra <name>    # leave out --extra if the provider needs no package
uv run pre-commit run --all-files
uv run pytest
uv run pyright src/wholedoc_bench/providers/<name>.py tests/providers/test_<name>.py
```

The leaderboard ranks only runs that the maintainers make. Your scores in the pull request help
the review. They do not go on the leaderboard.
