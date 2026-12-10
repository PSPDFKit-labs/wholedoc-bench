# Contributing

Read this guide before you open a pull request. Most of it is for parser vendors who add or
change a provider.

## How a pull request moves

1. Open the pull request as a **draft** while you work on it.
2. When it is ready, click **Ready for review**. A workflow then adds the `ready for review`
   label. Maintainers review only pull requests with this label.
3. If a maintainer requests changes, the maintainer replaces the label with `waiting on author`.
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
When the author converts the pull request back to a draft, the workflow removes the label.

Maintainers find the review queue with
[`is:pr is:open label:"ready for review"`](https://github.com/PSPDFKit-labs/wholedoc-bench/pulls?q=is%3Apr+is%3Aopen+label%3A%22ready+for+review%22).

## Add a provider

One pull request adds one provider. Read an existing provider of the same kind first.
Use `reducto.py` for a cloud API, `anthropic.py` for an SDK and `local.py` for a local parser.

In this section, `<name>` is your `--provider` name. In file and module names, write it with
underscores. For example, `azure-di` becomes `azure_di.py`.

| File | What to add |
|---|---|
| `src/wholedoc_bench/providers/<name>.py` | The `Provider` subclass with `fetch` and `normalize`. If the parser costs money, also add `meters` and `usage`. |
| `src/wholedoc_bench/providers/__init__.py` | An import of the class. Also add the class to the `PROVIDERS` tuple and to `__all__`. |
| `tests/providers/test_<name>.py` | The tests in [Tests](#tests). |
| `tests/test_cli.py` | `<name>` in the sorted list of `test_every_provider_is_registered_by_its_name`. |
| `configs/<name>/*.json` | One JSON file for each config that you want ranked, for example `default.json`. |
| `prices/<name>.toml` | A rate for each meter that the provider declares. |
| `pyproject.toml` and `uv.lock` | An extra named `<name>`, only if the provider needs a Python package. Then run `uv lock`. |
| `README.md` | A row in the [Supported parsers](README.md#supported-parsers) table. If the parser needs credentials, also add a row to the [API keys](README.md#api-keys) table. The row gives the names of the environment variables, for example `REDUCTO_API_KEY`. Never write a real key. |
| `.env.example` | Each environment variable that the provider reads, with an empty value and a one-line comment. |

### Provider rules

- **`prepare` stops a bad run early.** It calls `require_env` for each environment variable that
  the provider reads. It also tries to import the extra's package. Without these checks, `run`
  writes the manifest and then every document fails at fetch.
- **The default config is the one to rank.** A run without `--config` must use the config that
  you want on the leaderboard. Put each other config in `configs/<name>/`.
- **Price every token and page.** Give a separate meter to each model or add-on that has its own
  rate. If the parser sends some pages to a second model, count the tokens of that model on its
  own meters. Give each rate `effective`, `checked` and a `source` URL.
- **Keep the raw response.** `fetch` saves all the data that `normalize` and `usage` read. Then
  `run --from-raw` can convert the response again offline.

### Tests

Add these tests:

- A `normalize` test with a raw response that has each element type that the parser returns.
- A `fetch` test with a fake client, or with a fake module in `sys.modules`. The test checks the
  call arguments and the saved payload. `fetch` is the only code that calls the parser's API.
- A `usage` test for each meter. One response in it must use more than one model.
- A `prepare` test without the environment variable, and one without the extra.

## Dependencies and `uv.lock`

All extras share one `uv.lock`. A careless lock change can move another parser to a different
version, and the results of that parser then change.

- **Pin a parser package exactly** (`==`) if it parses documents in the benchmark process, as
  `docling` and `pymupdf` do. An SDK that only calls a cloud API can use a lower bound (`>=`).
  A version bump of a pinned package comes as its own pull request.
- **Do not change the packages of another provider.** If your extra needs a newer version of a
  package that another extra uses, pin that package at its current version in the other extra.
  Then declare the two extras as conflicting, so that uv resolves them separately:

  ```toml
  [tool.uv]
  conflicts = [[{ extra = "parsers" }, { extra = "<name>" }]]
  ```

- **Do not edit `uv.lock` by hand.** If it conflicts with `main`, take the `main` version and run
  `uv lock`:

  ```bash
  git checkout origin/main -- uv.lock
  uv lock
  ```

- **Check that no existing package moved.** New packages in the lock are fine. This command
  prints only the packages that your change removed or moved to another version:

  ```bash
  git diff origin/main -- uv.lock | grep -E '^-(name|version) = '
  ```

  If it prints a line, pin the package and declare the conflict as the rule above says. If that
  is not possible, say in the pull request which package moves and why.

## Before you click Ready for review

Rebase on the latest `main`, and run these commands:

```bash
uv sync --extra <name>    # leave out --extra if the provider needs no package
uv run pre-commit run --all-files
uv run pytest
uv run pyright src/wholedoc_bench/providers/<name>.py tests/providers/test_<name>.py
```

The leaderboard ranks only runs that the maintainers make. Your scores in the pull request help
the review. They do not go on the leaderboard.
