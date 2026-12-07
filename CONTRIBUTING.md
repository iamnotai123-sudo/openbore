# Contributing

Issues and pull requests are welcome. For the web app, see [BoreSight](https://github.com/iamnotai123-sudo/boresight).

1. Fork the repo and create a branch.
2. Install: `pip install -e ".[dev]"`.
3. Run `ruff check src tests` and `pytest -q`. Both must pass.
4. Add tests for new behaviour. A new engineering correlation should cite its source in the docstring.
5. Open a pull request describing the change.

## Licensing of contributions

openbore is AGPL-3.0-or-later. By contributing you confirm you have the right to submit your work, that it may be distributed under this licence, and that the maintainer may relicense the project in the future.
