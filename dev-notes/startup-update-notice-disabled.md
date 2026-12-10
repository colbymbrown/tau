# Disable the startup "upgrade available" notice

## What changed

Tau no longer checks PyPI for a newer `tau-ai` release at startup, so it never
prints the "Tau X is available … Run `tau update` to upgrade." notice in the TUI
or in text print mode. The `tau update` command still works when invoked
explicitly.

## Why

This fork carries local customizations. A package-manager upgrade replaces the
installed package and would overwrite them, so prompting the user to upgrade is a
footgun. Hiding the notice removes the prompt without deleting the upgrade
machinery or the `tau update` command.

## Implementation

`src/tau_coding/cli.py` gains one policy constant:

```python
# This fork ships local customizations that a package-manager upgrade would
# overwrite, so startup never advertises an available Tau release. `tau update`
# remains available as a deliberate, explicit action.
STARTUP_UPDATE_CHECK_ENABLED = False
```

The three startup helpers short-circuit when it is `False`:

- `_startup_update_notice()` — blocking check used by text print mode.
- `_cached_startup_update_notice()` — cached check used by the TUI launcher.
- `_deferred_startup_update_notice()` — background check handed to the TUI.

Everything below them (`src/tau_coding/update_check.py`, `updater.py`, the
`tau update` command, and the one-time release-notes notice) is unchanged, so the
existing update-check unit tests still exercise the real logic.

## What is intentionally left alone

- **`tau update`** — an explicit user action, not an advertisement.
- **Release notes** — the "Tau updated to X" transcript note only appears *after*
  a version change; it does not encourage upgrading.

## Testing

`tests/test_cli.py`:

- `test_startup_update_check_is_disabled_by_default` asserts the flag and that all
  three helpers return `None` even when the underlying checks would report a new
  version.
- `test_text_print_mode_suppresses_update_notice_by_default` asserts the notice is
  not written to stderr.
- The two tests that verify the enabled plumbing set
  `cli.STARTUP_UPDATE_CHECK_ENABLED = True` so the machinery stays covered.

Run:

```bash
uv run pytest tests/test_cli.py tests/test_update_check.py -q
```
