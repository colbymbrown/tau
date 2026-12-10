# Curated provider picker: featured providers and "Other providers…"

## What was added

Two related changes to the built-in provider catalog and the TUI login flow:

1. **Public AI Inference Utility** (`publicai`) is now a built-in
   OpenAI-compatible provider:
   - base URL `https://api.publicai.co/v1`
   - env var `PUBLICAI_API_KEY`
   - 13 `provider/model` chat models (Swiss AI Apertus, AI Singapore SEA-LION,
     BSC ALIA, Speakleash Bielik), each with a context window and per-token cost
   - default model `swiss-ai/apertus-v1.5-70b`
   - `model_discovery = true` so new models appear without a Tau release
   - a `User-Agent` header, which the gateway requires on every request
2. **A curated `/login` API-key picker.** Only providers marked
   `featured = true` are shown directly. Today that is `greenpt`, `greenpt-us`,
   `viro`, and `publicai`. Every other built-in (OpenAI, Anthropic, OpenRouter,
   Hugging Face, …) stays installed and reachable:
   - **Other providers…** opens the complete, searchable catalog.
   - Typing in the curated screen's search field searches the **whole** catalog,
     so a user who knows the name never has to open "Other providers…".

## Why it exists

Tau ships a large provider catalog for compatibility, but a deployment can want a
small, opinionated default set without forking the catalog or deleting provider
adapters. Hiding providers behind one extra entry keeps the adapters, OAuth
flows, and tests intact while presenting the four intended services first.

It also avoids the failure mode of actually removing catalog entries: dozens of
tests and several docs assert on the full built-in inventory, and removing the
entries strands features (Anthropic prompt caching, Codex context limits, the
Z.AI thinking format, Hugging Face routing) whose implementations still ship.

## How it maps to Pi's design

Provider *transport and inventory* stay application-owned data in
`catalog.toml`; `featured` is one more catalog field, not a hardcoded Python
allowlist. A user catalog overlay can therefore feature a custom provider with
the same mechanism. The TUI only consumes the flag; the reusable `tau_agent`
harness is untouched.

## Implementation

- `src/tau_coding/provider_catalog.py`: `ProviderCatalogEntry.featured`
  (default `False`) and `featured_provider_entries()`.
- `src/tau_coding/catalog_loader.py`: `_CatalogProvider.featured`, threaded
  through `_entry_from_provider`; emitted by `_raw_provider_from_entry` and
  `_catalog_to_toml` only when `True`, so existing catalogs round-trip unchanged.
- `src/tau_coding/data/catalog.toml`: `featured = true` on the four providers and
  the new `publicai` entry (models, context windows, per-model metadata/costs).
- `src/tau_coding/tui/app.py`:
  - `LoginProviderPickerScreen` gained `pinned_names` (an entry that survives
    filtering) and `search_pool` (search a wider set than the default view).
  - `_open_login_provider_picker()` renders `featured_provider_entries()` plus
    the synthetic `OTHER_PROVIDERS_NAME` ("Other providers…") entry, and passes
    the full method-scoped list as the search pool.
  - `_handle_login_provider_result()` routes `OTHER_PROVIDERS_NAME` to a
    full-list picker.

## Behavior notes

- `/login <name>` still works for **any** built-in provider, featured or not.
- When a login method has no featured providers (OAuth subscriptions), the
  picker falls back to showing the full list so the flow stays usable.
- The logout picker is unchanged: it lists only providers with stored
  credentials, which are almost always featured providers.
- Hidden providers are not added to the runtime unless credentials exist, so
  `/model` is naturally scoped to what the user can actually call.

## Testing

- `tests/test_provider_catalog.py`: featured-order test and a `publicai` golden
  entry (base URL, env var, headers, default model, context windows, costs).
- `tests/test_provider_discovery.py`: `publicai` opts into runtime discovery;
  other providers still do not.
- `tests/test_tui_app.py::test_tui_login_api_provider_picker_hides_other_providers_behind_other_entry`
  covers the curated list, whole-catalog search, and the "Other providers…" flow.
- Updated the two picker tests that asserted the old first entry.

Run:

```bash
uv run pytest tests/test_provider_catalog.py tests/test_provider_config.py \
  tests/test_provider_discovery.py tests/test_tui_app.py -q
```
