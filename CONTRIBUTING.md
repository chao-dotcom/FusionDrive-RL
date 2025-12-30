# Contributing Guidelines

Thanks for considering a contribution! This project welcomes issues and pull requests that improve quality, docs, or features.

## Getting Started
- Fork/clone the repo, then create a virtual environment: `python -m venv venv && source venv/bin/activate` (Windows: `venv\Scripts\activate`).
- Install dependencies: `pip install -r requirements.txt`.
- For code changes, prefer incremental commits with clear messages.

## Development Practices
- Keep changes small and focused; open an issue first for larger proposals.
- Follow existing code style and add concise comments only where the intent is non-obvious.
- Include configuration or script updates if your change requires them.

## Testing
- Run a quick smoke test before opening a PR to ensure training and data paths work:
  - `python scripts/quick_train_test.py --episodes 5 --steps 30`
- If you modify training logic or configs, run an additional targeted script when feasible:
  - `python scripts/train_mock.py --num-episodes 10 --max-steps 50`
- Note any longer-running tests you could not run in your PR description.

## Documentation
- Update relevant docs for any behavior change.
- Keep README sections consistent and link new docs where appropriate.

## Pull Requests
- Use clear titles, summarize the change, and list tests performed.
- Ensure CI (if configured) passes.
- Be responsive to review feedback and keep discussions respectful (see `CODE_OF_CONDUCT.md`).
