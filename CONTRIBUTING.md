# Contributing

## Main rule

Do not commit directly to `main`.

Every change should go through a separate branch and a Pull Request.

## Recommended workflow

1. Update local `main`:
   ```bash
   git checkout main
   git pull origin main
   ```
2. Create a feature branch:
   ```bash
   git checkout -b feature/short-task-name
   ```
3. Make focused changes.
4. Run a minimal local check if relevant.
5. Commit with a short, clear message:
   ```bash
   git add .
   git commit -m "Improve operator UI"
   ```
6. Push the branch:
   ```bash
   git push -u origin feature/short-task-name
   ```
7. Open a Pull Request into `main`.

## Pull Request rules

- One task per PR.
- Keep PRs small and reviewable.
- Describe what changed and why.
- Mention any limitations or follow-up work.
- Do not merge your own PR without review if another collaborator is available.

## Commit style

- Use short imperative commit messages.
- Good examples:
  - `Add README and cleanup rules`
  - `Improve operator UI`
  - `Fix model selection fallback`

## What should not be committed

- Virtual environments
- Cache files
- Local OS files
- Large binary model weights
- Secrets, tokens, or `.env` values

Large transformer weights are intentionally excluded from Git because GitHub does not handle them well in a regular repository.

## Branch naming

- `feature/...` for new functionality
- `fix/...` for bug fixes
- `docs/...` for documentation changes
- `refactor/...` for internal cleanup

## Review checklist

Before requesting review, confirm:

- the change is limited to the intended task
- the app still starts
- no secrets were added
- no large binary files were staged by mistake
- documentation was updated if behavior changed
