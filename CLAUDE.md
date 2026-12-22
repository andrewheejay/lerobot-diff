Run `scripts/check.sh` before calling anything done (`--hub` adds the network test).

- `tests/acceptance/` is the agreed definition of done. Do not change a test there without asking.
- Never read whole files from the Hub: DROID's episode metadata alone is 0.7 GB. Select columns.
- Real arms park and simulators repeat frames, so "frozen" always means "B stopped while A moved".
- Real data goes in `.data/` (ignored by git). To run the tool on it, use the `verify` skill.
