# Working on the offline evaluator

Run `python3 -B -m unittest discover -v` from this directory. Exercise all four
README commands after changing the CLI. Keep the runtime and tests offline
and limited to the Python standard library.

- Use invented fixtures. Never commit local inputs, predictions, credentials,
  reports, model caches or derived data. Check `git ls-files` before release.
- Keep class order, tie breaking, SF masking, complete-pair coverage and
  all-six-or-fallback behavior explicit. Add a regression test for any change.
- Keep the paired inputs separate from predictions in the scoring interface.
  Reject mismatched ID sets. Never infer missing labels or drop failures.
- Document any protocol change. Distinguish the new count baseline and smoke
  tests from the cited historical run. Never tune against a test set.
- Refresh SHA256SUMS for reviewed files and run `shasum -a 256 -c SHA256SUMS`
  after changing them. Exclude the checksum file itself.
