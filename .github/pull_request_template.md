## Summary

What changed and why. Link the issue (`Closes #<n>`).

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo test`
- [ ] `bash tools/mutants.sh cpu`
- [ ] If `crates/dluth-cuda/` changed: `cargo build -p dluth-cuda`, `cargo clippy -p dluth-cuda --all-targets -- -D warnings`, and `cargo test --release -p dluth-cuda` on a GB10
- [ ] Every commit is signed off with `git commit -s` (Developer Certificate of Origin)
- [ ] Docs updated where behavior changed

If an agent produced part of the change, state what was assisted and what was verified.
