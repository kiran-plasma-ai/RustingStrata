# Semgrep policy

This is a small, review-aid ruleset, not a replacement for the compiler,
tests, shader validation, or the PR review bot.

## What is gated

CI runs Semgrep **1.188.0** with metrics off and gates only `ERROR` findings
on files changed since the PR base. It runs:

- `.semgrep/rules/strata-rust.yaml` — four project regression rules;
- `p/default` and `p/security-audit` — pinned by Semgrep image version, not
  `--config auto`;
- rule tests in `.semgrep/tests/` and allowed fixtures in
  `.semgrep/tests-allowed/`.

The custom rules encode defects found in review:

- `strata-prompt-cache-key-shape`: cache keys must include parked-state shape.
- `strata-prompt-cache-tmp-cleanup`: failed temp writes must not leave `.tmp`
  state behind.
- `strata-stats-direct-idle`: reset live stats through `finish_request()`.
- `strata-cache-permanent-seen`: do not reintroduce a permanent cache-seen
  set; failed writes must be retryable.

## Advisory, not gated

`p/rust` is useful for discovering unsafe blocks, temp-dir use, and process
path assumptions, but its 169 unsafe findings and 25 test-only temp-dir
findings are informational noise here. Run it deliberately on a change, not
as a blocking whole-repo gate:

```sh
semgrep scan --config p/rust --metrics off --disable-version-check \
  --json -- src/file.rs
```

Shader/GPU semantics are outside Semgrep. Use `glslc`, `spirv-val`, shader
parity tests, and the Vulkan test suite for shader changes.

## Run locally

```sh
semgrep --validate --config .semgrep/rules/strata-rust.yaml
semgrep --test --config .semgrep/rules .semgrep/tests
semgrep scan --config .semgrep/rules/strata-rust.yaml --metrics off \
  --disable-version-check --error .semgrep/tests-allowed
```

For a diff-aware local scan, pass `--baseline-commit <merge-base>` from a clean
worktree. Do not add a global git hook; keep this per repository.

## References

- Rule testing: https://semgrep.dev/docs/writing-rules/testing-rules
- CI environment and baseline: https://docs.semgrep.dev/semgrep-ci/ci-environment-variables
- Diff-aware scans: https://docs.semgrep.dev/deployment/customize-ci-jobs
