# PopSam releases

Prepare version changes and the changelog in a pull request. Confirm that the Rust workspace, local `popsam-core` dependencies, and Python project metadata agree on the new version. Run the tests and independent code and security reviews before merging to `main`. Rust crate publishing is separate from the Python release; this workflow does not publish to crates.io.

## Python Trusted Publishing

Configure the existing PyPI project `popsam` with a GitHub Trusted Publisher using these exact identifiers:

| Setting | Value |
| --- | --- |
| GitHub owner | `curoli` |
| Repository | `popsam` |
| Workflow filename | `release-python.yml` |
| Environment | `pypi` |

Restrict the repository's `pypi` environment to deployments from the `main` branch. Do not store a PyPI token in repository or environment secrets. See [PyPI's trusted publishing documentation](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) for initial setup. Changes to publishing permissions or this workflow should receive the same independent review as source code.

## Build and validate first

For an explicitly approved release, use the full reviewed commit SHA from `main` (the dispatch must run at that exact commit). First dispatch the workflow with publishing disabled:

```sh
gh workflow run release-python.yml --repo curoli/popsam --ref main \
  -f version=0.1.4 -f source_commit=REVIEWED_MAIN_COMMIT_SHA -f publish=false
```

The job builds and verifies the source distribution, builds the CPython 3.9+ ABI3 Linux x86-64 wheel with the same `manylinux_2_39` tag as the previous package, and tests the installed wheel with Python 3.13 and 3.9. It also checks the actual CLI and installed Python wheel against the same pinned multilingual model. The distribution artifact and SHA-256 hashes are recorded in the run.

After the build-only run passes and publication of that exact version and source has been approved, dispatch again on the same reviewed commit with `publish=true`:

```sh
gh workflow run release-python.yml --repo curoli/popsam --ref main \
  -f version=0.1.4 -f source_commit=REVIEWED_MAIN_COMMIT_SHA -f publish=true
```

This run repeats all build and install tests; then a separate job in the `pypi` environment downloads and hash-verifies only its two tested distributions and publishes them using short-lived OIDC credentials. The credentialed job checks out no source and executes no package contents. It does not publish automatically from pull requests, pushes, or tags. Releases are immutable, and the workflow deliberately does not skip existing files. If a partial upload occurs, inspect the files and hashes on PyPI before planning recovery; do not make a blind retry.
