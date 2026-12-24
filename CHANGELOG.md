# Changelog

## 0.1.4

- Update Tokenizers to 0.23.2 and eliminate the duplicate 0.22.2 dependency.
- Update the yanked Pin Project Lite dependency to 0.2.19, which fixes macro parsing soundness bugs.
- Preserve the Candle/ZIP security fixes from 0.1.3 in the Rust and Python release artifacts.
- Include the existing MIT license text with the CLI and Python distributions.
- No application API changes.

## 0.1.3

- Security: update the three Candle crates together to 0.11.1, removing the vulnerable `zip 7.4.0` dependency in favor of `zip 9.10.1` (including the fix for [GHSA-m665-v7pm-7grj](https://github.com/advisories/GHSA-m665-v7pm-7grj)).
- Retain the `cookie 0.18.4` security update. No application API changes.

## 0.1.2

- Updated compatible dependencies in `Cargo.lock`, including security fixes.
- Updated PyO3 from 0.23.5 to 0.30.1 and explicitly enabled input-object extraction.
- Added Python binding tests for election results, reusable inputs, and error handling.
- Remaining dependency advisories: `zip 7.4.0` (RUSTSEC-2026-0367, RUSTSEC-2026-0368, RUSTSEC-2026-0369) via Candle, and unmaintained `paste 1.0.15` (RUSTSEC-2024-0436) via Candle/GEMM and Tokenizers. These require separate dependency migrations.

### ZIP advisory assessment (2026-10-17)

The three ZIP advisories concern filesystem extraction, including Unix permission bits and symbolic links. The current popsam model loader reads JSON configuration, a JSON tokenizer, and Safetensors weights; it does not call the affected `ZipArchive::extract()` or `ZipStreamReader::extract()` APIs. Based on this code-path review, these advisories are not currently reachable through popsam's embedding loader.

Keep the advisories visible without audit exemptions. Reassess before adding archive extraction, PyTorch/pickle or NPZ loading, or changing the model loader. Track upstream Candle support for ZIP >= 9.0.0, where these advisories are reported fixed; Candle 0.11.0 still requires ZIP ^8.6.0 and does not resolve them. No Candle fork is planned for the current unused extraction paths.

References: [RUSTSEC-2026-0367](https://osv.dev/vulnerability/RUSTSEC-2026-0367), [RUSTSEC-2026-0368](https://osv.dev/vulnerability/RUSTSEC-2026-0368), [RUSTSEC-2026-0369](https://osv.dev/vulnerability/RUSTSEC-2026-0369).

## 0.1.1

- Added `candidate_best_results` to `ElectionResult` for Rust, CLI JSON output, and Python bindings.
- Added `full_round_index` to candidate best results to distinguish full-election rounds from reported suffix rounds.
- Ordered `candidate_best_results` like `all_ranked_ids`, from winner to first eliminated candidate.
- Added candidate best-result sections to CLI table, CSV, and Markdown output.

## 0.1.0

- Initial release with core election logic, CLI, local/OpenAI-compatible embeddings, and Python bindings.
