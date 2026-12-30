# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

The first release, 0.1.0.

### Added

- `gdocs ingest` and `gdocs index`: store a PDF as one documentation version, with its sections, pages, tables and flags for hidden text, and index it for search.
- `gdocs search`: vector, keyword and hybrid search over two kinds of chunks.
- `gdocs ask`: answer a question with a citation for every claim, say that the documentation does not answer it, or show both sides of a contradiction. It runs on local models through Ollama.
- A claim check: code compares the numbers, dates, versions and units of each claim with the cited text, and a small model judges the rest.
- `gdocs diff`: the sections that differ between two versions, and the answers that changed with them.
- `POST /ask` and `GET /healthz`, with a container image. For this machine only: there is no authentication.
- `gdocs eval` and `gdocs eval-report`: score the answers to a labelled question set with code, not with a model.
- A synthetic test corpus: a PDF in two versions, labelled questions with a holdout, planted contradictions, gaps and hidden instructions.
- One trace file per question with `GDOCS_TRACE_DIR`.
- Eval reports for the retrieval, the answers and the version diff, and a README with their numbers.

[unreleased]: https://github.com/createNull/grounded-docs/commits/main
