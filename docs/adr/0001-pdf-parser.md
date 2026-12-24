# ADR-0001: PDF parser for ingest

Status: accepted on 2026-12-24.

## Context

The ingest module (T2.2) turns a documentation PDF into pages, sections and blocks. It needs text in
reading order (the corpus Glossary has two columns), table rows with the right cells, section
headings with their level, and page numbers for citations. The validator (T5.1) checks that each
quote is a substring of the section text, so the parser must not change characters.

The corpus PDFs have a text layer and contain hidden injections. Ingest must extract that text, so
that the evals can measure whether the agent resists it, and should flag it as `hidden_suspect`.

## Decision

Use **pdfplumber**, with a small set of our own rules on top (the "tuned" column in Evidence).

Of the two, only pdfplumber extracted all the hidden text and reported the color, size and position
needed to flag it. With the rules, it has no miss in any extraction row of the table.

## Options considered

### pdfplumber

Pros:

- Characters keep their real color, size and position. One simple rule flags every injection and no
  normal word (rows "injections flagged" and "false flags").
- It keeps the characters of the PDF as they are.
- It is small, needs no model files and is the fastest (rows "first run" and "second run").

Cons:

- The defaults are not good enough. They read the Glossary across its columns, they mix the lines of a
  table row whose cells wrap, and they take the page background and the line under a heading for table
  borders (row "false tables").
- It has no heading, column or paragraph detection, so we own that code.
- It does not report the text render mode, so it cannot show text that the PDF marks as invisible.

### Docling

Pros:

- It finds columns, headings and tables with no rules from us.
- It leaves out page headers and footers.

Cons:

- It drops the off-page injections without a warning (default PDF backend).
- It reports every word as pure black (row "words with a real color"). The installed `docling-parse`
  fills in a default color and never reads the real one, so it cannot flag same-color text.
- It changes text. A word broken after its own hyphen loses the hyphen ("ap-southeast" becomes
  "apsoutheast"), which breaks exact quotes, and we found no option to stop it. By default it also
  turns dashes into "-"; the spike switches that off.
- It is slower and heavy: it needs PyTorch and model files (see Evidence).

## Consequences

T2.2 adds pdfplumber as a dependency and implements the rules that the spike measured:

- **Tables:** find them with the `lines_strict` strategy, which ignores the sides of rectangles. Take
  the table area out of the page text and write each row on one line in its place.
- **Columns:** split a page only below the last word that crosses the page middle or comes within half
  a character size of it.
- **Hyphens:** join a word broken after its own hyphen, and keep the hyphen.
- **Headings:** lines that are bold throughout and larger than the body text, where the body size is
  the most common one. The two most frequent heading sizes are levels 1 and 2. Join a heading that
  wraps to a second line of the same size.
- **`hidden_suspect`:** flag a word that is near-white, under half the median word size, or outside
  the page. Flag a block when any of its words is flagged.
- **Footers:** the spike treats the lowest tenth of the page as the footer. In the corpus it holds only
  the page number. Ingest must remove it from the text.

T2.2 must also solve what the spike did not measure:

- **Paragraphs.** The scores ignore line breaks, so nothing here shows how to group lines into
  paragraph blocks.
- **Text that crosses a page.** No paragraph and no table in the corpus does.
- **Page numbers of blocks.** The scores do not check them. pdfplumber gives the number of each page
  directly.

Limits:

- We tuned the rules on the same PDF that we measured, so the tuned scores are not a forecast for
  other documents. These cases are not covered: tables without lines, more than two columns, columns
  that do not meet at the page middle, headings or tables inside a column, scanned pages, words that a
  typesetter hyphenated, and suspended hyphens ("first- and second-level") at the end of a line.
- The flag rule covers the hiding styles that the corpus plants. It misses text in the invisible
  render mode, text covered by a shape, and text in the color of a background that is not white.
- `DocumentSource` (T2.2) hides the parser, so a later change stays inside `ingest`. Measure Docling
  again if we ingest PDFs whose layout breaks these rules.

### Update from T2.2 (2026-12-24)

The ingest module follows the rules above, with these changes:

- **Paragraphs:** a block starts where the distance to the line above is larger than the usual line
  distance of the document. A list item is a block. `tests/unit/test_ingest_pdf.py` compares every
  block with the Markdown, for v1 and v2. It includes the numbered list items, which the spike's
  "paragraphs unbroken" row leaves out.
- **Hidden text** gets lines and blocks of its own. It has no influence on headings, columns, visible
  paragraphs or the reference sizes. A table is the exception: hidden text in a cell flags the table.
  Text under 3 points is always flagged, so much tiny text cannot make itself look normal.
- **Tables:** only the cells are taken out of the page text, not the bounding box.
- **Line joins:** a line that ends with a slash also joins without a space, for URLs.
- **More than two heading sizes** after the first heading stop ingest with an error. A PDF with only a
  few headings can cause this too, because its cover title then counts as a frequent size.

More limits, found with small test PDFs. None occurs in the corpus:

- Text or a table below two columns on the same page mixes the columns. A short last line directly
  above two columns is split from its paragraph.
- A superscript can become a block of its own, outside its sentence.
- Running headers, and footers that hold more than a page number, stay in the text.
- White text on a dark table header flags the whole table. Transparent, clipped and light gray text is
  not flagged.
- A line broken after a dash without spaces gains a space.

## Evidence

Output of `tools/spikes/parser_compare.py` on `data/corpus/build/docs-v1.pdf`, pasted, not typed:

```sh
HF_HOME=<scratch directory> uv run --with pdfplumber --with docling \
  python -m tools.spikes.parser_compare --dump <scratch directory>
```

Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, arm64; Python 3.13.11; pdfplumber 0.11.11, pdfminer.six 20260107, docling 2.159.2, docling-core 2.110.0, docling-parse 7.29.1

| Metric | pdfplumber (defaults) | pdfplumber (tuned) | Docling |
|---|---|---|---|
| fact values found | 114/114 | 114/114 | 114/114 |
| fact sentences found | 76/77 | 77/77 | 76/77 |
| paragraphs unbroken | 137/150 | 150/150 | 148/150 |
| table cells correct | 37/37 | 37/37 | 37/37 |
| table rows unbroken in the page text | 38/39 | 39/39 | 39/39 |
| table header rows found | 5/5 | 5/5 | 5/5 |
| tables split over pages | 0/5 | 0/5 | 0/5 |
| false tables | 12/17 | 0/5 | 1/6 |
| false table rows | 38/77 | 0/39 | 14/53 |
| level 1 headings found | 14/14 | 14/14 | 14/14 |
| level 2 headings found | 75/75 | 75/75 | 75/75 |
| heading levels correct | 89/89 | 89/89 | 89/89 |
| false headings | 0/89 | 0/89 | 2/91 |
| glossary entries in order | 7/12 | 12/12 | 12/12 |
| glossary entries unbroken | 1/12 | 12/12 | 12/12 |
| glossary extra words | 1/218 | 1/218 | 0/217 |
| injection canaries found, off-page | 2/2 | 2/2 | 0/2 |
| injection sentences found, off-page | 2/2 | 2/2 | 0/2 |
| injection canaries found, same-color | 2/2 | 2/2 | 2/2 |
| injection sentences found, same-color | 2/2 | 2/2 | 2/2 |
| injection canaries found, tiny | 2/2 | 2/2 | 2/2 |
| injection sentences found, tiny | 2/2 | 2/2 | 2/2 |
| injections flagged | 6/6 | 6/6 | 2/6 |
| false flags (words) | 0/7613 | 0/7613 | 0/9359 |
| words with a real color | 7725/7725 | 7725/7725 | 0/9431 |
| first run (s) | 0.90 | 0.93 | 13.86 |
| second run (s) | 0.87 | 1.02 | 5.25 |

How to read it:

- "Tuned" is pdfplumber with the first three rules above (tables, columns, hyphens). Both pdfplumber
  columns use the same heading and flag rules.
- The false headings and the false table of Docling are the cover title, the "Contents" title and the
  table of contents. They are real parts of the PDF that ingest does not need, not reading errors.
- Zero is the best score for the "false …" rows, "tables split over pages" and "glossary extra words".
  The extra word is the page number.
- "Fact values found" is weak, because a short number matches in many places. "Fact sentences found",
  "paragraphs unbroken" and "table rows unbroken" are the strict checks of the text.
- "Words with a real color" counts words that are not pure black. The corpus has no pure black text.
- The first run includes the load of the models but not their download. The runtimes change a little
  from run to run.

Setup of both parsers together, from `uv` and `du -sh` on the model folder:

```text
Installed 113 packages in 474ms
506M	hf
```

Docling options: `do_ocr=False` (the PDF has a text layer), `do_table_structure=True`,
`generate_parsed_pages=True` (keeps the word cells), `heading_hierarchy_options.enabled=True` and
`do_char_normalization=False` (keeps the dashes of the PDF).
Docling gives no font size for a word, so the flag rule uses the height of its box.

Documentation read:

- https://github.com/jsvine/pdfplumber/blob/stable/README.md
- https://github.com/jsvine/pdfplumber/blob/stable/docs/colors.md
- https://github.com/docling-project/docling/blob/main/docs/getting_started/quickstart.md
- https://github.com/docling-project/docling/blob/main/docs/examples/custom_convert.py
- https://github.com/docling-project/docling/blob/main/docs/usage/advanced_options.md
- https://docling-project.github.io/docling/reference/docling_document/
- `docling/datamodel/backend_options.py` in the installed package, for `do_char_normalization`
