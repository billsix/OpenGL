# Replace British English spellings with American English ones

**Completed:** 2026-12-26

**Source:** conversation, 2026-12-26

## What was done

The British spellings in this project's own prose were replaced with the American ones
of github.com/billsix/runClaudeInContainer
`tasks/reference/american-english-spelling.md`. The maintainer asked for the task in
every project and then for it to be done (William Emerison Six <billsix@gmail.com>,
2026-12-26).

- **Changed:** 18 files, 43 words. By top-level folder: python 23, tasks 20.

- **Most frequent:** colour 14, normalised 4, grey 4, centre 3, centres 3, centred 3,
  colours 3, travelling 2, artefacts 2, behaviour 2, catalogue 1, towards 1, relabelled
  1\.

- **Searched:** `CLAUDE.md`, `tasks`, `python`. An upstream project the maintainer
  ports: only `CLAUDE.md`, `tasks/` and the port in `python/` are the maintainer's.

  Never searched: `tasks/archive/`, `tasks/review/`, vendored Emacs packages, patches
  and license texts.

## What counts as prose

Markdown, reStructuredText and Org text outside code spans and code blocks, and the
comment lines of source files. A word was left alone when it touched a character that
joins the parts of a name, a path, a flag or a call, when it was in mixed case
(`wxColour`), or when it sat in a link or a slug.

## Left as it was

- **Identifiers and code** (open question 1, decided as recommended: prose only). Still
  spelled the British way in names and strings, most frequent first: `colour` (6),
  `colours` (2), `centre` (2), `neighbour` (2), `behaviour` (1). Renaming them is a
  change to the code, and for a published name a breaking one.
- **Docstrings and trailing comments.** Only whole comment lines were read.
- **Anchors.** A heading that changed has a new anchor; links to the old one were not
  looked for.

## Method and checks

- `tasks/adhoc/american-english-spelling-sweep/fix.py`, removed with this record's
  archive commit. Second run: no file changed.
- Changed Markdown: rewrapped with `mdformat`.
- Changed Python: all 8 compile. Other source files: every one has as many lines added
  as removed, comment lines only.
- **Not run:** this project's own format gate and tests. The change is words inside
  comments and documents, none longer than the word it replaced.
