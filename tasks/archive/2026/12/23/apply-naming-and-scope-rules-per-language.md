# Apply the naming and scope rules, per language

**Completed:** 2026-12-23, by the agent in an overnight batch authorized by William
Emerison Six <billsix@gmail.com>. Created 2026-11-25 (William Emerison Six
<billsix@gmail.com>: "make a task in all of my repos for my projects in /mnt/sda1 to
apply them, per language").

**Source:** github.com/billsix/towersofhanoi
`tasks/apply-naming-and-scope-rules-per-language-across-repositories.md` (the fleet task
that wrote this one). The five rules (inline what is used once, two uses do not
automatically earn a name, declare at the point of use, nest a one-caller helper, shadow
on purpose) are in github.com/billsix/runClaudeInContainer `tasks/reference/`, each
language's standard.

## Scope

`python/`, the maintainer's port. Left out: all C (`ExampleNN/`) and
`tools/check_tidy.py`, which are Norbert Nopper's; `tasks/adhoc/`, finished one-shot
scripts; and `entrypoint/*.sh`, done in the fleet pass of 2026-11-26.

## What changed

Locals named once and read once, now written where they are read:

- `common.py`: `ver`, the `sig` and `res` of `load_hdr`, and the joined index list of
  `make_cylinder` and `make_cone`.
- `__init__.py` `pkg_root` in `run`; `gltf.py` `maxv`.
- `example08.py` `inv_view_3` (the comment above names it), `example11.py` `nm`,
  `example34.py` `mv_d`, `example47.py` `perm`, `example51.py` and `example52.py`
  `graph`.

## What was left alone

- **Locals whose name mirrors the C** (125 of 383 leads), and short forms of its names
  (`view_ld`, `inv_view_n`, `vp`): the port keeps the C's shape so the two can be read
  side by side (`tasks/reference/python-port/c-to-python-rules.md`).
- **`vbo_*`, `*_ssbo`, `*_tex` and saved GL state:** the call that makes the value has a
  side effect, and its place in the order of GL calls matters.
- **One-caller helpers at module level** (92): most are a C function's counterpart or a
  named phase of a demo or of the glTF loader.
- **Names that say what a value is:** the TGA header's fields, the corners in
  `perlin.py`, the tangents in `gltf.py`, `bits` computed once outside a loop in
  `example41.py`.
- **`tools/check_local_annotations.py`:** shared by three repositories, kept identical.

## Verification

The repository's own image was not on the machine, and its build waited more than twenty
minutes for the lock the batch's builds shared, so **`make image`, `make check`,
`make type-check` and `make format` did not run**. Their commands ran in a throwaway
container of the `superbible4` image with `python/requirements.txt`, `setuptools` and
`ty` installed fresh, on the previous commit's `python/` and on this one:

- Import check: 52 of 52 demos, both. Annotation checker: passes, both.
- `ty` 1.5.0 (not pinned here): it reports 85 diagnostics, the same counts before and
  after, so `make type-check` probably fails in a newly built image without this change
  too.
- `ruff check` and `ruff format --check` on `python/`: clean (the sandbox's ruff
  0.17.6).
- Examples 8, 11, 34, 47, 48, 51 and 52 under Xvfb with software rendering and a fixed
  clock: the back buffer at the sixth frame is byte-identical before and after.
- `load_hdr` returned equal results for both `.hdr` files, and `make_cylinder` and
  `make_cone` equal shapes.
