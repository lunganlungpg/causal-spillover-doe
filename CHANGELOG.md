# Changelog

## Unreleased

- The live page is easier to read and to use: darker links. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: `anneal` never ended when the field is too small for the number of treatments. It now says so.
- Fixed: one lost plot turned every estimate into NaN. `estimate` leaves such plots out and keeps their influence on the neighbours.
- A layout with a wrong label, such as -1, gives an error; it was read as the last treatment.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
