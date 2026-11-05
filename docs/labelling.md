# Gold labelling convention

One JSON file per page in `data/gold/`, created by `python -m rxreader.data.gold`.

- `drug`: the medicine name as written on the page, including any number written with it ("Dolo 650").
- `strength`: the strength as written, if the page gives one; otherwise leave it null. A number written with the name also goes into `strength` (drug "Dolo 650", strength "650"), so the evaluation checks it.
- `generic`: copy the spelling from the catalog's `composition` column for that product (salts only, no strengths, joined with ` + `). If the medicine is not in the catalog, write the generic as printed on the page.
- `dose_pattern`, `duration_days`: as written on the page. Leave null if absent.
- Set `"labelled": true` only when every line of the page is done. Files without it are rejected by the evaluation code.
- Blank pages, receipts and pages with no medicines: zero lines, still set `"labelled": true`.
- The same medicine written twice is two lines.

## Workflow

1. `uv run python -m rxreader.data.gold --status` lists every page that is not done, with its gold file and image, then the counts.
2. Open the image (`xdg-open <image>`) and the JSON file in an editor side by side.
3. Look up the generic spelling in the catalog: `grep -i "<brand>" data/catalog.csv`. This is a lookup only; nothing is filled in for you.
4. Fill in every line, then set `"labelled": true`.
5. Repeat until `--status` exits 0 (every page done, no orphan files).

HMR-65 templates start with the medicine names the dataset itself supplies; every other field, and every MIRAGE and own page, starts blank.
