# Licence: NOT chosen yet (your decision)

Nothing here picks a licence for you. Without a `LICENSE` file the default is "all rights reserved".
Decide, then add the file in the repository root and uncomment the `license:` line in `CITATION.cff`.

Common choices for a research repository:

| Part | Typical choice | Notes |
|---|---|---|
| Code (`code/`, `scripts/`, `tests/`, `notebooks/`) | MIT (simple) or Apache-2.0 (adds a patent grant) | |
| Results and figures (`results/`, `paper/figures/`) | CC BY 4.0 | output of simulations, not third-party data |

Check before choosing:

* CICIDS2017 carries its **own** terms. This repository does not redistribute it; it ships aggregate results and metadata only. See `docs/DATA_LINKS.md`.
* `code/pathb_ns3/*.cc` is built against ns-3 (released under GPL-2.0) and OFSwitch13 (check its licence on the project page). A program that is linked against GPL code may have to be released under a compatible licence. Look at this before putting MIT on those two files.
* Your university or funder may require a specific licence or repository (for example a Zenodo archive with a DOI).

If you pick MIT, the text for `LICENSE` is the standard MIT text with the year and your name filled in (see <https://opensource.org/license/mit>).
