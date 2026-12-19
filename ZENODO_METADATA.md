# GitHub–Zenodo release metadata (preparation)

The repository has not been published and no DOI has been assigned. Metadata
for automated archiving are provided in `.zenodo.json`; GitHub citation metadata
are in `CITATION.cff`. Zenodo prioritizes `.zenodo.json` when both exist.

**Title:** Physics-Informed Machine Learning for Geosynchronous Debris Attribution and Area-to-Mass Estimation: Reproducibility Archive

**Resource type:** Software

**Planned version:** 1.0.0 (GitHub release tag `v1.0.0`)

**Creators (article order):**

| Name | ORCID | Affiliation |
|---|---|---|
| Melike Tunç | 0009-0003-6052-421X | KTO Karatay University, Konya, Türkiye |
| Sümeyye Bakım | 0000-0002-6957-2328 | KTO Karatay University, Konya, Türkiye |

**Corresponding author:** Melike Tunç

**Funding:** No external funding (author-provided).

**License:** Pending author approval; see `LICENSE_PROPOSAL.md`.

**Description:** Source code, experimental protocols and machine-readable results for a physics-informed characterization of geosynchronous debris using the ESA Kelvins Space Debris: the Origin dataset. Includes Sun-referenced eccentricity descriptors, an analytical solar radiation pressure baseline, matched-statistics ablations, parent-candidate ranking, robustness analyses and reproducibility checks. The original dataset is obtained separately from its official record (10.5281/zenodo.4986292).

**Data reference:** https://doi.org/10.5281/zenodo.4986292

## Release sequence

1. Prepare the repository privately and upload the unpacked files to its root, including `.zenodo.json` and `.gitignore`.
2. Obtain author approval for the public release and software license; finalize the license and metadata before making the repository public.
3. Connect the repository on Zenodo, then publish GitHub release `v1.0.0` from the approved commit.
4. Verify the resulting Zenodo record, both creators, ORCIDs, license and version DOI. Cite the version DOI in the manuscript.
5. Add the real archive DOI to the current repository documentation and citation metadata if desired. Do not rewrite the already archived release; any changed release content requires a new version.

Do not create a duplicate manual Zenodo deposit for this same GitHub release.
The original ESA dataset is not bundled.

Official instructions: https://help.zenodo.org/docs/vcs/enable-repository/ and https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/
