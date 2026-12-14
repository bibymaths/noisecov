# Third-party data

Nothing in this directory except this file is committed. Download with:

```bash
uv run python scripts/download_procan.py
```

## ProCan-DepMapSanger replicate-level proteomics

- Record: <https://doi.org/10.6084/m9.figshare.19345397> (version 1, published 2022-07-13)
- Paper: Gonçalves et al., "Pan-cancer proteomic map of 949 human cell lines", *Cancer Cell*
  40(8), 835–849, 2022, <https://doi.org/10.1016/j.ccell.2022.06.010>
- Retrieved: 2026-12-14

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `ProCan-DepMapSanger_protein_matrix_8498_replicates.txt` | 519017532 | `44cbce3497bc58e95ae41082a43b446aae61e1f82a66900ff17a32b184d3f27b` |
| `ProCan-DepMapSanger_mapping_file_replicates.txt` | 989000 | `823d4469d90cabe2df8e8899bffe069c71a98faa21c61d1ffa3febcb745ea300` |

### Licence

**No licence is stated on the figshare record** (its licence field is empty). The paper says
the data are publicly available; that is not a licence to redistribute. This repository
therefore contains only the download script and derived summary statistics. Check the Wellcome
Sanger Institute's terms before any other reuse.

## LINCS P100 phosphoproteomics

- Series: GEO [GSE101406](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE101406)
  (public since 2017-08-24), Broad Institute LINCS Proteomic Characterization Center
- Paper: Litichevskiy et al., "A library of phosphoproteomic and chromatin signatures for
  characterizing cellular responses to drug perturbations", *Cell Systems*,
  2018, <https://doi.org/10.1016/j.cels.2018.03.012>
- Retrieved: 2026-12-14

| File (prefix `GSE101406_Broad_LINCS_P100_`) | Size (bytes) | SHA-256 |
|---|---:|---|
| `Level2_RPT_n1713x96.gctx.gz` | 498184 | `6d040f57fb446de4bbcd64652ac1574e3f8cb896446ab4b215a951148fe31777` |
| `Level3_QCNORM_n1684x96.gctx.gz` | 552798 | `71d4c810d5836402da340241c79aa2fc2b8830280a2323278a9549978613440a` |
| `inst_info.txt.gz` | 14288 | `e47d5bfe4ed4060da137e26921ea2dbeed88635a6a156139dc7caa9f4e54fd2f` |

The series record states no licence, so this repository holds only the download script and
derived summary statistics.
