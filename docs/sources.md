# Data provenance and sources

1. Official dataset: https://archive.ics.uci.edu/dataset/327/phishing+websites
2. DOI: https://doi.org/10.24432/C51W2X
3. Official ZIP: https://archive.ics.uci.edu/static/public/327/phishing+websites.zip
4. Official metadata: https://archive.ics.uci.edu/api/dataset?id=327
5. Official feature definitions: `data/raw/Phishing Websites Features.docx` from the ZIP. Original authors: Rami Mohammad, Fadi Thabtah and Lee McCluskey. Extracted text is a convenience and not a replacement for equations/layout in the source.
6. Target-code corroboration: *Comparative evaluation of machine learning algorithms for phishing site detection* (2024), https://pmc.ncbi.nlm.nih.gov/articles/PMC11232597/ explicitly identifies the UCI dataset's 4,898 phishing records as -1 and 6,157 legitimate records as +1. This is a separate empirical study, not UCI metadata.

Only UCI supplies the data used here. No other repository's preprocessing, labels or model results were imported. Files were retrieved on 3 December 2026. UCI lists the data under CC BY 4.0; retain this attribution when sharing derivatives. See `results/provenance.json` for exact SHA-256 checksums and runtime versions.
