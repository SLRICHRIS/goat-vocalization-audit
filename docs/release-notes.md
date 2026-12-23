## Reproducing the goat vocalization audit

The source archive contains the code and derived observations for 4,147 Italian and 361 UK recordings. The smaller site ZIP contains an interactive guide and eight PDF reports. Unzip the site and open `index.html`. The JSON report records numerical checks and software versions. Use `sha256sum -c SHA256SUMS` with all attached project assets in one directory to check the downloads.

The source ZIP supports `docker compose run --build --rm verify`. This runs the published-data checks and selected model refits. It retrieves three hash-verified external tables for methodological comparisons. Audio reconstruction requires a Git checkout, the provider recordings and additional model dependencies.

The analysis detects shared audio between splits and substantial dependence on individual animals. The recordings leave the generality of an isolation signature unresolved. Background-only annotations and a comparable independent goat archive remain outstanding. No synthetic observations were added.
