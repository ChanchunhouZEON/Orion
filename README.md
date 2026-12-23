# Orion Astraeus Website

[Open the homepage](https://chanchunhouzeon.github.io/Orion/) · [Orion library](https://github.com/ChanchunhouZEON/Orion/tree/main)

[Text-only documentation index](orion-site/public/llms.txt) · [Application quickstart](https://github.com/ChanchunhouZEON/Orion/blob/main/docs/quickstart.md)

This independent `pages` branch owns the project website and its curated
measurement archive. It has no Rust source checkout. Website updates stay on
this branch; do not merge it into `main`.

```sh
git clone --single-branch --branch pages https://github.com/ChanchunhouZEON/Orion.git orion-pages
cd orion-pages/orion-site
npm ci
npm test
SITE_BASE=/Orion npm run build
npm run dev
```

Pushes to `pages` run the tests and production build before GitHub Pages deploys
the artifact. Pull requests targeting `pages` validate without deploying.
For a manual deployment, select `pages` in the Orion Website Pages workflow.
The deployment environment only permits the `pages` branch.

See [orion-site/README.md](orion-site/README.md) for the UI, data protocol and
source layout. Keep the Pages workflow definition synchronized with the copy
on `main`, which makes manual runs discoverable from the default branch.

## Citation

Read the [technical report](https://orion-ann.com/paper/) or
[download BibTeX](https://orion-ann.com/paper/orion.bib).

[P99 results](https://orion-ann.com/paper/#sec:tail) · [Appendix P](https://orion-ann.com/paper/#app:latency) · [Interactive latency charts](https://orion-ann.com/benchmarks/#latency)

```bibtex
@techreport{chen2026orion,
  title = {{Orion}: Admission-Aware Cascades for Graph-Based Approximate Nearest Neighbor Search},
  author = {Chen, Junhao},
  institution = {Orion Project},
  type = {Technical Report},
  year = {2026},
  url = {https://orion-ann.com/paper/}
}
```
