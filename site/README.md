# capy-flash site

Presentation site for [capy-flash](https://github.com/ValerioDolci/capy-flash), built with Astro and xeerpe.

```sh
npm install
npm run dev      # http://localhost:4321/capy-flash/
npm test
npm run build    # static files in dist/
```

The site is built for https://valeriodolci.github.io/capy-flash/. `SITE_URL` and `SITE_BASE` build it for another
address, which also goes into the canonical links, the sitemap and the structured data.

For search engines and language models the build writes `sitemap.xml`, `llms.txt`, `llms-full.txt`, a markdown copy of
every page, `models.jsonl` and `releases.jsonl`. The social cover of each release, with its version and date,
is drawn by the build; those of the home page are in `public/social/`.

## Engine data

Speeds, RAM, sizes, links and logos of the models are in `src/data/engine.json`. To add a model or change a speed, edit
that file: lanes, scale, commands and texts follow.

- `setups`: one entry for each measured machine, with `gpus`, `ram` in GB and `speed` in tok/s. `withoutDrafts`, `eightClients` (all the
  answers together) and `prefill` are optional.
- `otherMeasures`: published speeds of setups that no launcher starts. They go in `models.jsonl`, not in the pool.
- `logo`: the name, without extension, of an SVG, WebP or PNG file in `src/assets/logos/`.

A build with wrong data stops and says what to fix. Texts are in `src/i18n/`.

The release pages are built from the GitHub releases of capy-flash, so a new release appears at the next build. Set
`GITHUB_TOKEN` where builds share an address, as in CI, to avoid the limit on anonymous requests.
