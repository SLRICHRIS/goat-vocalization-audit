# Versions, citation and archival deposit

[Software citation](../CITATION.cff) · [Reuse terms](../LICENSE) · [Research checks](../.github/workflows/research-checks.yml) · [Release history](https://github.com/SLRICHRIS/goat-vocalization-audit/releases)

## Verified snapshot

[Version 1.0.0](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/tag/v1.0.0) is pinned to [e3f85bb](https://github.com/SLRICHRIS/goat-vocalization-audit/tree/e3f85bb0a311c02c3490f8b9ada954aefc4709a7). The [verification run](https://github.com/SLRICHRIS/goat-vocalization-audit/actions/runs/51255630384) passed 13 groups in a read-only container. The [verification report](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/download/v1.0.0/verification.json) records the environment and scope. The [checksums](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/download/v1.0.0/SHA256SUMS) cover the two downloadable archives, revision, version, verification report and release notes.

[Explore the live study](https://slrichris.github.io/goat-vocalization-audit/) or [download the offline site](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/download/v1.0.0/goat-vocalization-audit-v1.0.0-site.zip). The [deployment](https://github.com/SLRICHRIS/goat-vocalization-audit/actions/runs/51255953604) uses the generated static files on the [gh-pages branch](https://github.com/SLRICHRIS/goat-vocalization-audit/tree/gh-pages). The evidence links in the site point to the exact research revision.

## Cite the evidence

Give the software version and full commit, chapter identifier, cohort and evidence file. The version in [VERSION](../VERSION) matches the software citation and [change history](../CHANGELOG.md). The maintainer account is [SLRICHRIS](https://github.com/SLRICHRIS). The original dataset authors have separate entries in the citation file. Confirm author order, name spelling and researcher identifiers with the contributors before adding personal identifiers.

The DOIs under the data references identify the source datasets. Use a software DOI only after the archive has published a record for this software and version.

## Release checks

1. Update VERSION, CITATION.cff, CHANGELOG.md and the [release notes](release-notes.md) together. Review all evidence and changes to provenance.
2. On every main push or pull request, the [research workflow](../.github/workflows/research-checks.yml) checks manifests and builds a read-only verification image. It runs all 13 groups, with three checksum-verified external inputs. A missing input or failed comparison stops packaging. The resulting reviewer artifact is retained for 14 days.
3. A maintainer can start **Research checks** on main and select **Publish**. The first release is also enabled by its specific publication marker on the main commit. The publishing job has a separate token with write access and consumes only the verified package. It refuses to overwrite a release or tag.
4. Confirm the published tag, REVISION and verification.json agree. Download all project assets into an empty directory and run `sha256sum --check SHA256SUMS`. Use the named source archive for a fixed snapshot. The platform also provides automatically generated source downloads whose compression can differ.

The [packaging script](../scripts/package_release.py) uses tracked Git objects for the source ZIP. The site ZIP contains an offline index, charts and eight reports. Links to the repository point to the verified revision. Neither ZIP includes raw audio, external input downloads, learned model weights or virtual environments.

## Archive the version

The repository maintainer can connect the project in [Zenodo GitHub settings](https://zenodo.org/account/settings/github/) before publishing a release. Confirm the resulting record matches the tag, creators and rights. If a release predates integration, use [a new software deposit](https://zenodo.org/uploads/new) with that release's verified source ZIP and checksum, version and exact commit URL. Check for an existing record first to avoid duplication. Review licensing separately for code and the included research material. A deposit must preserve each provider's terms.

After publication, confirm that the DOI resolves to the correct release. Link the record from the release notes and add the verified software identifier to the citation metadata on main. Never move the published tag to change metadata.

## Build or publish the research site

Run the following from a clean checkout. For the local build, omit the revision argument to use the current main branch in evidence links.

```sh
python scripts/build_site.py --revision "$(git rev-parse HEAD)"
python -m http.server 8000 --bind 127.0.0.1 --directory build/site
```

Open [the local site](http://127.0.0.1:8000/). The build reads existing evidence tables, checks chart totals and link targets and copies an explicit set of public assets. It requires no analytics, third-party scripts or JavaScript. The [site workflow](../.github/workflows/pages.yml) also validates pull requests. The published version uses the `gh-pages` branch as its source. To update that branch for a later release, check out the verified research tag in a clean clone and run the following. Use a fresh build directory and review the worktree for any old assets before publishing.

```sh
git fetch origin gh-pages
git worktree add --detach ../goat-site origin/gh-pages
python scripts/build_site.py --revision "$(git rev-parse HEAD)" --output build/site
cp -R build/site/. ../goat-site/
git -C ../goat-site add -A
git -C ../goat-site diff --cached --stat
```

Review the staged changes in the dedicated worktree before committing and pushing `HEAD:gh-pages` without force. Check the resulting deployment. To switch to automatic deployment from main, choose **GitHub Actions** in [Settings → Pages](https://github.com/SLRICHRIS/goat-vocalization-audit/settings/pages), then run **Research site** on main. Only a successful deployment establishes a live site.
