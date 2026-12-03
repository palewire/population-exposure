# Repository setup

The package metadata, source layout, typed marker, tests, and documentation
have been configured for `population-exposure`.

Done:

- [x] Move the `Unreleased` changelog entries into a dated release section
      (done for `0.1.0rc2`).

Still open:

- [ ] Configure required checks and review rules for `main`. A check of the
      branch protection settings found none on `main`.
- [ ] If `.github/CODEOWNERS` should require reviews, turn on "Require review
      from Code Owners" under Settings > Branches (or in a ruleset). The file
      only asks for reviews on its own.
- [ ] Review the package publishing settings and trusted publisher.
- [ ] Obtain explicit approval before creating a tag, release, or publication.
