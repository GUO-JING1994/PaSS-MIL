# Anonymous Release Checklist

Before publishing, run the repository scans documented below and review every
match. Do not commit data, features, checkpoints, outputs, logs, archives, or
environment files containing credentials.

Inspect the repository for absolute home paths, personal addresses, experiment
service identifiers, credentials, and source-control URLs. Also inspect Git
remotes and commit authors immediately before publication.

Publish the anonymous orphan branch only to an anonymous remote. Git remotes
and commit authors are not tracked project files, so they must be verified in
the local Git configuration immediately before pushing.
