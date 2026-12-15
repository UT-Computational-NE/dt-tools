# Distribute as reactor-dt-tools, import as dt_tools

dt-tools is published on PyPI as `reactor-dt-tools`, while the import package stays `dt_tools` and the project, repository and citation keep the name dt-tools. PyPI refuses a new project whose name matches an existing one once `-`, `_` and `.` are removed and `l`/`i` and `o` are read as `1` and `0`, and both `dt-tools` and `dt_tools` collide that way with the unrelated `dttools`. Renaming the import package to match would break every user's imports for a packaging constraint, so only the distribution name changes.

## Considered Options

- **`ut-dt-tools`**: names the owner, but says nothing about what the package is for.
- **`netl-dt-tools`**: NETL is also the DOE's National Energy Technology Laboratory, and the library is not specific to the UT TRIGA.
- **Rename the import package too**: one name everywhere, at the cost of every existing `import dt_tools`.

## Consequences

- PyPI names are permanent: this cannot be undone once the first release is uploaded.
- An environment that installed dt-tools from a checkout before the rename has a `dt_tools` distribution; `pip uninstall dt_tools` before reinstalling, or two distributions will own the same package.
