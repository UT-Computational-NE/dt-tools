"""Sphinx configuration for the dt-tools documentation.

The pages are the repository's own Markdown files, pulled in with MyST's
``{include}``, and an API reference generated from the docstrings. Read the
Docs builds it from ``.readthedocs.yaml``, and CI's ``docs`` job builds it
with every warning an error.
"""

# Sphinx reads its settings by these lowercase names, copyright included.
# pylint: disable=invalid-name,redefined-builtin

import ast
import importlib
import inspect
import pkgutil
import posixpath
import re
from pathlib import Path

from sphinx.util import logging

logger = logging.getLogger(__name__)

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
GITHUB = "https://github.com/UT-Computational-NE/dt-tools"

project = "dt-tools"
author = "Ben Collins, Jonathan Salem and Nick Luciano"
copyright = "2026, Board of Regents, The University of Texas System"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
]

# No MyST extensions, and dollarmath above all: VERIFICATION.md writes
# reactivity in dollars, as 0.5$, which must stay text.
myst_enable_extensions = []

# docs/agents/ holds maintainers' untracked agent files, which are not docs.
exclude_patterns = ["_build", "agents"]

html_theme = "pydata_sphinx_theme"
html_title = "dt-tools"
html_theme_options = {
    "icon_links": [
        {"name": "GitHub", "url": GITHUB, "icon": "fa-brands fa-github"},
    ],
}

autodoc_member_order = "bysource"
napoleon_numpy_docstring = False


# Links in the included Markdown files ------------------------------------

#: Repository paths the site shows as pages, and the page each one is.
PAGES = {
    "README.md": "index",
    "CONTRIBUTING.md": "contributing",
    "GLOSSARY.md": "glossary",
    "VERIFICATION.md": "verification",
    "docs/adr": "decisions",
}

_LINK = re.compile(r"\]\(([^)\s]+)\)")
_ON_GITHUB = re.compile(re.escape(GITHUB) + r"/(?:blob|tree)/master/(.*)")


def retarget(target, here):
    """Where a link in a repository Markdown file should go in the site.

    A link to a file the site shows as a page, whether by GitHub URL or by
    relative path, goes to that page. Any other relative link goes to the
    file on GitHub, since the site does not carry it. A relative link to a
    path that does not exist is left alone, for MyST to report as broken.
    Everything else, such as an external URL or an anchor, is left alone
    too.

    Args:
        target: The link's target, as written in the Markdown.
        here: The directory of the file holding the link, relative to the
            repository root, in POSIX form ("." for the root).

    Returns:
        The target to link to in the site.
    """
    path, hash_, fragment = target.partition("#")
    on_github = _ON_GITHUB.fullmatch(path)
    if on_github:
        repo_path = on_github.group(1)
    elif path:
        repo_path = posixpath.normpath(posixpath.join(here, path))
        # An external URL is no path in the repository, so it stays too.
        if not (REPO / repo_path).exists():
            return target
    else:
        return target
    repo_path = repo_path.rstrip("/")
    if repo_path in PAGES:
        # MyST reads a leading / as the docs source directory.
        return f"/{PAGES[repo_path]}.md{hash_}{fragment}"
    kind = "tree" if (REPO / repo_path).is_dir() else "blob"
    return f"{GITHUB}/{kind}/master/{repo_path}{hash_}{fragment}"


def _retarget_included(app, relative_path, parent_docname, content):
    """Point the links in an included Markdown file at the site."""
    del parent_docname
    included = (Path(app.srcdir) / relative_path).resolve()
    here = included.parent.relative_to(REPO).as_posix()
    content[0] = _LINK.sub(
        lambda m: f"]({retarget(m.group(1), here)})", content[0]
    )


# The API reference --------------------------------------------------------

API = DOCS / "api"
PACKAGE = "dt_tools"


def _modules():
    """Every public module of the package, by name, in sorted order."""
    package = importlib.import_module(PACKAGE)
    names = [PACKAGE] + [
        info.name
        for info in pkgutil.walk_packages(package.__path__, PACKAGE + ".")
    ]
    return {
        name: importlib.import_module(name)
        for name in sorted(names)
        if not any(part.startswith("_") for part in name.split("."))
    }


def _assigned(module):
    """The names an assignment at the top level of a module binds."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
    return names


def _is_class_or_function(value):
    """Whether ``value`` is a class or function, which names its module."""
    return inspect.isclass(value) or inspect.isfunction(value)


def _defines(module, name, value):
    """Whether ``module`` is where ``value`` is defined, not imported."""
    if _is_class_or_function(value):
        return value.__module__ == module.__name__
    # A constant's __module__ is missing, or names its class's module.
    return name in _assigned(module)


def _listed(module):
    """The names a module's page lists: its __all__, or its public names."""
    if hasattr(module, "__all__"):
        return list(module.__all__)
    return [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and not inspect.ismodule(value)
        and _defines(module, name, value)
    ]


def _directive(value):
    """The autodoc directive that documents ``value``, with its options."""
    if inspect.isclass(value):
        kind = (
            "autoexception" if issubclass(value, BaseException) else "autoclass"
        )
        return kind, [":members:", ":show-inheritance:"]
    if inspect.isfunction(value):
        return "autofunction", []
    # A long value, such as a table of nuclear data, would bury the page.
    return "autodata", [] if len(repr(value)) <= 60 else [":no-value:"]


def _pages():
    """The API reference's pages, as {page name: reStructuredText}.

    Each object is documented once, on the page of the module that defines
    it. A page's summary table lists the module's names, and a name it
    re-exports links to where it is documented.
    """
    modules = _modules()
    listed = {name: _listed(module) for name, module in modules.items()}
    # Where each re-exported name is documented, found by its name and the
    # object itself.
    documented = {}
    for name, module in modules.items():
        for member in listed[name]:
            value = getattr(module, member)
            if _defines(module, member, value):
                documented[member, id(value)] = f"{name}.{member}"

    pages = {}
    for name, module in modules.items():
        lines = [name, "=" * len(name), "", f".. automodule:: {name}", ""]
        targets, defined_here = [], []
        for member in listed[name]:
            value = getattr(module, member)
            if _defines(module, member, value):
                targets.append(f"{name}.{member}")
                defined_here.append((member, value))
                continue
            target = documented.get((member, id(value)))
            if target is None:
                definer = (
                    value.__module__
                    if _is_class_or_function(value)
                    else "the module that defines it"
                )
                logger.warning(
                    "%s.%s is re-exported, but the module that defines it does "
                    "not list it, so the API reference has nowhere to link it. "
                    "Add it to the __all__ of %s, or, if it is imported under "
                    "another name, import it under its own.",
                    name,
                    member,
                    definer,
                )
                continue
            targets.append(target)
        # Every name below is written in full, and autosummary refuses one
        # that starts with the current module.
        lines += [".. currentmodule:: None", ""]
        if targets:
            lines += [".. autosummary::", ""]
            lines += [f"   ~{target}" for target in targets]
            lines += [""]
        for member, value in defined_here:
            directive, options = _directive(value)
            lines += [f".. {directive}:: {name}.{member}"]
            lines += [f"   {option}" for option in options]
            lines += [""]
        children = [
            child
            for child in modules
            if child.rpartition(".")[0] == name
        ]
        if children:
            lines += [".. toctree::", "   :maxdepth: 1", ""]
            lines += [f"   {child}" for child in children]
            lines += [""]
        pages[name] = "\n".join(lines)
    return pages


def _write_api(app):
    """Write the API reference into docs/api/, removing any stale page."""
    del app
    API.mkdir(exist_ok=True)
    pages = _pages()
    for stale in API.glob("*.rst"):
        if stale.stem not in pages:
            stale.unlink()
    for name, text in pages.items():
        path = API / f"{name}.rst"
        # Rewriting an unchanged page would make Sphinx read it again.
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")


def setup(app):
    """Connect the link rewriting and the API reference to the build."""
    app.connect("include-read", _retarget_included)
    app.connect("builder-inited", _write_api)
