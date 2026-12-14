"""Generate ``llms.txt``, ``llms-full.txt`` and ``api.json`` in ``docs/`` for AI tools.

Run with:
    uv run python tools/build_llms.py          # rewrite the files
    uv run python tools/build_llms.py --check  # fail if they are stale
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import tomllib
from pathlib import Path
from typing import Any

import noisecov

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SITE = "https://bibymaths.github.io/noisecov"
SUMMARY = (
    "Python package that estimates covariance among latent features when every measurement "
    "has a known, possibly different, Gaussian measurement error."
)
# One line per page in the navigation; a missing entry is an error.
PAGES = {
    "index.md": "Overview and install",
    "getting-started.md": "Inputs, outputs and first calls",
    "intents.md": "Copyable snippets by task, with rules for using them",
    "choosing-a-method.md": "Which estimator to use",
    "single-cell.md": "AnnData, and why posterior summaries must not be used as input",
    "statistical-model.md": "The measurement-error model",
    "corrected-covariance.md": "The moment correction",
    "maximum-likelihood.md": "Dense heteroscedastic maximum likelihood",
    "factor-model.md": "Low-rank factor model",
    "correlation.md": "Latent correlation",
    "uncertainty.md": "Intervals and how well they cover",
    "rank-selection.md": "Choosing the number of factors",
    "missing-values.md": "Fitting with unmeasured values",
    "calibration.md": "Checking supplied error bars against replicates",
    "limitations.md": "Assumptions and failure cases",
    "simulations.md": "Results on data with known truth",
    "real-data.md": "Results on replicate proteomics data",
    "real-data-p100.md": "Results on replicate phosphoproteomics data",
    "scaling.md": "Run time and memory",
    "theory.md": "What is and is not established",
    "existing-tools.md": "Related software",
}
NOT_INCLUDED = ("api.md", "contributing.md", "project/")


def nav_pages() -> list[tuple[str, str]]:
    """``(section, page)`` pairs from the navigation, without project pages."""
    nav = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))["project"]["nav"]
    pages: list[tuple[str, str]] = []

    def walk(entries: list[dict[str, Any]], section: str) -> None:
        for entry in entries:
            for title, value in entry.items():
                if isinstance(value, list):
                    walk(value, title)
                elif not value.startswith(NOT_INCLUDED):
                    pages.append((section, value))

    walk(nav, "Overview")
    return pages


def signature(obj: Any) -> str:
    """A signature that does not depend on memory addresses or annotation quoting."""
    described = inspect.signature(obj)
    parts, keyword_only_marked = [], False
    for parameter in described.parameters.values():
        text = parameter.name
        if parameter.kind is parameter.VAR_KEYWORD:
            text = f"**{text}"
        elif parameter.kind is parameter.KEYWORD_ONLY and not keyword_only_marked:
            parts.append("*")
            keyword_only_marked = True
        if parameter.annotation is not parameter.empty:
            text += f": {parameter.annotation}"
        if parameter.default is not parameter.empty:
            default = parameter.default
            shown = default.__name__ if inspect.isfunction(default) else repr(default)
            text += f" = {shown}"
        parts.append(text)
    result = "" if described.return_annotation is described.empty else described.return_annotation
    return f"({', '.join(parts)})" + (f" -> {result}" if result else "")


def entry(name: str, obj: Any) -> dict[str, Any]:
    doc = inspect.getdoc(obj) or ""
    record: dict[str, Any] = {
        "name": name,
        "kind": "class" if inspect.isclass(obj) else "function",
        "signature": signature(obj),
        "summary": " ".join(doc.split("\n\n")[0].split()),
        "doc": doc,
    }
    if inspect.isclass(obj):
        record["methods"] = [
            {
                "name": method_name,
                "signature": signature(method),
                "doc": inspect.getdoc(method) or "",
            }
            for method_name, method in vars(obj).items()
            if inspect.isfunction(method) and not method_name.startswith("_")
        ]
    return record


def intents() -> list[dict[str, str]]:
    text = (DOCS / "intents.md").read_text(encoding="utf-8")
    found = []
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = section.partition("\n")
        block = re.search(r"```(python|bash)\n(.*?)```", body, re.S)
        if block:
            found.append({"intent": title, "language": block[1], "code": block[2]})
    return found


def api_json(api: list[dict[str, Any]]) -> str:
    payload = {
        "name": "noisecov",
        "version": noisecov.__version__,
        "summary": SUMMARY,
        "install": "pip install noisecov",
        "documentation": SITE,
        "intents": intents(),
        "api": api,
    }
    return json.dumps(payload, indent=2) + "\n"


def url(page: str) -> str:
    return f"{SITE}/{page.removesuffix('.md')}.html"


def llms_txt() -> str:
    lines = [
        "# noisecov",
        "",
        f"> {SUMMARY}",
        "",
        "`sd` is a standard deviation on the same scale as `X`, with shape (observations, "
        "features). Do not pass posterior means and standard deviations to the estimators. "
        "Noise correlated between features must be given as `error_cov`.",
    ]
    current = None
    for section, page in nav_pages():
        if section != current:
            lines += ["", f"## {section}", ""]
            current = section
        lines.append(f"- [{page.removesuffix('.md')}]({url(page)}): {PAGES[page]}")
    lines += [
        "",
        "## Optional",
        "",
        f"- [llms-full.txt]({SITE}/llms-full.txt): all of the above and the API in one file",
        f"- [api.json]({SITE}/api.json): signatures, docstrings and task snippets as JSON",
        f"- [API reference]({url('api.md')}): the same signatures as a web page",
    ]
    return "\n".join(lines) + "\n"


def llms_full(api: list[dict[str, Any]]) -> str:
    out = ["# noisecov", "", f"> {SUMMARY}"]
    for _, page in nav_pages():
        text = (DOCS / page).read_text(encoding="utf-8")
        text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)  # front matter
        text = re.sub(r"<!-- (BEGIN|END) \S+ -->\n?", "", text)
        text = "\n".join(line for line in text.split("\n") if not line.startswith("!["))
        out += ["", f"<!-- source: {url(page)} -->", "", text.strip()]
    out += ["", "# API reference"]
    for record in api:
        out += ["", f"## noisecov.{record['name']}{record['signature']}", "", record["doc"]]
        for method in record.get("methods", []):
            out += ["", f"### {record['name']}.{method['name']}{method['signature']}"]
            out += ["", method["doc"]]
    return "\n".join(out).rstrip() + "\n"


def build() -> dict[str, str]:
    api = [entry(name, getattr(noisecov, name)) for name in sorted(noisecov.__all__)]
    return {
        "llms.txt": llms_txt(),
        "llms-full.txt": llms_full(api),
        "api.json": api_json(api),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    stale = []
    for name, content in build().items():
        path = DOCS / name
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            stale.append(name)
            if not arguments.check:
                path.write_text(content, encoding="utf-8")
    if arguments.check and stale:
        raise SystemExit(f"stale AI files: {', '.join(stale)}; run tools/build_llms.py")


if __name__ == "__main__":
    main()
