"""Generate the code reference pages and navigation."""

from pathlib import Path

import mkdocs_gen_files

root = Path(__file__).parent.parent
src = root / "src"
dovelet = src / "dovelet"

full_doc_path = Path("reference", "reference.md")

files = []
modules = ["_helpers", "application/hydra_helper", "post_processing"]

for module in modules:
    files.extend(list((dovelet / module).rglob("*.py")))

doc_parts = []

for path in files:
    module_path = path.relative_to(src).with_suffix("")
    parts = tuple(module_path.parts)

    if parts[-1] == "__init__":
        continue

    doc_parts.append(parts)

with mkdocs_gen_files.open(full_doc_path, "w") as fd:
    fd.write("""# Developer Section

This section is intended for developers.
It contains additional information about the DOVELET package that a user of DOVELET does not necessarily need to know.

""")
    for parts in doc_parts:
        ident = ".".join(parts)
        fd.write(f"""::: {ident}
    options:
        show_root_full_path: true

""")
