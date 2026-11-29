"""Parse, check and load recipe cards and stage playbooks.

A recipe card is a markdown file with YAML front matter and exactly one
```python block. The block defines the function named in `entry`. The
"blanks" the app fills are that function's parameters, and every one of
them must be listed under `inputs`.

A playbook is a markdown file whose numbered questions point at recipes
with lines like `Recipe: welch_t_test` (or `Recipe: none`).
"""
from __future__ import annotations

import ast
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_FIELDS = [
    "id", "title", "stage", "category", "use_when", "entry",
    "inputs", "returns", "prechecks", "requires", "source",
]
REQUIRED_SECTIONS = ["## Read it", "## Report as", "## Common mistakes", "## Code"]
CODE_RE = re.compile(r"```python\n(.*?)```", re.S)
SQL_RE = re.compile(r"```sql\n(.*?)```", re.S)
RECIPE_REF_RE = re.compile(r"Recipe:\s*([a-z0-9_, ]+)")


@dataclass
class Recipe:
    id: str
    path: Path
    meta: dict
    body: str
    code: str

    @property
    def sql(self) -> str | None:
        """The card's SQL version, if it has one (```sql block)."""
        m = SQL_RE.search(self.body)
        return m.group(1) if m else None

    @property
    def entry(self) -> str:
        return self.meta["entry"]

    @property
    def input_names(self) -> list[str]:
        return [next(iter(i)) if isinstance(i, dict) else str(i) for i in self.meta["inputs"]]

    def load(self):
        """Run the card's code in a fresh namespace and return the entry function."""
        ns: dict = {"__name__": f"recipe_{self.id}"}
        exec(compile(self.code, str(self.path), "exec"), ns)
        return ns[self.entry]


@dataclass
class Playbook:
    stage: int
    path: Path
    text: str
    recipe_refs: list[str] = field(default_factory=list)


def _parse_card(path: Path) -> Recipe:
    text = path.read_text()
    if not text.startswith("---\n"):
        raise ValueError(f"{path}: missing front matter")
    _, fm, body = text.split("---\n", 2)
    meta = yaml.safe_load(fm)
    blocks = CODE_RE.findall(body)
    if len(blocks) != 1:
        raise ValueError(f"{path}: expected exactly 1 python block, found {len(blocks)}")
    return Recipe(id=meta.get("id", ""), path=path, meta=meta, body=body, code=blocks[0])


def _parse_playbook(path: Path) -> Playbook:
    text = path.read_text()
    stage = int(path.name.split("_", 1)[0])
    refs: list[str] = []
    for m in RECIPE_REF_RE.finditer(text):
        for r in m.group(1).split(","):
            r = r.strip()
            if r and r != "none":
                refs.append(r)
    return Playbook(stage=stage, path=path, text=text, recipe_refs=refs)


class Library:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.recipes: dict[str, Recipe] = {}
        for p in sorted((self.root / "recipes").glob("*/*.md")):
            r = _parse_card(p)
            if r.id in self.recipes:
                raise ValueError(f"duplicate recipe id {r.id}")
            self.recipes[r.id] = r
        self.playbooks: dict[int, Playbook] = {
            pb.stage: pb
            for pb in (_parse_playbook(p) for p in sorted((self.root / "playbooks").glob("*.md")))
        }

    def get(self, recipe_id: str) -> Recipe:
        return self.recipes[recipe_id]

    def load(self, recipe_id: str):
        return self.recipes[recipe_id].load()

    def by_stage(self, stage: int) -> list[Recipe]:
        return [r for r in self.recipes.values() if r.meta["stage"] == stage]

    def check(self) -> list[str]:
        """Return every problem found. An empty list means the library is consistent."""
        problems: list[str] = []
        referenced = {ref for pb in self.playbooks.values() for ref in pb.recipe_refs}
        for pb in self.playbooks.values():
            for ref in pb.recipe_refs:
                if ref not in self.recipes:
                    problems.append(f"{pb.path.name}: unknown recipe '{ref}'")
        for rid, r in self.recipes.items():
            where = f"{r.path.parent.name}/{r.path.name}"
            missing = [f for f in REQUIRED_FIELDS if f not in r.meta]
            if missing:
                problems.append(f"{where}: missing fields {missing}")
                continue
            if r.path.stem != rid:
                problems.append(f"{where}: id '{rid}' does not match file name")
            if r.path.parent.name != r.meta["category"]:
                problems.append(f"{where}: category '{r.meta['category']}' does not match folder")
            for s in REQUIRED_SECTIONS:
                if s not in r.body:
                    problems.append(f"{where}: missing section '{s}'")
            try:
                tree = ast.parse(r.code)
            except SyntaxError as e:
                problems.append(f"{where}: syntax error {e}")
                continue
            fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            if r.entry not in fns:
                problems.append(f"{where}: entry '{r.entry}' not defined")
                continue
            params = [a.arg for a in fns[r.entry].args.args + fns[r.entry].args.kwonlyargs]
            if set(params) != set(r.input_names):
                problems.append(
                    f"{where}: inputs {sorted(r.input_names)} != entry params {sorted(params)}"
                )
            if rid not in referenced:
                problems.append(f"{where}: not referenced by any playbook")
            stage = r.meta["stage"]
            pb = self.playbooks.get(stage)
            if pb is None or rid not in pb.recipe_refs:
                problems.append(f"{where}: stage {stage} playbook does not reference it")
        return problems

    def signature(self, recipe_id: str) -> str:
        return f"{self.recipes[recipe_id].entry}{inspect.signature(self.load(recipe_id))}"


def load_library(root: Path = ROOT) -> Library:
    return Library(root)
