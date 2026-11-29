def test_library_is_consistent(lib):
    assert lib.check() == []


def test_every_recipe_loads(lib):
    for rid in lib.recipes:
        assert callable(lib.load(rid)), rid


def test_library_covers_every_stage(lib):
    assert set(lib.playbooks) == set(range(1, 14))
    for stage in range(2, 11):
        assert lib.by_stage(stage), stage


def test_catalog_is_current(lib):
    from dsa.catalog import render
    assert (lib.root / "CATALOG.md").read_text() == render(lib), "run: python -m dsa.catalog"
