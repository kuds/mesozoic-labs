"""Every media tool writes into a website checkout and stops before rendering when there is none."""

import importlib
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "arguments"),
    [
        ("tools.render_turntables", ()),
        ("tools.export_specimens", ()),
        ("environments.dibothrosuchus_elaphros.scripts.render_review", ("trace.npz",)),
        ("environments.velociraptor_mongoliensis.scripts.render_review", ("film",)),
        ("environments.tyrannosaurus_rex.scripts.render_review", ("film",)),
        ("examples.triceratops_horridus.render_review", ("trace.npz",)),
    ],
)
def test_media_tools_name_a_missing_website_checkout(monkeypatch, tmp_path, module, arguments) -> None:
    if module == "tools.export_specimens":
        pytest.importorskip("trimesh")
    main = importlib.import_module(module).main
    monkeypatch.setattr(sys, "argv", [module, *arguments, "--site", str(tmp_path)])
    with pytest.raises(SystemExit, match="No website checkout at .*--site"):
        main()
    assert not list(tmp_path.iterdir())
