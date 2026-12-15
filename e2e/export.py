"""Optional real PSD2Live integration test. Supply an installation, its version, and a fresh directory."""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture import make_fixture
from rig_tools import register
from live2d_pipeline import main


def test_export(tool, version, root):
    root.mkdir(parents=True, exist_ok=False)
    make_fixture(root/"source")
    result = register(root/"source/parts.json", root/"layers")
    assert result["iou"] == 1 and result["rgb_mae"] == 0, result
    recipe = Path(__file__).resolve().parents[1]/"examples/post_rig.json"
    out = root/"rig"
    with contextlib.redirect_stdout(io.StringIO()):
        code = main(["run-p2l","--layout",str(root/"layers/layout.json"),"--out",str(out),
                     "--post-rig",str(recipe),"--name","probe","--app-version",version,"--allow-deformer-renames",
                     "--face-rect","100,50,568,550","--p2l-dir",str(tool)])
    if code:
        raise SystemExit(f"Export failed ({code}). Inspect {out} locally.")
    for name in ("export_web/index.html","probe.psd2live","poses_face.png","poses_full.png"):
        assert (out/name).stat().st_size > 0, name
    report = json.loads((out/"export_report.json").read_text(encoding="utf8"))
    assert report["requested_app_version"] == version
    for entry in ("moc3_validation","vts_validation"):
        assert report[entry]["ok"] and not report[entry]["physics_unmatched_outputs"], entry
    losses = report["export_losses"]
    assert losses["total_dropped"] == losses["deformer_id_warnings"]
    print("Deformer ID warnings:", losses["deformer_id_warnings"])
    print("Verified registration, pose sheets, project, WebGL bundle and both native manifests.")
    print("Approximations:",report["export_losses"]["total_approximated"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", type=Path)
    parser.add_argument("version")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    test_export(args.tool, args.version, args.output)
