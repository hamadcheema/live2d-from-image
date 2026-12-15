import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rig_tools as rt


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf8")
    return str(path)


def test_full_canvas_and_crop(tmp_path, capsys):
    ref = Image.new("RGBA", (10, 9))
    chip = Image.new("RGBA", (3, 3), "red")
    ref.paste(chip, (3, 4))
    ref.save(tmp_path / "ref.png")
    chip.save(tmp_path / "a.png")
    plan = dict(reference="ref.png", layers=[
        dict(id="face", file="ref.png", tags=["face"]),
        dict(id="pin", file="a.png", origin=[3,4])])
    p = write(tmp_path/"request.json",plan)
    out = tmp_path/"out"
    assert rt.main(["register",p,str(out)]) == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["iou"] == 1 and metrics["rgb_mae"] == 0
    assert metrics["covered_pixels"] == 9
    doc = json.loads((out/"layout.json").read_text())
    assert doc["layers"][0]["rect"] == dict(left=2,top=3,width=5,height=5)
    assert doc["layers"][1]["rect"]["left"] == 3
    assert doc["layers"][1]["tags"] == ["object"]
    assert (out/"parts/pin.png").is_file()
    assert rt.main(["register",p,str(out)]) == 2
    assert "Error" in capsys.readouterr().err
    assert rt.main(["register",p]) == 2
    plan["layers"][1]["origin"]=[4,4]
    result=rt.register(Path(write(Path(p),plan)),tmp_path/"shifted")
    assert result["iou"] == .75 and result["rgb_mae"] > 0


@pytest.mark.parametrize("change",[
    {"id":"../x"},{"id":"HEAD"},{"file":"../ref.png"},{"file":"blank.png"},
    {"file":"crop.png"},{"origin":[-1,0]},{"origin":[0,.5]},{"origin":[1,2]},
    {"tags":"head"}
])
def test_reject_bad_layer(tmp_path,change):
    Image.new("RGBA",(4,4),"blue").save(tmp_path/"ref.png")
    Image.new("RGBA",(4,4)).save(tmp_path/"blank.png")
    Image.new("RGBA",(2,2),"red").save(tmp_path/"crop.png")
    p=tmp_path/"plan.json"
    write(p,dict(reference="ref.png",layers=[dict(id="head",file="ref.png"),{"id":"clip","file":"ref.png",**change}]))
    with pytest.raises(ValueError):
        rt.register(p,tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_empty_plan_and_alpha(tmp_path):
    p=tmp_path/"plan.json"
    Image.new("RGBA",(2,2),(1,2,3,1)).save(tmp_path/"ref.png")
    for layers in [[],[dict(id="head",file="ref.png")]]:
        write(p,dict(reference="ref.png",layers=layers))
        with pytest.raises(ValueError):
            rt.register(p,tmp_path/"out")


def test_measured_cross_axis_correction(tmp_path,capsys):
    p=write(tmp_path/"fit.json",dict(response=[[2,1],[0,4]],residual=[5,4],fraction=.5))
    assert rt.main(["fit",p]) == 0
    assert json.loads(capsys.readouterr().out)["delta"] == [1,.5]
    for response in ([[1,1],[1,1]],[[0,0],[0,0]], [[1]],[[1,0],[0,1e-9]]):
        with pytest.raises(ValueError):
            rt.fit(dict(response=response,residual=[1,1]))
    with pytest.raises(ValueError):
        rt.fit(dict(response=np.eye(2),residual=[2,3],fraction=2))
    with pytest.raises(ValueError):
        rt.fit(dict(response=np.eye(2),residual=[2,np.nan]))


def test_swing_is_pinned_and_fits_brush_budget():
    points=[[0,0],[4,0],[1,10],[5,10],[2,20],[6,20]]
    request=dict(vertices=points,distance=[0,0,.5,.5,1,1],travel=10,lift=2,pin=.1)
    result=rt.swing(request)
    assert len(result["operations"])<=16
    recon=np.zeros((6,2))
    for op in result["operations"]:
        recon[op.get("selection",{}).get("indices",list(range(6)))] += np.array(op["delta"])*[6,20]
    np.testing.assert_allclose(recon[:2],0,atol=.001)
    np.testing.assert_allclose(recon[-1],[10,-2],atol=.001)
    assert 0 < recon[2,0] < 5
    assert rt.swing({**request,"travel":-10,"lift":0})["operations"]
    assert rt.swing({**request,"travel":0,"lift":0})["operations"] == [{"type":"translate","delta":[0,0]}]
    for change in [dict(pin=1),dict(distance=[1]),dict(distance=[-1]*6),dict(vertices=[[0,0]]*6)]:
        with pytest.raises(ValueError):
            rt.swing({**request,**change})


def test_motion_trace(tmp_path,capsys):
    req=dict(triangles=[0,1,2],frames=[
        dict(vertices=[0,0,4,0,0,4],driver=0),
        dict(vertices=[0,0,4,0,2,4],driver=1),
        dict(vertices=[0,0,4,0,3,4],driver=1),
        dict(vertices=[0,0,4,0,1,4],driver=0)],fps=10)
    path=tmp_path/"trace.json"
    assert rt.main(["audit",write(path,req)])==0
    report=json.loads(capsys.readouterr().out)
    assert report["max_travel_px"]==3 and report["longest_limit_s"]==.2
    req["frames"][1]["vertices"][-1]=-4
    assert rt.main(["audit",write(path,req)])==1
    assert json.loads(capsys.readouterr().out)["inverted_frames"]==[1]
    req["frames"][1]["vertices"][-1]=.1
    assert rt.audit(req)["collapsed_frames"]==[1]
    for change in [dict(fps=0),dict(frames=[]),dict(triangles=[-1,1,2]),dict(triangles=[0,1,9]),dict(triangles=[1,1,2]),dict(triangles=[0,.1,2]),dict(frames=req["frames"][:1])]:
        with pytest.raises(ValueError):
            rt.audit({**req,**change})
    for verts in ([1,2,3,4], [0,0,0,1,2,float("nan")]):
        with pytest.raises(ValueError):
            rt.audit({**req,"frames":[req["frames"][0],dict(vertices=verts,driver=0)]})
