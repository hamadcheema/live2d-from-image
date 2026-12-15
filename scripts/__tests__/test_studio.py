"""End-to-end file contracts for the portable rig tools."""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import studio as s


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf8")
    return path


def test_recipe_and_layer_order():
    rows = [dict(id=i, tags=[tag]) for i, tag in
            [('n','neck'),('jacket','top'),('tee','top'),('bob','hair'),('face','face')]]
    rows[3]['tags'].append('back')
    plan = {'outfits': [['tee'],['jacket']], 'swings': [
        {'id':'ParamHair','layers':['bob'],'pivot':[.5,.1],'degrees':9}],
        'corrections':[{'target':'face','axis':'ParamAngleX','key':20,
                        'response':[[20,0],[0,10]],'residual':[2,-1]}]}
    with pytest.raises(ValueError, match='behind'):
        s.compile_rig(rows,plan)
    rows.insert(0,rows.pop(3))
    plan["order"]=[["bob","n"]]
    rig, expressions = s.compile_rig(rows,plan)
    assert rows[2]['variant']['switch_id']==1
    assert rig['physics_modifiers'][0]['outputs'][0]['parameter']=='ParamHair'
    assert rig['author_axes'][0]['shapes'][0]['operations'][0]['delta']==[.05,-.05]
    assert any(e['id']=='exp_wink' for e in expressions)
    assert len(rig['web_ui']['toggles'])==1
    with pytest.raises(ValueError):
        s.compile_rig(rows,{'outfits':[['bad'],['tee']]})
    with pytest.raises(ValueError):
        s.compile_rig(rows,{'swings':plan['swings']*2})
    assert not s.compile_rig(rows,{"presets":False})[1]


def test_visual_motion_regressions(tmp_path):
    image = Image.new("RGB",(20,12),"white")
    image.save(tmp_path/'gold.png')
    image.paste("black",(2,2,6,6))
    image.save(tmp_path/'turns.png')
    stable = [0,0,10,0,0,10]
    write(tmp_path/'trace.json',dict(fps=60,triangles=[0,1,2],frames=[
        dict(driver=0,vertices=stable),dict(driver=.2,vertices=stable)]))
    report = s.compare(tmp_path,tmp_path/'gold.png',dict(regions=[[2,2,4,4]],min_motion=1))
    assert not report['ok'] and report['region_mae']==[255]
    assert report['max_travel_px']==0
    assert s.compare(tmp_path,tmp_path/'turns.png',{})['ok']
    moved = [x+15 for x in stable]
    write(tmp_path/'trace.json',dict(fps=60,triangles=[0,1,2],frames=[
        dict(driver=0,vertices=stable),dict(driver=.5,vertices=moved)]))
    report=s.compare(tmp_path,tmp_path/'turns.png',dict(root_tip=[0,2],min_relative_motion=1))
    assert report['max_travel_px']>20 and not report['ok']
    assert not s.compare(tmp_path,tmp_path/'turns.png',dict(attachment=[0,1,2],min_local_px=1))['ok']
    frames=[dict(driver=i/4,yaw=y,vertices=[0,0,10,0,i,10]) for i,y in enumerate([0,1,0,-1,0])]
    write(tmp_path/'trace.json',dict(fps=60,triangles=[0,1,2],frames=frames))
    result=s.compare(tmp_path,tmp_path/'turns.png',dict(root_tip=[0,2],min_return_px=5))
    assert result["return_px"]==4 and not result["ok"]
    frames[-1]["yaw"]=1
    write(tmp_path/'trace.json',dict(fps=60,triangles=[0,1,2],frames=frames))
    assert s.compare(tmp_path,tmp_path/'turns.png',dict(root_tip=[0,2]))["return_px"]==2
    with pytest.raises(ValueError):
        s.compare(tmp_path,tmp_path/'turns.png',dict(root_tip=[0,-1]))


def test_nb3_replay_preserves_visible_ink(tmp_path):
    image = Image.new('RGBA',(8,8),'red')
    image.save(tmp_path/'ref.png')
    image.save(tmp_path/'new.png')
    image.paste('blue',(0,0,3,3))
    image.save(tmp_path/'old.png')
    mask=Image.new('L',image.size)
    mask.paste(255,(4,4,8,8))
    mask.save(tmp_path/'mask.png')
    plan = write(tmp_path/'job.json',dict(reference='ref.png',layers=[
        dict(id='rear',file='old.png',repair=dict(mask='mask.png',file='new.png'))]))
    assert s.main(['nb3',str(plan),str(tmp_path/'batch')])==0
    with Image.open(tmp_path/'batch'/'layers'/'composite.png') as result:
        assert result.getpixel((0,0))==(0,0,255,255)
    assert s.main(['nb3',str(plan),str(tmp_path/'batch')])==2


def test_closed_stroke_creates_mouth_and_preserves_paint_order(tmp_path):
    parts=tmp_path/"parts"
    parts.mkdir()
    Image.new("RGBA",(48,9),"red").save(parts/"lip.png")
    mouth=dict(id="lip",tags=["mouth","open"],rect=dict(left=10,top=7,width=48,height=9),
               image=dict(path="parts/lip.png"))
    doc=dict(canvas=dict(width=88,height=64),layers=[mouth])
    s.fit_mouth(doc,tmp_path,dict(source="lip"))
    assert [r["tags"][1] for r in doc["layers"]]==["closed","open","lowerline","upperline"]
    assert doc["layers"][0]["image"]==mouth["image"]
    with pytest.raises(ValueError):
        s.fit_mouth(doc,tmp_path,dict(source="lip",height=100))


def test_templates_and_pinned_swing():
    ids=['shut','cavity','bottom','top']
    rows=[dict(id=k,tags=[]) for k in ids]
    profile=dict(mouth=dict(zip(['closed','cavity','lower','upper'],ids)),
        swings=[dict(id='ParamLocks',layers=['top'],pivot=[.5,.1],
            strand=dict(vertices=[[0,0],[1,0],[1,1]],distance=[0,0,1],travel=3))])
    rig,_=s.compile_rig(rows,profile)
    assert rows[0]["tags"]==["mouth","closed"]
    assert rig["author_axes"][0]["shapes"][0]["operations"][0]["delta"][0]==-3


def test_nb3_adapter_invocation_and_registration(tmp_path,monkeypatch):
    source=Image.new("RGBA",(14,12),"yellow")
    source.save(tmp_path/"ref.png")
    mask=Image.new("L",source.size)
    mask.paste(255,(0,0,2,2))
    mask.save(tmp_path/"area.png")
    plan=write(tmp_path/"request.json",dict(reference="ref.png",layers=[
        dict(id="body",file="ref.png"),
        dict(id="bob",description="Hair",tags=["hair","back"],
             repair=dict(description="Behind ear",mask="area.png"))]))
    calls=[]
    def fake(cmd,cwd,check):
        assert check and Path(cmd[0]).name=="provider"
        request=s.read(Path(cmd[1]))
        calls.append(request["mode"])
        if request["mode"]=="split":
            source.save(cwd/request["outputs"][0]["file"])
        else:
            Image.new("RGBA",source.size,"blue").save(cwd/request["output"])
    monkeypatch.setattr(s.subprocess,"run",fake)
    assert s.main(["nb3",str(plan),str(tmp_path/"offline")])==2
    assert calls==[]
    out=tmp_path/"run"
    assert s.main(["nb3",str(plan),str(out),"--adapter",str(tmp_path/"provider")])==0
    assert calls==["split","repair"]
    with Image.open(out/"layers/composite.png") as im:
        assert im.getpixel((1,1))==(0,0,255,255)
        assert im.getpixel((6,6))==source.getpixel((6,6))


def test_qa_returns_nonzero_for_static_driver(tmp_path,monkeypatch):
    sheet=Image.new("RGB",(1600,360),"red")
    sheet.save(tmp_path/"base.png")
    def capture(cmd,check):
        target=Path(cmd[-1])
        assert check and cmd[-3:-1]==["Lock","ParamHair"]
        target.mkdir()
        sheet.save(target/"turns.png")
        write(target/"trace.json",dict(fps=60,triangles=[0,1,2],frames=[
            dict(driver=0,vertices=[0,0,10,0,0,10])]*2))
    monkeypatch.setattr(s.subprocess,"run",capture)
    assert s.main(["qa","web",str(tmp_path/"qa"),"--baseline",str(tmp_path/"base.png"),
                   "--mesh","Lock","--driver","ParamHair"])==1
    assert s.read(tmp_path/"qa/summary.json")["driver_span"]==0


def test_build_registered_map_and_strict_losses(tmp_path,monkeypatch):
    Image.new("RGBA",(10,9),"red").save(tmp_path/"ref.png")
    source=write(tmp_path/"map.json",dict(reference="ref.png",layers=[
        dict(id="body",file="ref.png")]))
    monkeypatch.setattr(s.pipeline,"discover_p2l_dir",lambda p:p)
    def export(**args):
        assert args["layout_path"].is_file()
        return dict(moc3_validation={"ok":True},vts_validation={"ok":True},
                    exports={"web":{"ok":True},"moc3":dict(ok=True,result=dict(losses=[
                        dict(object="iris",handling="approximated",note="keyform grid")]))},
                    post_rig_summary={"warnings":[]},
                    export_losses=dict(total_dropped=1,deformer_id_warnings=1,total_approximated=2))
    monkeypatch.setattr(s.pipeline,"run_p2l_pipeline",export)
    assert s.main(["build",str(source),str(tmp_path/"bad")])==2
    profile=write(tmp_path/"opts.json",dict(presets=False))
    assert s.main(["build",str(source),str(tmp_path/"output"),"--plan",str(profile)])==1
    assert s.main(["build",str(source),str(tmp_path/"rename"),"--plan",str(profile),"--allow-deformer-renames"])==0
    write(profile,dict(presets=False,strict_grids=True,compact_310=True))
    assert s.main(["build",str(source),str(tmp_path/"strict"),"--plan",str(profile),"--allow-deformer-renames"])==1
    assert s.read(tmp_path/"strict/summary.json")["grids"]["moc3"]==["iris"]
    write(source,dict(reference="ref.png",layers=[dict(id=k,file="ref.png") for k in ["body","cover"]]))
    write(profile,dict(presets=False,min_visible={"body":.1}))
    assert s.main(["build",str(source),str(tmp_path/"hidden"),"--plan",str(profile)])==1
    assert s.read(tmp_path/"hidden/summary.json")["hidden"]==["body"]


def test_single_image_runs_local_extractor_or_reuses_psd(tmp_path,monkeypatch):
    image=Image.new("RGBA",(44,50),"red")
    image.save(tmp_path/"ref.png")
    entry=tmp_path/"inference/scripts/inference_psd.py"
    entry.parent.mkdir(parents=True)
    entry.touch()
    profile=write(tmp_path/"profile.json",dict(tags={"lip":["mouth","open"]},presets=False,
        mid_x=20,closed_stroke={"source":"lip"},check_neck=False))
    calls=[]
    def separate(cmd,cwd,check):
        assert cwd==tmp_path and check and "--save_to_psd" in cmd
        calls.append(cmd)
    def recover(source,psd,dest):
        assert psd.name=="ref.psd"
        (dest/"parts").mkdir(parents=True)
        image.save(dest/"parts/eyes.png")
        return dict(canvas=dict(width=44,height=50),layers=[
            dict(id="eyes",name="irides",rect=dict(left=0,top=0),image=dict(path="parts/eyes.png")),
            dict(id="lip",name="mouth",rect=dict(left=10,top=7,width=24,height=4))])
    monkeypatch.setattr(s.subprocess,"run",separate)
    monkeypatch.setattr(s.pipeline,"build_single_image_layout",recover)
    monkeypatch.setattr(s.pipeline,"discover_p2l_dir",lambda p:p)
    monkeypatch.setattr(s.pipeline,"run_p2l_pipeline",lambda **kw:dict(
        moc3_validation={"ok":True},vts_validation={"ok":True},exports={"moc3":{"ok":True}},
        post_rig_summary={"warnings":["bad"]},export_losses=dict(
            total_dropped=0,deformer_id_warnings=0,total_approximated=0)))
    for i,extra in enumerate([["--through",str(tmp_path),"--python",sys.executable],
                              ["--psd",str(tmp_path/"ref.psd")]]):
        out=tmp_path/str(i)
        assert s.main(["build",str(tmp_path/"ref.png"),str(out),"--plan",str(profile),*extra])==1
        rows=s.read(out/"layers/layout.json")["layers"]
        assert rows[0]["tags"]==["eye","iris","right"] and rows[0]["rect"]["width"]==20
        assert rows[1]["rect"]["left"]==20 and len(rows)==6
    assert len(calls)==1


def test_exporter_startup_failure_is_a_tool_error(tmp_path,monkeypatch,capsys):
    Image.new("RGBA",(10,10),"white").save(tmp_path/"ref.png")
    source=write(tmp_path/"map.json",dict(reference="ref.png",
        layers=[dict(id="body",file="ref.png")]))
    profile=write(tmp_path/"opts.json",dict(presets=False))
    monkeypatch.setattr(s.pipeline,"discover_p2l_dir",lambda p:p)
    def fail(**kwargs):
        raise s.pipeline.MCPExitedEarly("PSD2Live exited before readiness")
    monkeypatch.setattr(s.pipeline,"run_p2l_pipeline",fail)
    assert s.main(["build",str(source),str(tmp_path/"out"),"--plan",str(profile)])==2
    assert "PSD2Live exited before readiness" in capsys.readouterr().err
    assert not (tmp_path/"out/summary.json").exists()


def test_compensate_parent_motion():
    import numpy as np
    rest=np.array([[0.,0.],[2.,0.],[1.,4.]])
    turn=rest@np.array([[0.,2.],[-2.,0.]])+10
    assert s.local_travel(np.stack([rest,turn]),[0,1,2])==pytest.approx(0)
    turn[2,0]+=6
    assert s.local_travel(np.stack([rest,turn]),[0,1,2])==pytest.approx(3)


def test_visibility_detects_occlusion(tmp_path):
    for name,color in [('base','red'),('cap','blue')]:
        Image.new('RGBA',(8,8),color).save(tmp_path/(name+'.png'))
    rows=[dict(id=k,tags=['hair'],rect=dict(left=0,top=0,width=8,height=8),
               image=dict(path=k+'.png')) for k in ['base','cap']]
    assert s.visibility(rows,tmp_path,{'base':.1})['base']==0
    rows[1]['opacity']=.5
    assert s.visibility(rows,tmp_path,{'base':.1})['base']==pytest.approx(.5,abs=.01)
    rows[1]["rect"]["left"]=9
    assert s.visibility(rows,tmp_path,{'base':.1})['base']==1


def test_provider_refuses_empty_key(tmp_path):
    with pytest.raises(ValueError,match='GEMINI'):
        s.gemini(tmp_path,{},'')


def test_sample_fit():
    samples=[[[0,0],[2,0],[1,1]],[[0,0],[2,0],[2,1]],
             [[0,0],[2,0],[1,2]],[[5,4],[5,8],[1,8]]]
    assert s.fit(s.calibrate(dict(samples=samples,steps=[.1,.1])))['delta']==pytest.approx([.05,.05])


def test_cloud_contract(tmp_path,monkeypatch):
    from types import SimpleNamespace
    image=Image.new("RGBA",(8,8),"red")
    image.putpixel((0,0),(0,0,0,0))
    image.save(tmp_path/"ref.png")
    Image.new("L",image.size,255).save(tmp_path/"mask.png")
    data=s.base64.b64encode((tmp_path/"ref.png").read_bytes()).decode()
    plan=write(tmp_path/"job.json",dict(reference="ref.png",layers=[
        dict(id="lock",description="curl",repair=dict(mask="mask.png",description="root"))]))
    calls=[]
    class Mock:
        status=200
        def __init__(self,host,timeout):
            assert host=="generativelanguage.googleapis.com"
        def request(self,method,path,body,headers):
            assert method=="POST" and headers["x-goog-api-key"]=="test"
            calls.append(json.loads(body))
        def getresponse(self):
            return self
        def read(self):
            return json.dumps(dict(steps=[dict(type="model_output",content=[dict(type="image",data=data)])]))
        def close(self):
            pass
    monkeypatch.setattr(s,"os",SimpleNamespace(environ={"GEMINI_API_KEY":"test"}))
    monkeypatch.setattr(s.http.client,"HTTPSConnection",Mock)
    def run(name):
        return s.main(["nb3",str(plan),str(tmp_path/name),"--gemini"])
    assert run("ok")==0
    assert [len(c["input"]) for c in calls]==[2,4] and not any(c["store"] for c in calls)
    Mock.status=302
    assert run("redirect")==2
    def interrupted(self):
        raise OSError()
    Mock.getresponse=interrupted
    assert run("lost")==2 and len(calls)==4


def test_empty_generated_repair_never_erases_ink(tmp_path,monkeypatch):
    from types import SimpleNamespace
    Image.new("RGBA",(8,8),"red").save(tmp_path/"ref.png")
    mask=Image.new("L",(8,8))
    mask.paste(255,(2,2,6,6))
    mask.save(tmp_path/"mask.png")
    plan=write(tmp_path/"plan.json",dict(reference="ref.png",layers=[
        dict(id="neck",file="ref.png",repair=dict(mask="mask.png",description="extend"))]))
    def empty(out,job,key):
        Image.new("RGBA",(8,8)).save(out/job["output"])
    monkeypatch.setattr(s,"os",SimpleNamespace(environ={}))
    monkeypatch.setattr(s,"gemini",empty)
    assert s.main(["nb3",str(plan),str(tmp_path/"run"),"--gemini"])==2
    assert not (tmp_path/"run/part_neck.png").exists()


@pytest.mark.parametrize("repair",[
    dict(mask="missing.png",description="root"),
    dict(mask="mask.png",description=" "),
    dict(mask="mask.png",file="missing.png"),
])
def test_bad_repair_prevents_first_paid_split(tmp_path,monkeypatch,repair):
    Image.new("RGBA",(8,8),"red").save(tmp_path/"ref.png")
    Image.new("L",(8,8),255).save(tmp_path/"mask.png")
    plan=write(tmp_path/"job.json",dict(reference="ref.png",layers=[
        dict(id="hair",description="hair"),dict(id="arm",file="ref.png",repair=repair)]))
    monkeypatch.setattr(s,"os",None)
    assert s.main(["nb3",str(plan),str(tmp_path/"run"),"--gemini"])==2
    assert not (tmp_path/"run/split.json").exists()
