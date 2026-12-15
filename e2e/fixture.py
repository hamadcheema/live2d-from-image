"""Create deterministic geometric input for exercising the standalone CLI."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def make_fixture(folder):
    folder.mkdir(parents=True, exist_ok=False)
    ref = Image.new("RGBA", (768, 1024))
    ink = "#35274d"
    rows = []

    def shape(name, tags, bounds, fill, *, rectangle=False, width=5):
        layer = Image.new("RGBA", ref.size)
        draw = ImageDraw.Draw(layer)
        if rectangle:
            draw.rounded_rectangle(bounds, radius=24, fill=fill, outline=ink, width=width)
        else:
            draw.ellipse(bounds, fill=fill, outline=ink, width=width)
        layer.save(folder / (name+".png"))
        ref.alpha_composite(layer)
        rows.append(dict(id=name, file=name+".png", tags=tags.split()))

    shape("back","hair back",(136,88,632,730),"#796ba5")
    shape("neck","neck",(322,470,446,708),"#f2bca5",rectangle=True)
    shape("torso","top",(170,599,598,971),"#75c9cc",rectangle=True)
    shape("face","face",(159,115,609,567),"#ffe6cc")
    for side,x in [("right",284),("left",484)]:
        shape("white_"+side,"eye white "+side,(x-61,286,x+61,394),"white")
        shape("iris_"+side,"eye iris "+side,(x-39,290,x+39,391),"#168679")
        shape("lash_"+side,"eye lash "+side,(x-65,278,x+64,299),ink)
        shape("brow_"+side,"brow "+side,(x-55,240,x+48,252),ink,width=1)
    shape("nose","nose",(379,409,389,417),ink,width=1)
    shape("mouth","mouth open",(343,454,425,504),"#f58b88")
    shape("fringe","hair front",(152,76,616,217),"#9689cc")
    ref.save(folder/"front.png")
    # Synthesize a cut-off neck and its missing region for recovery tests.
    partial = Image.new("RGBA",ref.size)
    ImageDraw.Draw(partial).rectangle((322,540,446,635),fill="#f2bca5",outline=ink,width=5)
    partial.save(folder/"partial.png")
    mask = Image.new("L",ref.size)
    ImageDraw.Draw(mask).rectangle((310,450,460,559),fill=255)
    mask.save(folder/"mask.png")
    job = dict(reference="front.png",layers=[dict(id="neck",file="partial.png",
        repair=dict(mask="mask.png",description="Extend this neck straight up under the chin to y=46% of canvas height. Match its existing outline. No head or clothing."))])
    (folder/"repair.json").write_text(json.dumps(job,indent=2))
    (folder/"parts.json").write_text(json.dumps(dict(name="probe",reference="front.png",layers=rows),indent=2))


if __name__ == "__main__":
    make_fixture(Path(sys.argv[1]))
