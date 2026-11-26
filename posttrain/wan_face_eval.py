import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from wan_face_data import FACE_MODELS, SFACE, YUNET


class FaceEval:
    def __init__(self, root):
        weights = root / FACE_MODELS
        self.detector = cv2.FaceDetectorYN.create(str(weights/YUNET), "", (640, 480), 0.76, 0.3, 100)
        self.embedder = cv2.FaceRecognizerSF.create(str(weights/SFACE), "")

    def features(self, image):
        pixels = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        self.detector.setInputSize(image.size)
        _, found = self.detector.detect(pixels)
        records = []
        if found is not None:
            for row in found:
                x, y, w, h = row[:4]
                if min(w, h) < 24:
                    continue
                face = self.embedder.alignCrop(pixels, row)
                vector = self.embedder.feature(face).ravel().astype(np.float64)
                vector /= max(np.linalg.norm(vector), 1e-8)
                sharpness = cv2.Laplacian(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                crop = image.crop((max(0, int(x-w*.20)), max(0, int(y-h*.20)),
                                   min(image.width,int(x+w*1.20)), min(image.height,int(y+h*1.20))))
                records.append((float(x+w/2), vector, float(w), float(sharpness), crop))
        return sorted(records, key=lambda item:item[0])

    def reference(self, path):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((700, 800), Image.Resampling.LANCZOS)
        found = self.features(rgb)
        if len(found) != 1:
            raise ValueError(f"The reference needs one detectable face: {path}")
        return found[0][1]


def score_video(model, path, references):
    if len(references) not in (1, 2):
        raise ValueError("Expected one or two reference faces")
    roles = ("A", "B")[:len(references)]
    with av.open(str(path)) as container:
        fps = float(container.streams.video[0].average_rate)
        frames = [frame.to_image() for frame in container.decode(video=0)]
    if len(frames) < 2:
        raise ValueError(f"Too few frames: {path}")
    chosen = sorted({round(p*(len(frames)-1)/8) for p in range(9)})
    rows, thumbnails = [], []
    for number in chosen:
        found = model.features(frames[number])
        if len(found) != len(roles):
            rows.append({"frame": number, "faces_detected": len(found)})
            thumbnails.append([])
            continue
        values = {}
        for role, reference, other, (_, vector, width, sharpness, _) in zip(
                roles, references, references[::-1], found):
            own = float(reference @ vector)
            margin = round(own-float(other@vector),4) if len(roles) == 2 else None
            values[role] = {"cosine":round(own,4), "margin":margin,
                            "width_px":round(width,1),"sharpness":round(sharpness,1)}
        rows.append({"frame":number,"faces_detected":len(roles),**values})
        thumbnails.append([item[-1] for item in found])
    stats = {}
    for role in roles:
        later = [row[role] for row in rows[1:] if role in row]
        stats[role] = {
            "mean_cosine": round(float(np.mean([item["cosine"] for item in later])),4) if later else None,
            "worst_cosine": min((item["cosine"] for item in later),default=None),
            "worst_margin": min((item["margin"] for item in later if item["margin"] is not None),default=None),
            "last_cosine": rows[-1].get(role,{}).get("cosine"),
            "mean_sharpness": round(float(np.mean([item["sharpness"] for item in later])),2) if later else None,
        }
    small = np.stack([np.asarray(img.resize((96,54))).astype(np.float32) for img in frames])
    report = {"frames":len(frames),"fps":fps,"size":list(frames[0].size),
              "post_first_frame_face_coverage":sum("A" in row for row in rows[1:])/(len(rows)-1),
              "mean_adjacent_pixel_change":round(float(np.abs(small[1:]-small[:-1]).mean()/255),5),
              "roles":stats,"samples":rows}
    return report, thumbnails


def run(args):
    cv2.setNumThreads(2)
    model = FaceEval(args.root)
    references = [model.reference(path) for path in (args.left, args.right)]
    args.output.mkdir(parents=True, exist_ok=True)
    resolved = [item.split("=",1) for item in args.video]
    width, height = 128, 128
    sheet = Image.new("RGB",(9*width,len(resolved)*2*height),"#f4f4f4")
    draw = ImageDraw.Draw(sheet)
    records = {}
    for index,(name,input_path) in enumerate(resolved):
        result, faces = score_video(model, Path(input_path), references)
        records[name] = result
        for column, (frame, found) in enumerate(zip(result["samples"], faces)):
            for side, role in enumerate(("A","B")):
                x, y = column*width, (index*2+side)*height
                if found:
                    face = ImageOps.contain(found[side],(width-8,height-20),Image.Resampling.LANCZOS)
                    sheet.paste(face,(x+(width-face.width)//2,y))
                draw.text((x+4,y+height-17),f"{name[:17]} {role} f{frame['frame']}",fill="black")
    sheet.save(args.output/"faces.jpg",quality=94)
    (args.output/"face_metrics.json").write_text(json.dumps(records, indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({name:{key:res[key] for key in ("roles","post_first_frame_face_coverage","mean_adjacent_pixel_change")}
                      for name,res in records.items()},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root","left","right","output"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--video",action="append",required=True,metavar="NAME=PATH")
    run(parser.parse_args())
