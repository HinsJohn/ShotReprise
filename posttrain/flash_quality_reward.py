import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

from flash_video_reward import FlashVideoReward, INSTRUCTIONS, labeled_faces, numbered_jpeg, score_judgment


WEIGHTS = {
    "face_score": .25, "action_score": .20, "scene_score": .12,
    "temporal_score": .15, "color_score": .08, "body_score": .15, "detail_score": .05,
}
QUALITY = ("scene", "temporal", "color", "body", "detail")
QUALITY_RUBRIC = (
    "Judge five additional dimensions of video quality. scene: opening transition, persistent scene geometry, "
    "wardrobe, props, composition, and background under intended camera motion. temporal: unwanted global "
    "shake, abrupt motion reversals, texture flicker, stop-start timing; purposeful motion is allowed. color: "
    "coherent exposure, skin tone, and white balance; score persistent hue shifts, and charge rapid luminance "
    "flicker primarily under temporal. body: anatomically plausible limbs, no intersections, duplication, apparent "
    "hand/prop fusion, or missing body parts; distinguish valid occlusion and contact. detail: readable faces, "
    "hands and edges when relatively still; allow natural motion blur. Give scores from 0 to 1, with 1 clearly "
    "good, 0.5 noticeable recurring defects, 0 severe or pervasive defects, with interpolated values. "
    "Pay attention to the worst short window. Frame indices below are zero-based decoded frame numbers. "
    "Use only the eight Sample-numbered panels for the original face/action schema. The extra dense strips "
    "and crops are additional evidence, with frame indices for the quality schema. "
    "Report the existing frames and action objects plus this JSON field with all five keys: "
    '"quality":{"scene":{"score":0.8,"frames":[0,5]},"temporal":{"score":0.6,"frames":[21,22]},'
    '"color":{"score":0.9,"frames":[0,20]},"body":{"score":0.5,"frames":[20,21],"severe":false},'
    '"detail":{"score":0.7,"frames":[5,20]}}. '
    "For body.severe, only set true when you can cite at least two frames showing clear fused or extra limbs, "
    "or clear interpenetration. Also include a boolean action_missing when the requested motion clearly has "
    "not occurred, and false when evidence is uncertain or when the user requested a static pose. "
    "For temporal, read the consecutive background shift vectors before assigning the score. Sustained "
    "movement in one direction can be intentional. A sequence of large left/right alternating background "
    "shifts in back-to-back frames is strong evidence of shake, even when each frame looks sharp. "
    "If it repeatedly reverses by several pixels at the 192 px analysis scale and is not requested, "
    "temporal must be 0.45 or lower. Use the provided dense frame numbers to cite that finding. "
    "Small or low-confidence estimates alone do not justify a penalty."
)


def panel(image, title, size, crops=None):
    frame = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    height = frame.height + 18 + (crops.height if crops else 0)
    canvas = Image.new("RGB", (max(size[0], crops.width if crops else 0), height), "#242424")
    ImageDraw.Draw(canvas).text((5, 3), title, fill="white")
    canvas.paste(frame, (0, 18))
    if crops:
        canvas.paste(crops, (0, frame.height+18))
    return canvas


def motion_cues(frames):
    images = np.stack([np.asarray(f.resize((192,112)),dtype=np.uint8) for f in frames])
    lab = np.stack([cv2.cvtColor(f,cv2.COLOR_RGB2LAB) for f in images])
    gray = lab[:,:,:,0].astype(np.float32)
    shifts = []
    reliable = []
    for a,b in zip(gray[:-1],gray[1:]):
        # The top strip often contains stationary background, while bodies occupy the center.
        dxdy,confidence = cv2.phaseCorrelate(a[:40],b[:40])
        ok=confidence>=.25 and np.isfinite(dxdy).all() and max(abs(v) for v in dxdy)<16
        reliable.append(bool(ok))
        shifts.append(dxdy if ok else (0.,0.))
    jitter = np.linalg.norm(np.diff(shifts,axis=0),axis=1)
    luma = np.median(lab[:,:40,:,0],axis=(1,2))
    flicker = np.abs(np.diff(luma,n=2))
    motion = np.mean(np.abs(np.diff(gray,axis=0)),axis=(1,2))
    peak = int(np.argmax(jitter))
    zoom_start=max(0,min(peak-2,len(frames)-8))
    starts = [0, zoom_start,int(np.argmax(flicker))-2,int(np.argmax(motion))-2]
    windows = []
    for start in starts:
        start=max(0,min(start,len(frames)-8))
        if not any(abs(start - previous)<4 for previous in windows):
            windows.append(start)
    return [list(range(s,s+8)) for s in windows], {
        "large_shift_changes_px_at_192px":round(float(np.quantile(jitter,.9)),2),
        "luma_changes_at_8bit":round(float(np.quantile(flicker,.9)),2),
        "median_adjacent_luma_difference":round(float(np.median(motion)),2),
        "consecutive_background_vectors_at_192px": [
            {"frames":[i,i+1],"dx":round(float(shifts[i][0]),2),"dy":round(float(shifts[i][1]),2),
             "reliable":reliable[i]} for i in range(zoom_start,zoom_start+7)
        ],
    }


def dense_panel(frames, numbers):
    sheet = Image.new("RGB",(4*288,2*184),"#242424")
    for i,n in enumerate(numbers):
        sheet.paste(panel(frames[n],f"Frame {n}",(288,165)),((i%4)*288,(i//4)*184))
    return sheet


def contact_panel(frames, middle):
    first,last=max(0,middle-2),min(len(frames)-1,middle+2)
    a,b=(np.asarray(frames[i].resize((208,120)),np.float32) for i in (first,last))
    delta=np.abs(a-b).mean(2)
    # Prefer central motion so that the close-up usually covers limbs or nearby props.
    delta[:18]=0
    delta[:, :30]=0
    delta[:, -30:]=0
    delta=cv2.blur(delta,(21,21))
    y,x=np.unravel_index(np.argmax(delta),delta.shape)
    w,h=frames[0].size
    cx,cy=x*w//208,y*h//120
    box=(max(0,cx-160),max(0,cy-112),min(w,cx+160),min(h,cy+112))
    sheet=Image.new("RGB",(3*320,244),"#242424")
    for i,n in enumerate((first,middle,last)):
        sheet.paste(panel(frames[n].crop(box),f"Motion-region crop | frame {n}",(320,225)),(i*320,0))
    return sheet,(first,middle,last)


def score_quality(fields, roles, sparse, valid_frames):
    result=score_judgment(fields,roles,list(range(1,len(sparse)+1)))
    items=fields.get("quality")
    if not isinstance(items,dict):
        raise ValueError("Missing Flash quality judgments")
    for kind in QUALITY:
        item=items.get(kind)
        score=item.get("score") if isinstance(item,dict) else None
        indexes=item.get("frames") if isinstance(item,dict) else None
        if (type(score) not in (int,float) or not 0<=score<=1 or not isinstance(indexes,list)
                or not indexes or any(type(i) is not int or i not in valid_frames for i in indexes)):
            raise ValueError(f"Invalid score or frame evidence for {kind}")
        result[f"{kind}_score"]=float(score)
    body=items["body"]
    severe=body.get("severe") is True and len(set(body["frames"]))>=2 and result["body_score"]<=.5
    value=sum(weight*result[k] for k,weight in WEIGHTS.items())
    value -= .20*severe + .15*result["swap_rate"]
    if fields.get("action_missing") is True and result["action_score"]==0:
        value=min(value,.55)
    result["severe_body"]=int(severe)
    result["reward"]=float(np.clip(value,0,1))
    return result


class FlashQualityReward(FlashVideoReward):
    def score_full_video(self, image, frames, box):
        self.raw_judgment=None
        if all(ImageChops.difference(frames[0],frame).getbbox() is None for frame in frames[1:]):
            return {**{key:0. for key in WEIGHTS},"reward":0.,"face_coverage":0.,"swap_rate":0.,"severe_body":0.}
        sparse=[int(i) for i in np.linspace(4,len(frames)-1,8,dtype=int)]
        windows,cues=motion_cues(frames)
        images=[self.reference]
        for i,n in enumerate(sparse,1):
            crops=self.face_crops(frames[n])
            chips=labeled_faces(crops,[f"Face {j}" for j in range(1,len(crops)+1)])
            images.append(numbered_jpeg(panel(frames[n],f"Sample {i} | frame {n}",(640,400),chips)))
        for numbers in windows:
            images.append(numbered_jpeg(dense_panel(frames,numbers)))
        closeup,close_frames=contact_panel(frames,windows[-1][len(windows[-1])//2])
        images.append(numbered_jpeg(closeup))
        valid={0,*sparse,*close_frames,*(n for w in windows for n in w)}
        evidence={"requested_action":self.condition["prompt"],"roles":self.roles,
                  "ordered_samples":list(range(1,len(sparse)+1)), "sparse_frame_numbers":sparse,
                  "dense_windows":windows,"motion_region_frames":close_frames,"local_cues":cues}
        for attempt in range(3):
            try:
                fields=self.brain.judge(INSTRUCTIONS+" "+QUALITY_RUBRIC,evidence,images=images)
                result=score_quality(fields,self.roles,sparse,valid)
                self.raw_judgment={**fields,"local_cues":cues,"dense_windows":windows}
                return result
            except ValueError:
                if attempt==2:
                    raise
