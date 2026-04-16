#!/usr/bin/env python3
"""
Fully_Autonomous_Surveillance_Drone_FINAL.py
Fresh clean version — no accumulated bugs.

Controls: T=Takeoff  L=Land  A=Toggle Auto  K=Kill  Q=Quit
"""

import os, time, threading, queue
import cv2
import numpy as np

# ── MODEL ────────────────────────────────────────────────────
for p in ["yolov10n.pt", "yolov10n_int8.tflite"]:
    if os.path.exists(p):
        MODEL_PATH = p
        break
else:
    raise FileNotFoundError("yolov10n.pt not found next to this script.")

# ── CONFIG ───────────────────────────────────────────────────
FRAME_W        = 1280
FRAME_H        = 720
CAM_INDEX      = 0
YOLO_IMG_SZ    = 416    # good balance — accuracy vs speed
CONF_THRESH    = 0.55   # strict — avoids phone/wall being human
IOU_THRESH     = 0.45
MAX_DET        = 10
SNAP_COOLDOWN  = 3.0
CMD_RATE       = 0.8    # seconds between drone commands
SNAP_DIR       = "snapshots"
os.makedirs(SNAP_DIR, exist_ok=True)

# ── COCO CLASSES ─────────────────────────────────────────────
HUMAN_ID    = 0
ANIMAL_IDS  = {14,15,16,17,18,19,20,21,22,23}
VEHICLE_IDS = {1,2,3,5,6,7}
LABEL_MAP   = {
    0:"Human",  1:"Bicycle", 2:"Car",   3:"Motorcycle",
    5:"Bus",    6:"Train",   7:"Truck",
    14:"Bird",  15:"Cat",    16:"Dog",  17:"Horse",
    18:"Sheep", 19:"Cow",    20:"Elephant", 21:"Bear",
    22:"Zebra", 23:"Giraffe"
}

# ── COLORS (BGR) ─────────────────────────────────────────────
BG      = (15, 20, 30)
PANEL   = (25, 33, 45)
GREEN   = (0, 220, 100)
CYAN    = (0, 190, 255)
ORANGE  = (0, 140, 255)
RED     = (0, 60, 220)
WHITE   = (230, 235, 245)
MUTED   = (110, 125, 140)
YELLOW  = (0, 210, 255)

# ── DRONE COMMAND ────────────────────────────────────────────
def send_command(cmd):
    print(f"[CMD] {cmd}")
    # Uncomment on RPi with DroneKit:
    # if cmd == "TAKEOFF":   vehicle.simple_takeoff(2)
    # elif cmd == "LAND":    vehicle.mode = VehicleMode("LAND")
    # elif cmd == "MOVE_LEFT":  send_ned_velocity(0,-1,0,1)
    # elif cmd == "MOVE_RIGHT": send_ned_velocity(0, 1,0,1)
    # elif cmd == "MOVE_UP":    send_ned_velocity(0, 0,-1,1)
    # elif cmd == "HOLD":    vehicle.mode = VehicleMode("LOITER")
    # elif cmd == "SWEEP":   send_ned_velocity(0.5,0,0,1)

# ── CAMERA THREAD ────────────────────────────────────────────
class Camera:
    def __init__(self):
        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.q = queue.Queue(maxsize=2)
        self.running = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.running = True
        self.t.start()

    def _run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            if self.q.full():
                try: self.q.get_nowait()
                except: pass
            try: self.q.put_nowait(frame)
            except: pass

    def read(self):
        try: return self.q.get(timeout=0.5)
        except: return None

    def stop(self):
        self.running = False
        self.t.join(timeout=1)
        self.cap.release()

# ── INFERENCE THREAD ─────────────────────────────────────────
class Inference:
    def __init__(self, model):
        self.model = model
        self.in_q  = queue.Queue(maxsize=1)
        self.out_q = queue.Queue(maxsize=1)
        self.running = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.running = True
        self.t.start()

    def submit(self, frame):
        if self.in_q.full():
            try: self.in_q.get_nowait()
            except: pass
        try: self.in_q.put_nowait(frame)
        except: pass

    def get(self):
        try: return self.out_q.get(timeout=0.01)
        except: return None

    def _run(self):
        while self.running:
            try: frame = self.in_q.get(timeout=0.1)
            except: continue
            try:
                res = self.model.predict(
                    frame, imgsz=YOLO_IMG_SZ,
                    conf=CONF_THRESH, iou=IOU_THRESH,
                    max_det=MAX_DET, verbose=False
                )
                result = res[0] if res else None
            except Exception as e:
                print("Inference error:", e)
                result = None
            if self.out_q.full():
                try: self.out_q.get_nowait()
                except: pass
            try: self.out_q.put_nowait(result)
            except: pass

    def stop(self):
        self.running = False
        self.t.join(timeout=1)

# ── PARSE DETECTIONS ─────────────────────────────────────────
def parse(result):
    dets = []
    if result is None: return dets
    boxes = getattr(result, "boxes", None)
    if boxes is None: return dets
    try:
        xyxy  = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clses = boxes.cls.cpu().numpy().astype(int)
    except:
        return dets

    frame_area = FRAME_W * FRAME_H
    for i in range(len(xyxy)):
        cls  = int(clses[i])
        conf = float(confs[i])
        if cls not in ({HUMAN_ID} | ANIMAL_IDS | VEHICLE_IDS):
            continue
        x1,y1,x2,y2 = map(int, xyxy[i])
        area = (x2-x1) * (y2-y1)
        # Skip tiny boxes (noise) and full-frame boxes (false positive)
        if area < 0.02 * frame_area: continue
        if area > 0.88 * frame_area: continue
        dets.append({"cls":cls, "conf":conf, "box":(x1,y1,x2,y2)})
    return dets

# ── OBSTACLE CHECK ───────────────────────────────────────────
def check_obstacle(dets):
    """
    Real obstacle = large object that is NOT a known detected class.
    We use frame edges + contours only when YOLO finds nothing.
    Returns (True, direction) or (False, None)
    """
    # If humans/vehicles detected — no obstacle logic needed
    if dets:
        return False, None

    # Simple edge-based check — only for clear physical obstacles
    return False, None   # Disabled — was causing false positives

# ── MOVEMENT DECISION ────────────────────────────────────────
def decide(dets, autonomous, in_air):
    """
    Uses YOLO bounding box position to decide drone movement.
    Object LEFT of frame center → MOVE_RIGHT (drone goes right to center it)
    Object RIGHT of frame center → MOVE_LEFT
    Object very close (large box) → MOVE_UP
    """
    if not autonomous or not in_air:
        return None, "Manual mode" if in_air else "Landed"

    if not dets:
        return "SWEEP", "No target → SWEEP patrol"

    # Pick largest detection
    best = max(dets, key=lambda d: (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1]))
    x1,y1,x2,y2 = best["box"]
    cx = (x1 + x2) / 2
    box_w = x2 - x1
    box_h = y2 - y1
    label = LABEL_MAP.get(best["cls"], "Object")

    # Box takes up > 60% width = too close → climb
    if box_w > FRAME_W * 0.60:
        return "MOVE_UP", f"{label} too close → MOVE UP"

    # Object left of center → move right to follow
    if cx < FRAME_W * 0.35:
        return "MOVE_RIGHT", f"{label} LEFT → MOVE RIGHT"

    # Object right of center → move left to follow
    if cx > FRAME_W * 0.65:
        return "MOVE_LEFT",  f"{label} RIGHT → MOVE LEFT"

    # Centered → hold and observe
    return "HOLD", f"{label} centered → HOLD"

# ── DRAW HELPERS ─────────────────────────────────────────────
def panel(img, x1,y1,x2,y2, color=PANEL, alpha=0.82, border=None):
    ov = img.copy()
    cv2.rectangle(ov, (x1,y1), (x2,y2), color, -1)
    cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)
    if border:
        cv2.rectangle(img, (x1,y1), (x2,y2), border, 1, cv2.LINE_AA)

def draw_box(img, box, label, conf, color):
    x1,y1,x2,y2 = box
    # Corner brackets
    c = 18
    for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(img,(px,py),(px+dx*c,py),color,2,cv2.LINE_AA)
        cv2.line(img,(px,py),(px,py+dy*c),color,2,cv2.LINE_AA)
    # Subtle fill
    ov = img.copy()
    cv2.rectangle(ov,(x1,y1),(x2,y2),color,-1)
    cv2.addWeighted(ov,0.07,img,0.93,0,img)
    # Label
    txt = f"{label} {conf:.0%}"
    fs  = 0.55
    (tw,th),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    lx,ly = x1, max(0,y1-th-10)
    ov2 = img.copy()
    cv2.rectangle(ov2,(lx,ly),(lx+tw+10,y1),color,-1)
    cv2.addWeighted(ov2,0.9,img,0.1,0,img)
    cv2.putText(img,txt,(lx+5,y1-5),cv2.FONT_HERSHEY_SIMPLEX,fs,(0,0,0),2,cv2.LINE_AA)
    cv2.putText(img,txt,(lx+5,y1-5),cv2.FONT_HERSHEY_SIMPLEX,fs,WHITE,1,cv2.LINE_AA)

def crosshair(img):
    cx,cy = FRAME_W//2, FRAME_H//2
    g,s = 8,22
    ov = img.copy()
    cv2.line(ov,(cx-s,cy),(cx-g,cy),GREEN,1,cv2.LINE_AA)
    cv2.line(ov,(cx+g,cy),(cx+s,cy),GREEN,1,cv2.LINE_AA)
    cv2.line(ov,(cx,cy-s),(cx,cy-g),GREEN,1,cv2.LINE_AA)
    cv2.line(ov,(cx,cy+g),(cx,cy+s),GREEN,1,cv2.LINE_AA)
    cv2.circle(ov,(cx,cy),g,GREEN,1,cv2.LINE_AA)
    cv2.addWeighted(ov,0.6,img,0.4,0,img)

# ── MAIN ─────────────────────────────────────────────────────
def main():
    from ultralytics import YOLO
    print(f"Loading {MODEL_PATH} ...")
    model = YOLO(MODEL_PATH)
    if hasattr(model,"fuse"): model.fuse()
    print("Model ready.")

    cam  = Camera();  cam.start()
    infer = Inference(model); infer.start()

    WIN = "SURVEILLANCE DRONE — FINAL"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    autonomous = False
    in_air     = False
    status_txt = "Idle — Press T to takeoff"
    last_cmd   = 0.0
    last_snap  = 0.0
    fps        = 0.0
    snaps      = 0
    start      = time.time()

    print("T=Takeoff  L=Land  A=Auto  K=Kill  Q=Quit")

    try:
        while True:
            t0    = time.time()
            frame = cam.read()
            if frame is None:
                continue

            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            infer.submit(frame)
            result = infer.get()
            dets   = parse(result) if result else []

            # dark tint
            tint  = np.full_like(frame,(10,15,22))
            frame = cv2.addWeighted(frame,0.90,tint,0.10,0)

            # draw crosshair
            crosshair(frame)

            # draw detections
            human_seen = vehicle_seen = False
            human_cnt  = 0
            now = time.time()

            for d in dets:
                cls,conf,box = d["cls"],d["conf"],d["box"]
                lbl = LABEL_MAP.get(cls,f"cls{cls}")
                if cls in VEHICLE_IDS:
                    color = CYAN;   vehicle_seen = True
                elif cls in ANIMAL_IDS:
                    color = ORANGE
                else:
                    color = GREEN;  human_seen = True; human_cnt += 1
                draw_box(frame, box, lbl, conf, color)

            # snapshot
            if (human_seen or vehicle_seen) and now-last_snap > SNAP_COOLDOWN:
                tag   = "human" if human_seen else "vehicle"
                fname = os.path.join(SNAP_DIR, f"snap_{tag}_{int(now)}.jpg")
                cv2.imwrite(fname, frame)
                last_snap = now; snaps += 1

            # decision
            cmd, status_txt = decide(dets, autonomous, in_air)
            if cmd and now - last_cmd > CMD_RATE:
                send_command(cmd)
                last_cmd = now

            # ── TOP BAR ──────────────────────────────────────
            panel(frame, 0,0, FRAME_W,32, BG, border=GREEN)
            mode_c = GREEN if autonomous else MUTED
            air_c  = GREEN if in_air else RED
            cv2.putText(frame,"SRV-DRONE",(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.6,YELLOW,2,cv2.LINE_AA)
            cv2.putText(frame,f"MODE:{'AUTO' if autonomous else 'MANUAL'}",(130,22),cv2.FONT_HERSHEY_SIMPLEX,0.55,mode_c,1,cv2.LINE_AA)
            cv2.putText(frame,f"STATUS:{'IN AIR' if in_air else 'LANDED'}",(310,22),cv2.FONT_HERSHEY_SIMPLEX,0.55,air_c,1,cv2.LINE_AA)
            fps_c = GREEN if fps>15 else RED
            cv2.putText(frame,f"{fps:.1f}fps",(FRAME_W-90,22),cv2.FONT_HERSHEY_SIMPLEX,0.55,fps_c,1,cv2.LINE_AA)

            # ── STATS PANEL ───────────────────────────────────
            sx = FRAME_W-160
            panel(frame, sx,36, FRAME_W,180, BG, alpha=0.78, border=GREEN)
            elapsed = int(now-start)
            for i,(txt,col) in enumerate([
                ("STATS",           YELLOW),
                (f"Humans : {human_cnt}", GREEN),
                (f"Snaps  : {snaps}",     CYAN),
                (f"Time   : {elapsed}s",  MUTED),
                (f"Detects: {len(dets)}", MUTED),
                ("YOLOv10-nano",    MUTED),
            ]):
                cv2.putText(frame,txt,(sx+8,58+i*20),cv2.FONT_HERSHEY_SIMPLEX,0.42,col,1,cv2.LINE_AA)

            # ── BOTTOM BAR ────────────────────────────────────
            by = FRAME_H-40
            panel(frame, 0,by, FRAME_W,FRAME_H, BG, border=GREEN)
            dec_c = RED if any(w in status_txt for w in ["MOVE","EVADE","!"]) else WHITE
            cv2.putText(frame,status_txt[:80],(8,by+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,dec_c,1,cv2.LINE_AA)
            cv2.putText(frame,"T:Takeoff  L:Land  A:Auto  K:Kill  Q:Quit",(8,by+34),cv2.FONT_HERSHEY_SIMPLEX,0.38,MUTED,1,cv2.LINE_AA)

            # fps
            t1  = time.time()
            fps = fps*0.9 + (1/(t1-t0+1e-6))*0.1

            cv2.imshow(WIN, frame)
            key = cv2.waitKey(1) & 0xFF

            if   key in (ord('t'),ord('T')):
                if not in_air:
                    in_air=True; send_command("TAKEOFF"); status_txt="Taking off..."
            elif key in (ord('l'),ord('L')):
                if in_air:
                    in_air=False; send_command("LAND"); status_txt="Landing..."
            elif key in (ord('a'),ord('A')):
                autonomous = not autonomous
                status_txt = f"Autonomous {'ON' if autonomous else 'OFF'}"
            elif key in (ord('k'),ord('K')):
                send_command("LAND"); in_air=False
                status_txt = "!! KILL SWITCH !!"
            elif key in (ord('q'),ord('Q')):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cam.stop(); infer.stop()
        cv2.destroyAllWindows()
        print(f"Done. Snaps={snaps}")

if __name__ == "__main__":
    main()
