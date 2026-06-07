import cv2
from ultralytics import YOLO
import easyocr
import pandas as pd
from collections import defaultdict, deque

# ================= LOAD MODEL =================
vehicle_model = YOLO("yolov8n.pt")
plate_model = YOLO("license_plate_best.pt")
reader = easyocr.Reader(['en'])

# ================= CONFIG =================
LINE_Y = 400
counted_ids = set()
data = []

# stabilisasi OCR
plate_history = defaultdict(lambda: deque(maxlen=5))

# ================= VIDEO =================
cap = cv2.VideoCapture("vehicle_video.mp4")

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = vehicle_model.track(frame, persist=True, imgsz=1280, conf=0.3)

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, classes):
            x1, y1, x2, y2 = map(int, box)
            center_y = (y1 + y2) // 2

            if int(cls) in [2, 7]:  # car & truck

                # gambar kendaraan
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

                vehicle_crop = frame[y1:y2, x1:x2]

                # ================= DETEKSI PLAT =================
                plate_results = plate_model(vehicle_crop, verbose=False)

                plate_text = ""

                for pr in plate_results:
                    for pb in pr.boxes:
                        px1, py1, px2, py2 = map(int, pb.xyxy[0].tolist())

                        plate_crop = vehicle_crop[py1:py2, px1:px2]

                        if plate_crop.size == 0:
                            continue

                        # 🔥 perbesar biar OCR lebih jelas
                        plate_crop = cv2.resize(plate_crop, None, fx=2, fy=2)

                        # OCR
                        text = reader.readtext(
                            plate_crop,
                            detail=0,
                            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                        )

                        if text:
                            plate_text = text[0]

                            # simpan history
                            plate_history[track_id].append(plate_text)

                            # ambil yang paling sering muncul
                            plate_text = max(
                                set(plate_history[track_id]),
                                key=plate_history[track_id].count
                            )

                        # gambar box plat
                        cv2.rectangle(vehicle_crop, (px1,py1), (px2,py2), (0,0,255), 2)

                # ================= COUNTING =================
                if center_y > LINE_Y and track_id not in counted_ids:
                    counted_ids.add(track_id)

                    final_plate = plate_text if plate_text else "UNKNOWN"

                    print(f"Detected: {final_plate}")

                    data.append({
                        "plat": final_plate,
                        "jenis": "car" if int(cls)==2 else "truck"
                    })

                # tampilkan teks di kendaraan
                if plate_text:
                    cv2.putText(frame, plate_text, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # garis counting
    cv2.line(frame, (0, LINE_Y), (frame.shape[1], LINE_Y), (0,255,0), 2)

    # ================= LIVE PREVIEW =================
    preview = cv2.resize(frame, (1280, 720))
    cv2.imshow("Vehicle & Plate Detection", preview)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

# ================= SAVE =================
df = pd.DataFrame(data)
df.to_csv("hasil_kendaraan.csv", index=False)

print("Selesai! Data tersimpan.")