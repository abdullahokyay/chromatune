import sys
import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
sonuc = model(sys.argv[1], verbose=False)[0]
for kutu in sonuc.boxes:
    print(sonuc.names[int(kutu.cls)], round(float(kutu.conf), 2))
print("toplam nesne:", len(sonuc.boxes))
cv2.imwrite("data/nesne_cikti.jpg", sonuc.plot())