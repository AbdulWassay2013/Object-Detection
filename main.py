import os,io,time,random,requests
from PIL import Image,ImageDraw
from config import HF_API_KEY
import mimetypes

API = "https://router.huggingface.co/hf-inference/models/facebook/detr-resnet-101"

path = input("Image Path: ")
if not os.path.isfile(path):
    print("File not found.")
    exit()
img_bytes = open(path,"rb").read()
dets = []
mime = mimetypes.guess_type(path)[0]
for _ in range(5):
    r = requests.post(API,headers = {"Authorization":f"Bearer {HF_API_KEY}","Content-Type":mime},
            data = img_bytes)
    if r.status_code == 200:
        dets = r.json()
        break
    elif r.status_code == 500:
        print("Model loading...")
    else:
        print("Error: ",r.text)
        exit()
if not dets:
    print("No Detection Found")
    exit()
img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
draw = ImageDraw.Draw(img)
counts = {}
for d in dets:
    if d["score"] < 0.5:
        continue
    box = d["box"]
    x1,y1,x2,y2 = box["xmin"],box["ymin"],box["xmax"],box["ymax"]
    color = tuple(random.randint(0,255)for _ in range(3))
    draw.rectangle([x1,y1,x2,y2],outline=color,width=3)
    draw.text((x1,y1-15),d["label"],fill=color)
    counts[d["label"]] = counts.get(d["label"],0)+1
out = "output.jpg"
img.save(out)
print("Output saved to ",out)
for k,b in counts.items():
    print(k,":",b)