import os
import torch
import cv2
import numpy as np
import time

from torchvision.models.segmentation import fcn_resnet50
from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function
)

MODEL_PATH = "model_49_sgd_0_02.pth"
IMAGE_FOLDER = r"c:\Users\BTI-002005\Downloads\CitySpace_dataset\leftImg8bit_trainvaltest\leftImg8bit\test\munich"
DEVICE = "cpu"
NUM_CLASSES = 4

COLORS = {
    1: [0, 0, 255],
    2: [0, 255, 0],
    3: [255, 0, 0],
}

model = fcn_resnet50(weights=None,num_classes=NUM_CLASSES)
checkpoint = torch.load(MODEL_PATH,map_location=DEVICE,weights_only=False)
model.load_state_dict(checkpoint["model"])
model.to(DEVICE)
model.eval()

num_params = sum(
    p.numel() for p in model.parameters()
)

print(f"\nTotal Parameters : {num_params:,}")

def preprocess(image):
    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    image = np.transpose(image, (2, 0, 1))
    tensor = torch.tensor(image,dtype=torch.float32).unsqueeze(0)
    return tensor

def create_color_mask(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3),dtype=np.uint8)
    for cls_id, color in COLORS.items():
        color_mask[mask == cls_id] = color
    return color_mask

image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith(
        (".jpg", ".png", ".jpeg")
    )
]

print(f"\nTotal Images Found : {len(image_files)}")

for image_name in image_files:

    image_path = os.path.join(IMAGE_FOLDER,image_name)
    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not read : {image_name}")
        continue

    orig = image.copy()
    input_tensor = preprocess(image).to(DEVICE)
    start = time.time()

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True
    ) as prof:

        with torch.no_grad():
            with record_function("model_inference"):
                output = model(input_tensor)["out"]
                pred = torch.argmax(output,dim=1)

    end = time.time()
    inf_time = (end - start) * 1000
    fps = 1000 / inf_time

    
    print(f"Image : {image_name}")
    print(f"Inference Time : {inf_time:.2f} ms")
    print(f"FPS : {fps:.2f}")

    print(prof.key_averages().table(sort_by="cpu_time_total",row_limit=10))
    mask = pred.squeeze(0).cpu().numpy()
    color_mask = create_color_mask(mask)
    overlay = orig.copy()
    object_pixels = mask > 0
    blended = cv2.addWeighted(orig,0.6,color_mask,0.4,0)
    overlay[object_pixels] = blended[object_pixels]
    overlay = cv2.resize(overlay,(960, 740))

    cv2.imshow("Segmentation Overlay",overlay)
    key = cv2.waitKey(0)
    if key == 27:
        break
cv2.destroyAllWindows()