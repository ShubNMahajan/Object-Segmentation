import os
import json
import cv2
import numpy as np
import onnxruntime as ort

ONNX_MODEL = "model_99_adam_0_1.onnx"
IMAGE_FOLDER = r"c:\Users\BTI-002005\Documents\Object_segmentation\test_munster\images"
JSON_PATH = r"c:\Users\BTI-002005\Documents\Object_segmentation\test_munster\labels_coco.json"
NUM_CLASSES = 4
CLASS_NAMES = {
    0: "background",
    1: "car",
    2: "person",
    3: "traffic sign"}
CLASS_MAPPING = {
    "car": 1,
    "person": 2,
    "traffic sign": 3
}

session = ort.InferenceSession(
    ONNX_MODEL,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

def preprocess(image):

    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    image = cv2.resize(image,(512,512))
    image = image.astype(np.float32) / 255.0
    #print(image)
    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )
    #print("Mean of the image : ", image)

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    image = (image - mean) / std

    image = np.transpose(image,(2, 0, 1))

    image = np.expand_dims(image,axis=0)

    return image.astype(np.float32)

with open(JSON_PATH, "r") as f:

    data = json.load(f)

image_annotations = {}

for ann in data["annotations"]:

    image_id = ann["image_id"]

    if image_id not in image_annotations:

        image_annotations[image_id] = []

    image_annotations[image_id].append(ann)

image_info = {}

for img in data["images"]:

    image_info[img["id"]] = img

categories = {}

for cat in data["categories"]:

    categories[cat["id"]] = cat["name"]

intersection = np.zeros(NUM_CLASSES)

union = np.zeros(NUM_CLASSES)

correct_pixels = np.zeros(NUM_CLASSES)

total_pixels = np.zeros(NUM_CLASSES)

for image_id in image_annotations:

    info = image_info[image_id]

    image_name = info["file_name"]

    width = info["width"]

    height = info["height"]

    image_path = os.path.join(
        IMAGE_FOLDER,
        image_name
    )

    image = cv2.imread(image_path)

    if image is None:

        print(f"Could not read {image_name}")

        continue

    gt_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    anns = image_annotations[image_id]

    for ann in anns:

        category_name = categories[
            ann["category_id"]
        ]

        if category_name not in CLASS_MAPPING:

            continue

        cls_id = CLASS_MAPPING[
            category_name
        ]

        segmentation = ann["segmentation"]

        for polygon in segmentation:

            points = np.array(
                polygon,
                dtype=np.int32
            ).reshape((-1, 2))

            cv2.fillPoly(
                gt_mask,
                [points],
                cls_id
            )

    input_tensor = preprocess(image)

    outputs = session.run(
        None,
        {input_name: input_tensor}
    )

    output = outputs[0]

    pred_mask = np.argmax(
        output,
        axis=1
    ).squeeze(0)

    if pred_mask.shape != gt_mask.shape:

        pred_mask = cv2.resize(
            pred_mask.astype(np.uint8),
            (
                gt_mask.shape[1],
                gt_mask.shape[0]
            ),
            interpolation=cv2.INTER_NEAREST
        )

    for cls in range(NUM_CLASSES):

        pred_cls = (pred_mask == cls)

        gt_cls = (gt_mask == cls)

        inter = np.logical_and(
            pred_cls,
            gt_cls
        ).sum()

        uni = np.logical_or(
            pred_cls,
            gt_cls
        ).sum()

        correct = np.logical_and(
            pred_cls == gt_cls,
            gt_cls
        ).sum()

        total = gt_cls.sum()

        intersection[cls] += inter

        union[cls] += uni

        correct_pixels[cls] += correct

        total_pixels[cls] += total

ious = intersection / (union + 1e-10)

pixel_acc = correct_pixels / (total_pixels + 1e-10)

print("\nRESULTS\n")

for cls in range(NUM_CLASSES):
    print(f"Class : {CLASS_NAMES[cls]}")
    print(f"IoU : {ious[cls]:.4f}")
    print(f"Pixel Accuracy : {pixel_acc[cls]:.4f}")
mean_iou = np.mean(ious[1:])
print(f"Mean IoU : {mean_iou:.4f}")