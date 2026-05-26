import os
import onnx
import onnxruntime as ort
import time
import cv2
import numpy as np
import psutil

from torch.profiler import (profile,ProfilerActivity,record_function)

def preprocess_image(image):

    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    image = cv2.resize(image,(512, 512))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image,axis=0)
    return image.astype(np.float32)

def color_mask(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3),dtype=np.uint8)
    for cls_id, color in colors.items():
        color_mask[mask == cls_id] = color
    return color_mask

model_path = r"model_99_adam_0_1.onnx"
image_folder = r"c:\Users\BTI-002005\Downloads\CitySpace_dataset\leftImg8bit_trainvaltest\leftImg8bit\test\mainz"
colors = {
    1: [0, 0, 255],
    2: [0, 255, 0],
    3: [255, 0, 0]
}
onnx_model = onnx.load(model_path)
total_params = 0
for tensor in onnx_model.graph.initializer:
    total_params += np.prod(tensor.dims)

print(f"\nTotal Parameters : {total_params:,}")
options = ort.SessionOptions()

session = ort.InferenceSession(model_path,sess_options=options)
input_name = session.get_inputs()[0].name

image_files = [f for f in os.listdir(image_folder)
    if f.lower().endswith(
        (".jpg", ".jpeg", ".png"))]

total_time = 0
for image_name in image_files:

    image_path = os.path.join(image_folder,image_name)
    image = cv2.imread(image_path)

    if image is None:
        continue

    orig = image.copy()
    input_tensor = preprocess_image(image)
    process = psutil.Process()
    cpu_before = psutil.cpu_percent(interval=None)
    mem_before = process.memory_info().rss / (1024 ** 2)

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True
    ) as prof:

        with record_function("onnx_inference"):
            start = time.time()
            outputs = session.run(
                None,
                {input_name: input_tensor})
            end = time.time()

    cpu_after = psutil.cpu_percent(interval=None)
    mem_after = process.memory_info().rss / (1024 ** 2)
    inf_time = (end - start) * 1000
    total_time += inf_time
    fps = 1000 / inf_time

    print(f"\nImage : {image_name}")
    print(f"Inference Time : {inf_time:.2f} ms")
    print(f"FPS : {fps:.2f}")
    print(f"CPU Usage : {cpu_after:.2f}%")
    print(f"Memory Usage : {mem_after - mem_before:.2f} MB")

    print(prof.key_averages().table(sort_by="cpu_time_total",row_limit=10))
    output = outputs[0]
    mask = np.argmax(output,axis=1)[0].astype(np.uint8)

    mask = cv2.resize(mask,(orig.shape[1], orig.shape[0]),interpolation=cv2.INTER_NEAREST)
    cmask = color_mask(mask)
    overlay = orig.copy()
    mask_obj = mask > 0

    blended = cv2.addWeighted(orig,0.6,cmask,0.4,0)
    overlay[mask_obj] = blended[mask_obj]
    overlay = cv2.resize(overlay,(960, 740))

    cv2.imshow("ONNX Overlay",overlay)
    key = cv2.waitKey(0)

    if key == 27:
        break

cv2.destroyAllWindows()

if len(image_files) > 0:
    avg_time = total_time / len(image_files)
    print(f"\nAverage Inference Time : {avg_time:.2f} ms")
    print(f"Average FPS : {1000 / avg_time:.2f}")