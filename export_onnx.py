import onnx
import torch
import torchvision
from torchvision.models.detection import retinanet_resnet50_fpn_v2


pt_model = r"c:\Users\BTI-002005\Documents\Object_detection_task\pytorch-retinanet\training_080526_ADAM_lr_1e-6\coco_retinanet_35.pt"
onnx_model_path = r"c:\Users\BTI-002005\Documents\Object_detection_task\pytorch-retinanet\training_080526_ADAM_lr_1e-6\coco_retinanet_35.onnx"

Num_classes = 4
device = "cpu"

model = retinanet_resnet50_fpn_v2(weights = None, num_classes = Num_classes)
checkpoint = torch.load(pt_model, map_location=torch.device('cpu'), weights_only = True)
model.load_state_dict(checkpoint["model"])
model.to(device)
model.eval()
 
dummy_input = torch.randn(1,3,512,512 , dtype = torch.float32)

torch.onnx.export(
    model,  
    dummy_input,
    onnx_model_path,
    export_params = True,
    input_names = ["input"],
    output_names = ["output"]
)

print("Exported to onnx successfully")

