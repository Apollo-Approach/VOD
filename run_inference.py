import os
import sys
import tempfile
import cv2
import numpy as np
import torch
import logging
import onnxruntime as ort
from huggingface_hub import hf_hub_download
import torchvision.transforms as transforms
from PIL import Image

# Redirect all stdout to stderr to prevent corrupting the piped PNG data
# Keep a reference to the actual stdout buffer to write the final image
original_stdout_buffer = sys.stdout.buffer
sys.stdout = sys.stderr

logging.basicConfig(stream=sys.stderr, level=logging.INFO)

from CorridorKeyModule.backend import create_engine

# Map usages to ONNX repos
ONNX_MODELS = {
    "Portrait": "onnx-community/BiRefNet-portrait-ONNX",
    "General": "onnx-community/BiRefNet-DIS5K-ONNX",
    "Matting": "onnx-community/BiRefNet-ONNX",
}

def load_onnx_session(usage: str) -> ort.InferenceSession:
    repo_id = ONNX_MODELS.get(usage, ONNX_MODELS["Matting"])
    model_path = hf_hub_download(repo_id=repo_id, filename="onnx/model.onnx")
    
    # Configure strict memory usage to prevent LLM OOM as outlined in deep research
    providers = [
        ("CUDAExecutionProvider", {
            "device_id": 0,
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": True,
        }),
        "CPUExecutionProvider",
    ]
    
    sess_opt = ort.SessionOptions()
    return ort.InferenceSession(model_path, sess_options=sess_opt, providers=providers)

def preprocess_image(img_rgb: np.ndarray) -> np.ndarray:
    # BiRefNet standard pre-processing (1024x1024)
    pil_img = Image.fromarray(img_rgb)
    w, h = pil_img.size
    pil_img = pil_img.resize((1024, 1024), Image.BILINEAR)
    
    tensor = transforms.ToTensor()(pil_img)
    tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(tensor)
    return tensor.unsqueeze(0).numpy()

def run_onnx_birefnet(session: ort.InferenceSession, img_rgb: np.ndarray) -> np.ndarray:
    orig_h, orig_w = img_rgb.shape[:2]
    
    # Preprocess
    input_tensor = preprocess_image(img_rgb)
    
    # Run Inference
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    result = session.run([output_name], {input_name: input_tensor})[0]
    
    # Postprocess (squeeze, sigmoid, resize)
    pred = 1.0 / (1.0 + np.exp(-result[0, 0])) # Sigmoid
    
    # Resize back
    pred_uint8 = (pred * 255.0).astype(np.uint8)
    mask = cv2.resize(pred_uint8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return mask

def main():
    # 1. Read input image from stdin
    input_bytes = sys.stdin.buffer.read()
    if not input_bytes:
        raise ValueError("No input image received on stdin.")

    # Convert to cv2 image
    nparr = np.frombuffer(input_bytes, np.uint8)
    src_img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if src_img_bgr is None:
        raise ValueError("Failed to decode input image.")

    src_img_rgb = cv2.cvtColor(src_img_bgr, cv2.COLOR_BGR2RGB)

    # 2. Generate Alpha Hint using ONNX
    device = "cuda"
    usage = os.environ.get("BIREFNET_USAGE", "Matting")
    logging.info(f"Using device: {device}, BiRefNet ONNX usage: {usage}")
    
    if usage == "Multi-Pass":
        usages_to_run = ["Portrait", "General", "Matting"]
    else:
        usages_to_run = [usage]
        
    combined_hint = None
    
    for u in usages_to_run:
        logging.info(f"Running ONNX BiRefNet pass: {u}")
        session = load_onnx_session(u)
        
        hint_img = run_onnx_birefnet(session, src_img_rgb)
        
        if combined_hint is None:
            combined_hint = hint_img
        else:
            combined_hint = np.maximum(combined_hint, hint_img)
            
        del session
        torch.cuda.empty_cache()

    hint_img = combined_hint

    # 3. Normalize tensors
    src_tensor = src_img_rgb.astype(np.float32) / 255.0
    hint_tensor = hint_img.astype(np.float32) / 255.0

    # 4. Neural Inference Execution
    backend_type = os.environ.get("CORRIDORKEY_BACKEND", "auto")
    engine = create_engine(backend=backend_type, device=device)

    with torch.inference_mode():
        out_dict = engine.process_frame(src_tensor, hint_tensor)
        output_alpha = out_dict['alpha']
        output_fg = out_dict['fg']

    # 5. Output Reconstruction
    out_alpha_8bit = np.clip(output_alpha * 255.0, 0, 255).astype(np.uint8)
    out_fg_8bit = np.clip(output_fg * 255.0, 0, 255).astype(np.uint8)

    out_fg_bgr = cv2.cvtColor(out_fg_8bit, cv2.COLOR_RGB2BGR)

    final_bgra = cv2.merge((
        out_fg_bgr[:, :, 0],
        out_fg_bgr[:, :, 1],
        out_fg_bgr[:, :, 2],
        out_alpha_8bit
    ))

    # 6. Encode to PNG and write to stdout
    success, encoded_img = cv2.imencode('.png', final_bgra)
    if not success:
        raise RuntimeError("Failed to encode final BGRA image to PNG.")

    original_stdout_buffer.write(encoded_img.tobytes())
    logging.info("Inference complete. Bytes written to stdout.")

if __name__ == "__main__":
    main()
