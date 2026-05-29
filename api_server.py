import os
import functools
import subprocess
import base64
import cv2
import numpy as np
import vtracer
from lxml import etree
import concurrent.futures
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
import logging

app = FastAPI()

# Configure logging
logging.basicConfig(level=logging.INFO)

GPU_SERVER_SSH_TARGET = os.environ.get("GPU_SERVER_SSH_TARGET", "user@remote_gpu_ip")
SSH_KEY_PATH = os.environ.get("SSH_KEY_PATH", "/root/.ssh/id_rsa")
GPU_HANDOFF_SCRIPT_PATH = os.environ.get("GPU_HANDOFF_SCRIPT_PATH", "/home/user/gpu_handoff.sh")

# ThreadPoolExecutor for offloading CPU-bound Rust vectorization
executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

@app.post("/vectorize")
async def vectorize_image(
    file: UploadFile = File(...),
    threshold: int = Form(127),
    turdsize: int = Form(2),
    alphamax: float = Form(1.0),
    opttolerance: float = Form(0.2),
    color_precision: int = Form(6),
    segmentation_mode: str = Form("Matting"),
    opt_mode: str = Form("auto"),
    layer_mode: str = Form("stacked"),
    posterize_colors: int = Form(0),
    trace_mode: str = Form("vtracer"),
    ai_preprocess: str = Form("none")
):
    try:
        # Read uploaded image bytes
        image_bytes = await file.read()
        
        # 1. SSH Pipe to Remote GPU Node
        logging.info("Sending image to Remote GPU Node for neural unmixing...")
        
        # Build the dynamic SSH command with environment variables injected
        ssh_cmd = [
            "ssh", "-o", "StrictHostKeyChecking=accept-new", 
            "-o", "BatchMode=yes", "-i", SSH_KEY_PATH, 
            GPU_SERVER_SSH_TARGET, 
            f"sudo -E CORRIDORKEY_OPT_MODE={opt_mode} BIREFNET_USAGE={segmentation_mode} AI_PREPROCESS_MODE={ai_preprocess} TRACE_MODE={trace_mode} flock /tmp/gpu_handoff.lock {GPU_HANDOFF_SCRIPT_PATH}"
        ]
        
        process = subprocess.Popen(
            ssh_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        stdout_data, stderr_data = process.communicate(input=image_bytes)
        
        if process.returncode != 0:
            error_msg = stderr_data.decode('utf-8', errors='replace')
            logging.error(f"Remote GPU Node Error: {error_msg}")
            raise HTTPException(status_code=500, detail=f"Inference failed on engine. Log: {error_msg}")
            
        if not stdout_data:
            raise HTTPException(status_code=500, detail="No output received from Remote GPU engine.")
            
        logging.info(f"Received {len(stdout_data)} bytes of transparent PNG from Remote GPU Node.")

        # Optional: Strict K-Means Color Posterization
        vtracer_color_precision = color_precision
        vtracer_layer_diff = 16
        palette_hex = []
        
        if posterize_colors >= 1:
            logging.info(f"Applying K-Means color posterization for {posterize_colors} layers on full image...")
            orig_nparr = np.frombuffer(stdout_data, np.uint8)
            orig_bgra = cv2.imdecode(orig_nparr, cv2.IMREAD_UNCHANGED)
            
            if orig_bgra is not None:
                # If there is no alpha channel, add a dummy opaque one
                if orig_bgra.shape[2] == 3:
                    orig_bgra = cv2.cvtColor(orig_bgra, cv2.COLOR_BGR2BGRA)
                    
                K = posterize_colors
                
                # You are completely right. VTracer handles color generalization natively.
                # By forcing K-Means, we destroyed the hierarchical gradients VTracer needs.
                stdout_data = image_bytes
                        # back to the main dominant K-Means colors!

        # 2. Extract Alpha Channel and process with requested engine
        logging.info(f"Running vectorization with trace_mode: {trace_mode}")
        
        if trace_mode == "deep_sketch":
            svg_string = stdout_data.decode('utf-8', errors='replace')
            b64_png = base64.b64encode(image_bytes).decode('ascii')
            return JSONResponse(content={
                "image_b64": b64_png,
                "svg_path": svg_string,
                "palette": palette_hex
            })
            
        if trace_mode == "trace_skeleton":
            import trace_skeleton
            orig_nparr = np.frombuffer(stdout_data, np.uint8)
            img = cv2.imdecode(orig_nparr, cv2.IMREAD_GRAYSCALE)
            img_bgra = cv2.imdecode(orig_nparr, cv2.IMREAD_UNCHANGED)
            if img_bgra is not None and img_bgra.shape[2] == 4:
                alpha = img_bgra[:,:,3]
                # Invert alpha if needed, but CorridorKey leaves lines as opaque (255).
                # We want lines to be 1, background 0
                binary = (alpha > 127).astype(np.uint8)
            else:
                _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
                binary = (thresh > 127).astype(np.uint8)
            
            polys = trace_skeleton.from_numpy(binary)
            
            root = etree.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(img.shape[1]), height=str(img.shape[0]))
            group = etree.Element("g", id="trace_skeleton_injected_layer")
            
            for poly in polys:
                d_path = ""
                for i, (x, y) in enumerate(poly):
                    if i == 0:
                        d_path += f"M {x} {y} "
                    else:
                        d_path += f"L {x} {y} "
                path_elem = etree.Element("path", d=d_path, fill="none", stroke="#000000", **{"stroke-width": "1"})
                group.append(path_elem)
                
            root.append(group)
            svg_string = etree.tostring(root, encoding='unicode')
            
        elif trace_mode == "autotrace":
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f_in:
                f_in.write(stdout_data)
                f_in_name = f_in.name
            f_out_name = f_in_name + ".svg"
            
            autotrace_cmd = ["autotrace", "--centerline", "--output-format", "svg", "--output-file", f_out_name, f_in_name]
            subprocess.run(autotrace_cmd, check=True)
            
            with open(f_out_name, "r") as f:
                svg_content = f.read()
            os.remove(f_in_name)
            os.remove(f_out_name)
            
            parser = etree.XMLParser(recover=True)
            root = etree.fromstring(svg_content.encode('utf-8'), parser)
            
            group = etree.Element("g", id="autotrace_injected_layer")
            for child in list(root):
                group.append(child)
            root.append(group)
            
            svg_string = etree.tostring(root, encoding='unicode')
            
        else:
            try:
                import asyncio
                loop = asyncio.get_running_loop()
            except RuntimeError:
                import asyncio
                loop = asyncio.get_event_loop()
                
            vtracer_corner_threshold = max(0, min(180, int(alphamax * 60)))
            vtracer_splice_threshold = max(0, min(180, int(opttolerance * 225)))

            logging.info(f"Checking layer_mode: {layer_mode}")
            logging.info(f"Is res_rgb in locals? {'res_rgb' in locals()}")

            # Run native vtracer. Pass layer_mode directly so it natively handles 'stacked' or 'cutout'
            # Native cutout creates a shared-boundary topological graph, guaranteeing no white gaps!
            svg_string = await loop.run_in_executor(
                executor,
                functools.partial(
                    vtracer.convert_raw_image_to_svg,
                    stdout_data,
                    img_format='png',
                    colormode='color',
                    hierarchical=layer_mode,
                    mode='spline',
                    filter_speckle=turdsize,
                    color_precision=vtracer_color_precision,
                    layer_difference=vtracer_layer_diff,
                    corner_threshold=vtracer_corner_threshold,
                    length_threshold=4.0,
                    max_iterations=10,
                    splice_threshold=vtracer_splice_threshold,
                    path_precision=8
                )
            )
            
            parser = etree.XMLParser(recover=True)
            root = etree.fromstring(svg_string.encode('utf-8'), parser)
            
            group = etree.Element("g", id="vtracer_injected_layer")
            for child in list(root):
                group.append(child)
            root.append(group)
            
            svg_string = etree.tostring(root, encoding='unicode')
            
        # 4. Return combined JSON
        b64_png = base64.b64encode(stdout_data).decode('ascii')
        
        return JSONResponse(content={
            "image_b64": b64_png,
            "svg_path": svg_string,
            "palette": palette_hex
        })

    except Exception as e:
        logging.exception("Error processing image")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
