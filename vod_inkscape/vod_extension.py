#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import urllib.parse
import urllib.request
import base64
import binascii
import json
import re
import inkex
import threading
import tkinter as tk
from tkinter import ttk
import time

class VectorsOnDemandExtension(inkex.EffectExtension):
    def add_arguments(self, pars):
        pars.add_argument("--threshold", type=int, default=127)
        pars.add_argument("--turdsize", type=int, default=2)
        pars.add_argument("--alphamax", type=float, default=1.0)
        pars.add_argument("--opttolerance", type=float, default=0.2)
        pars.add_argument("--color_precision", type=int, default=6)
        pars.add_argument("--fillcolor", type=str, default="4278190335")
        pars.add_argument("--posterize_colors", type=int, default=0)
        pars.add_argument("--segmentation_mode", type=str, default="Matting")
        pars.add_argument("--opt_mode", type=str, default="auto")
        pars.add_argument("--layer_mode", type=str, default="stacked")
        pars.add_argument("--trace_mode", type=str, default="vtracer")
        pars.add_argument("--ai_preprocess", type=str, default="none")

    def effect(self):
        # 1. Retrieve the currently selected <image> node(s)
        image_nodes = self.svg.selection.filter_nonzero(inkex.elements.Image)

        api_url = "http://YOUR_SERVER_IP:6050/vectorize"
        
        for node in image_nodes:
            raw_bytes = b""
            
            xlink = node.get("xlink:href")
            if not xlink:
                inkex.errormsg(f"Warning: Node {node.get_id()} lacks an xlink:href attribute.")
                continue

            is_embedded = xlink.startswith("data:")

            if is_embedded:
                try:
                    header, base64_payload = xlink.split(",", 1)
                    raw_bytes = base64.b64decode(base64_payload)
                except Exception as e:
                    inkex.errormsg(f"Error decoding base64: {e}")
                    continue
            else:
                url = urllib.parse.urlparse(xlink)
                href = urllib.request.url2pathname(url.path)
                
                cwd = None
                if isinstance(self.options.input_file, str):
                    cwd = os.path.dirname(self.options.input_file)
                
                file_path = inkex.base.InkscapeExtension.absolute_href(href or "", cwd=cwd)

                if not os.path.isfile(file_path):
                    file_path = node.get("sodipodi:absref", file_path)
                
                if os.path.isfile(file_path):
                    try:
                        with open(file_path, "rb") as f:
                            raw_bytes = f.read()
                    except IOError as io_error:
                        inkex.errormsg(f"IO Error reading file {file_path}: {io_error}")
                        continue
                else:
                    inkex.errormsg(f"Cannot resolve path for {node.get_id()}: {file_path}")
                    continue

            # Send bytes and parameters to the API using multipart/form-data
            boundary = "----VODBoundary"
            
            # Helper to append form fields
            def add_field(name, value):
                return (b"--" + boundary.encode('ascii') + b"\r\n"
                        b'Content-Disposition: form-data; name="' + name.encode('ascii') + b'"\r\n\r\n'
                        + str(value).encode('utf-8') + b"\r\n")

            body = b""
            body += add_field("threshold", self.options.threshold)
            body += add_field("turdsize", self.options.turdsize)
            body += add_field("alphamax", self.options.alphamax)
            body += add_field("opttolerance", self.options.opttolerance)
            body += add_field("color_precision", self.options.color_precision)
            body += add_field("segmentation_mode", self.options.segmentation_mode)
            body += add_field("opt_mode", self.options.opt_mode)
            body += add_field("layer_mode", self.options.layer_mode)
            body += add_field("trace_mode", self.options.trace_mode)
            body += add_field("ai_preprocess", self.options.ai_preprocess)
            body += add_field("posterize_colors", self.options.posterize_colors)

            body += b"--" + boundary.encode('ascii') + b"\r\n"
            body += b'Content-Disposition: form-data; name="file"; filename="image.png"\r\n'
            body += b"Content-Type: application/octet-stream\r\n\r\n"
            body += raw_bytes + b"\r\n"
            body += b"--" + boundary.encode('ascii') + b"--\r\n"

            req = urllib.request.Request(api_url, data=body)
            req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')

            response_data = []
            error_data = []

            def api_call():
                try:
                    with urllib.request.urlopen(req, timeout=600) as response:
                        resp_data = response.read().decode('utf-8')
                        response_data.append(resp_data)
                except Exception as e:
                    error_data.append(str(e))

            root = tk.Tk()
            root.title("VOD Engine")
            root.geometry("400x120")
            root.attributes('-topmost', True)
            root.eval('tk::PlaceWindow . center')

            label = ttk.Label(root, text="Preparing to launch vectorization...", justify="center")
            label.pack(pady=15)

            progress = ttk.Progressbar(root, mode='indeterminate')
            progress.pack(fill=tk.X, padx=20, pady=5)
            progress.start(15)

            thread = threading.Thread(target=api_call)
            thread.start()
            start_time = time.time()

            def check_thread():
                if thread.is_alive():
                    elapsed = time.time() - start_time
                    if elapsed < 4:
                        txt = "Uploading image and authenticating to Llamabox..."
                    elif elapsed < 12:
                        txt = "Freeing GPU VRAM and halting active language models..."
                    elif elapsed < 25:
                        txt = "Neural UDF Prediction (Analyzing complex junctions)..."
                    elif elapsed < 40:
                        txt = "Neural Dual Contouring (Extracting paths)..."
                    elif elapsed < 60:
                        txt = "Topology Refinement & Bezier Curve Fitting..."
                    else:
                        txt = "Finalizing Vector Graphic...\n(This may take an extra minute for massive images)"
                    
                    label.config(text=txt)
                    root.after(100, check_thread)
                else:
                    root.destroy()

            root.after(100, check_thread)
            root.mainloop()

            if error_data:
                inkex.errormsg(f"API Request Failed for {node.get_id()}: {error_data[0]}")
                continue

            if not response_data:
                inkex.errormsg(f"API Request Failed for {node.get_id()}: No data returned")
                continue

            resp_data = response_data[0]

            try:
                resp_json = json.loads(resp_data)
                returned_b64 = resp_json.get("image_b64")
                svg_path_str = resp_json.get("svg_path")
                palette = resp_json.get("palette", [])
            except Exception as e:
                inkex.errormsg(f"Failed to parse JSON response: {e}")
                continue
                
            if not returned_b64:
                inkex.errormsg("Missing image data in API response.")
                continue

            vtracer_svg = None
            if svg_path_str:
                try:
                    from lxml import etree
                    parser = etree.XMLParser(recover=True)
                    vtracer_svg = etree.fromstring(svg_path_str.encode('utf-8'), parser=parser)
                except Exception as e:
                    inkex.errormsg(f"Failed to parse vtracer SVG: {e}")
                    continue

            parent = node.getparent()
            if parent is None:
                continue

            # Create a Group to hold the result
            group = inkex.elements.Group()
            group_id = self.svg.get_unique_id("vod_group")
            group.set("id", group_id)

            # Preserve transformations on the group
            transform = node.get("transform")
            if transform is not None:
                group.set("transform", transform)

            if svg_path_str:
                # 2. VTracer True Color Vector Paths
                vector_group = inkex.elements.Group()
                vector_group.set("id", self.svg.get_unique_id("vod_vectors"))
                vector_group.set("inkscape:label", "VOD Vector Graphic")
                
                img_x = node.get('x', '0')
                img_y = node.get('y', '0')
                if img_x != '0' or img_y != '0':
                    vector_group.set("transform", f"translate({img_x}, {img_y})")

                # Extract all paths from the vtracer SVG output
                paths = vtracer_svg.xpath('//svg:path', namespaces={'svg': 'http://www.w3.org/2000/svg'})
                if not paths:
                    paths = vtracer_svg.xpath('//path')
                    
                if palette and self.options.trace_mode == "vtracer":
                    color_groups = {}
                    
                    def hex_to_rgb(hex_color):
                        hex_color = hex_color.lstrip('#')
                        if len(hex_color) == 6:
                            return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
                        return (0, 0, 0)
                    
                    def closest_palette_color(hex_color, palette_list):
                        if not palette_list:
                            return hex_color
                        if hex_color == "NONE": return "none"
                        target_rgb = hex_to_rgb(hex_color)
                        min_dist = float('inf')
                        best_match = hex_color
                        for p_hex in palette_list:
                            p_rgb = hex_to_rgb(p_hex)
                            dist = sum((a - b) ** 2 for a, b in zip(target_rgb, p_rgb))
                            if dist < min_dist:
                                min_dist = dist
                                best_match = p_hex
                        return best_match
                    
                    for p in paths:
                        raw_fill = p.get('fill', '#000000').upper()
                        fill_color = closest_palette_color(raw_fill, palette)
                        
                        if fill_color not in color_groups:
                            cg = inkex.elements.Group()
                            clean_color = fill_color.replace('#', '')
                            cg.set("id", self.svg.get_unique_id(f"vod_color_{clean_color}"))
                            cg.set("inkscape:label", f"Color {fill_color}")
                            color_groups[fill_color] = cg
                            vector_group.append(cg)
                            
                        new_path = inkex.elements.PathElement()
                        new_path.set("id", self.svg.get_unique_id("vod_path"))
                        for k, v in p.attrib.items():
                            if k == "fill":
                                new_path.set(k, fill_color)
                            elif k != "id":
                                new_path.set(k, v)
                        color_groups[fill_color].append(new_path)
                else:
                    # If no palette was returned (Posterize=0, Mode 1), or we are using a Centerline tracer (Deep Sketch, AutoTrace)
                    # We MUST NOT group by color and MUST NOT force 'fill'. We must preserve native strokes!
                    for p in paths:
                        new_path = inkex.elements.PathElement()
                        new_path.set("id", self.svg.get_unique_id("vod_path"))
                        
                        # Apply all original attributes (d, stroke, stroke-width, etc)
                        for k, v in p.attrib.items():
                            if k != "id":
                                new_path.set(k, v)
                                
                        # Force stroke and fill="none" for centerline modes if missing!
                        if self.options.trace_mode in ["deep_sketch", "autotrace", "trace_skeleton"]:
                            new_path.set("fill", "none")
                            if not new_path.get("stroke"):
                                new_path.set("stroke", "#000000")
                            if not new_path.get("stroke-width"):
                                new_path.set("stroke-width", "1")
                                
                        vector_group.append(new_path)
                
                group.append(vector_group)
            else:
                # 1. New Image Node (transparent background)
                new_image = inkex.elements.Image()
                new_id = self.svg.get_unique_id("vod_image")
                new_image.set("id", new_id)
                for attr in ['x', 'y', 'width', 'height']:
                    val = node.get(attr)
                    if val is not None:
                        new_image.set(attr, val)
                new_image.set("xlink:href", f"data:image/png;base64,{returned_b64}")
                group.append(new_image)

            node.addnext(group)
            parent.remove(node)

if __name__ == '__main__':
    VectorsOnDemandExtension().run()
