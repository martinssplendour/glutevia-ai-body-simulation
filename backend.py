import os
import random
import io
import base64
import re
import time
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import traceback
import trimesh
from PIL import Image
from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader
from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from openai import OpenAI
from diffusers import StableDiffusionPipeline
from diffusers.utils import load_image
import moviepy as mp
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.editor import clips_array
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from google.genai import types

# -------------------------------
# Load environment variables & Initialize Clients
# -------------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
openai = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# -------------------------------
# Config & Paths
# -------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256
UPLOAD_FOLDER = "./Uploads"
MODEL_3D_DIR = "./3d_models"
MODEL_VIDEO_DIR = "./videos"
CHECKPOINT_PATH = os.path.join("./checkpoints", "3best_pix2pix.pth")
MASK_DIR = "./mask"
TEMP_IMAGE_DIR = "./temp_images"

# Create necessary directories
for dir_path in [UPLOAD_FOLDER, "./static", MASK_DIR, MODEL_3D_DIR, MODEL_VIDEO_DIR, TEMP_IMAGE_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# -------------------------------
# Load mask files at startup
# -------------------------------
mask_files = [f for f in os.listdir(MASK_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
if not mask_files:
    default_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    Image.fromarray(default_mask).save(os.path.join(MASK_DIR, "default_mask.png"))
    mask_files = ["default_mask.png"]
    print(f"✅ Created default mask in {MASK_DIR}")
else:
    print(f"✅ Mask directory {MASK_DIR} initialized with {len(mask_files)} masks.")

# -------------------------------
# Initialize Stable Diffusion for Texture Generation
# -------------------------------
texture_pipe = None
try:
    texture_pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        use_auth_token=os.getenv("HUGGINGFACE_TOKEN") or "your_actual_huggingface_token_here"
    ).to(DEVICE)
    print("✅ Stable Diffusion loaded for texture generation")
except Exception as e:
    print(f"❌ Failed to load Stable Diffusion: {str(e)}")

# -------------------------------
# Model Definitions
# -------------------------------
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super(AttentionBlock, self).__init__()
        self.query_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, C, H, W = x.size()
        proj_query = self.query_conv(x).view(batch_size, -1, H * W).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, H * W)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(batch_size, -1, H * W)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, H, W)
        out = self.gamma * out + x
        return out

class UNetDown(nn.Module):
    def __init__(self, in_size, out_size, normalize=True, dropout=0.0):
        super(UNetDown, self).__init__()
        layers = [nn.Conv2d(in_size, out_size, 4, 2, 1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_size))
        layers.append(nn.LeakyReLU(0.2))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class UNetUp(nn.Module):
    def __init__(self, in_size, out_size, dropout=0.0):
        super(UNetUp, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_size, out_size, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_size),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip_input):
        x = self.model(x)
        x = torch.cat((x, skip_input), 1)
        return x

class GeneratorUNet(nn.Module):
    def __init__(self, input_channels=6, output_channels=3):
        super(GeneratorUNet, self).__init__()
        self.down1 = UNetDown(input_channels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512, dropout=0.5)
        self.down5 = UNetDown(512, 512, dropout=0.5)
        self.down6 = UNetDown(512, 512, dropout=0.5)
        self.down7 = UNetDown(512, 512, dropout=0.5)
        self.down8 = UNetDown(512, 512, normalize=False, dropout=0.5)

        self.att1 = AttentionBlock(512)
        self.att2 = AttentionBlock(512)
        self.att3 = AttentionBlock(512)

        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 512, dropout=0.5)
        self.up4 = UNetUp(1024, 512, dropout=0.5)
        self.up5 = UNetUp(1024, 256)
        self.up6 = UNetUp(512, 128)
        self.up7 = UNetUp(256, 64)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, output_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)
        d5 = self.att1(d5)
        d6 = self.att2(d6)
        d7 = self.att3(d7)
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        return self.final(u7)

# -------------------------------
# Load Generator
# -------------------------------
generator = GeneratorUNet(input_channels=6).to(DEVICE)
MODEL_AVAILABLE = False
if os.path.exists(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.eval()
    MODEL_AVAILABLE = True
    print(f"✅ Loaded model checkpoint from {CHECKPOINT_PATH}")
else:
    generator.eval()
    print(
        "Model checkpoint is not included in this public repository. "
        f"Place a compatible checkpoint at {CHECKPOINT_PATH} to enable real inference."
    )

# -------------------------------
# Transform and Dataset
# -------------------------------
transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

class SingleImageDataset(Dataset):
    def __init__(self, image, mask, transform=None):
        self.image = image
        self.mask = mask
        self.transform = transform

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        image = self.image.convert("RGB")
        mask = self.mask.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        mask = T.ToTensor()(mask)
        mask = (mask > 0.5).float()
        if self.transform:
            image = self.transform(image)
        return {"A": image, "mask": mask}

# -------------------------------
# Image Deformation Function
# -------------------------------
def adjust_body_shape(image_np, waist_strength=0, buttocks_strength=0):
    h, w, c = image_np.shape
    adjusted_image_np = np.copy(image_np)
    pixels_per_cm = h / 5.0
    waist_y_start_pixel = 0
    waist_y_end_pixel = int(1.5 * pixels_per_cm)
    legs_y_start_pixel = int(h - (1.0 * pixels_per_cm))
    buttocks_y_start_pixel = waist_y_end_pixel
    buttocks_y_end_pixel = legs_y_start_pixel
    center_x = w / 2.0
    yy, xx = np.indices((h, w), dtype=np.float32)

    if waist_strength != 0:
        for y in range(max(0, waist_y_start_pixel), min(h, waist_y_end_pixel)):
            relative_y = (y - waist_y_start_pixel) / (waist_y_end_pixel - waist_y_start_pixel)
            fade_factor = np.sin(relative_y * np.pi)
            current_strength = waist_strength * fade_factor / 100.0
            displacement_x = (xx[y, :] - center_x) * current_strength
            xx[y, :] = xx[y, :] - displacement_x

    if buttocks_strength != 0:
        for y in range(max(0, buttocks_y_start_pixel), min(h, buttocks_y_end_pixel)):
            relative_y = (y - buttocks_y_start_pixel) / (buttocks_y_end_pixel - buttocks_y_start_pixel)
            fade_factor = np.sin(relative_y * np.pi)
            current_strength = buttocks_strength * fade_factor / 100.0
            displacement_x = (xx[y, :] - center_x) * current_strength
            xx[y, :] = xx[y, :] - displacement_x

    for i in range(c):
        adjusted_image_np[:, :, i] = map_coordinates(image_np[:, :, i], [yy, xx], order=1, mode='reflect')

    return adjusted_image_np.astype(np.uint8)

# -------------------------------
# 3D Model Generation with TripoSR (Placeholder logic)
# -------------------------------
def generate_3d_model(image_np, model_name):
    try:
        # Placeholder for TripoSR/other 3D generation logic
        image = Image.fromarray(image_np).convert("RGB")
        mesh = trimesh.creation.box(dimensions=(1, 1, 1))

        if texture_pipe:
            texture_prompt = "lifelike human skin texture, smooth, natural lighting, detailed"
            texture_image = texture_pipe(
                texture_prompt,
                num_inference_steps=50,
                guidance_scale=7.5
            ).images[0]
            texture_path = os.path.join(MODEL_3D_DIR, f"{model_name}_texture.png")
            texture_image.save(texture_path)
            mesh.visual = trimesh.visual.TextureVisuals(
                uv=np.random.rand(len(mesh.vertices), 2),
                image=texture_image
            )
        
        glb_path = os.path.join(MODEL_3D_DIR, f"{model_name}.glb")
        mesh.export(glb_path, file_type="glb")
        print(f"✅ Generated 3D model: {glb_path}")
        return glb_path
    except Exception as e:
        print(f"❌ Error generating 3D model: {str(e)}")
        return None

# -------------------------------
# Prediction function
# -------------------------------
def predict_image(input_image, waist=0, buttocks=0, mask_image=None, mask_filename=None):
    try:
        if not MODEL_AVAILABLE:
            raise RuntimeError(
                "Model checkpoint is not available. This public repository excludes private .pth files; "
                "add a compatible checkpoint under checkpoints/ to run inference."
            )

        # Load mask
        if mask_image:
            mask = Image.open(mask_image).convert("L")
        elif mask_filename:
            mask_path = os.path.join(MASK_DIR, mask_filename)
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert("L")
            else:
                print(f"⚠️ Mask file {mask_path} not found, using default mask.")
                mask = Image.fromarray(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8))
        elif mask_files:
            mask_path = random.choice([os.path.join(MASK_DIR, f) for f in mask_files])
            mask = Image.open(mask_path).convert("L")
        else:
            mask = Image.fromarray(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8))

        dataset = SingleImageDataset(input_image, mask, transform=transform)
        loader = DataLoader(dataset, batch_size=1)

        with torch.no_grad():
            for batch in loader:
                A = batch["A"].to(DEVICE)
                mask = batch["mask"].to(DEVICE)
                input_with_mask = torch.cat([A, mask.repeat(1, 3, 1, 1)], dim=1)
                fake_B = generator(input_with_mask)

                # Denormalize and convert to numpy
                fake_B_denorm = (fake_B + 1) / 2
                A_denorm = (A + 1) / 2
                A_np = (A_denorm.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                fake_B_np = (fake_B_denorm.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

                # Apply body shape deformation
                adjusted_B_np = adjust_body_shape(fake_B_np, waist_strength=waist, buttocks_strength=buttocks)

                # Calculate metrics (optional)
                ssim_score, psnr_score, mse_score, l1_loss = 0.0, 0.0, 0.0, 0.0
                try:
                    from skimage.metrics import structural_similarity as ssim
                    from skimage.metrics import peak_signal_noise_ratio as psnr
                    ssim_score = ssim(A_np / 255.0, adjusted_B_np / 255.0, channel_axis=2, data_range=1.0)
                    psnr_score = psnr(A_np / 255.0, adjusted_B_np / 255.0, data_range=1.0)
                    mse_score = np.mean((A_np / 255.0 - adjusted_B_np / 255.0) ** 2)
                    l1_loss = nn.L1Loss()(fake_B, A).cpu().item()
                except ImportError:
                    print("⚠️ skimage not installed, skipping SSIM and PSNR metrics.")

                # Save temporary images
                session_id = random.randint(1000, 9999)
                pre_image_path = os.path.join(TEMP_IMAGE_DIR, f"pre_{session_id}.png")
                post_image_path = os.path.join(TEMP_IMAGE_DIR, f"post_{session_id}.png")
                Image.fromarray(A_np).save(pre_image_path)
                Image.fromarray(adjusted_B_np).save(post_image_path)

                return A_np, adjusted_B_np, {
                    "ssim": float(ssim_score),
                    "psnr": float(psnr_score),
                    "mse": float(mse_score),
                    "l1_loss": float(l1_loss),
                    "pre_image_path": pre_image_path,
                    "post_image_path": post_image_path,
                    "session_id": session_id
                }
    except Exception as e:
        print(f"❌ Error in predict_image: {str(e)}")
        raise

# -------------------------------
# Flask app initialization
# -------------------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
CORS(app)

# -------------------------------
# API Routes
# -------------------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/masks", methods=["GET"])
def get_masks():
    return jsonify({"masks": mask_files})

@app.route("/mask/<filename>")
def serve_mask(filename):
    return send_from_directory(MASK_DIR, filename)

@app.route("/3d/<filename>")
def serve_3d(filename):
    safe_name = secure_filename(filename)
    mimetype = 'model/gltf-binary' if safe_name.lower().endswith('.glb') else None
    try:
        return send_from_directory(
            directory=MODEL_3D_DIR,
            path=safe_name,
            mimetype=mimetype,
            as_attachment=False
        )
    except FileNotFoundError:
        return jsonify({"error": f"3D model file not found: {safe_name}"}), 404

@app.route("/videos/<filename>")
def serve_video(filename):
    safe_name = secure_filename(filename)
    mimetype = 'video/mp4'
    try:
        return send_from_directory(
            directory=MODEL_VIDEO_DIR,
            path=safe_name,
            mimetype=mimetype,
            as_attachment=False
        )
    except FileNotFoundError:
        return jsonify({"error": f"Video file not found: {safe_name}"}), 404

@app.route("/api/glutevia/predict", methods=["POST"])
def predict():
    try:
        if "input_image" not in request.files:
            return jsonify({"error": "No input image uploaded"}), 400

        input_image_file = request.files["input_image"]
        waist = float(request.form.get("waist", 0))
        buttocks = float(request.form.get("buttocks", 0))
        mask_image = request.files.get("mask_image")
        mask_filename = request.form.get("mask_filename")

        if input_image_file.filename == "":
            return jsonify({"error": "Empty file name"}), 400

        input_img = Image.open(input_image_file).convert("RGB")
        input_path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(input_image_file.filename))
        input_img.save(input_path)

        A_np, fake_B_np, metrics = predict_image(input_img, waist, buttocks, mask_image, mask_filename)

        if fake_B_np.shape != (IMG_SIZE, IMG_SIZE, 3) or fake_B_np.dtype != np.uint8:
            print(f"❌ Invalid output image: shape={fake_B_np.shape}, dtype={fake_B_np.dtype}")
            return jsonify({"error": "Invalid output image generated"}), 500

        # Encode images for JSON response
        buf_A = io.BytesIO()
        Image.fromarray(A_np).save(buf_A, format="PNG")
        buf_B = io.BytesIO()
        Image.fromarray(fake_B_np).save(buf_B, format="PNG")

        img_A_base64 = base64.b64encode(buf_A.getvalue()).decode()
        img_B_base64 = base64.b64encode(buf_B.getvalue()).decode()

        return jsonify({
            "image": img_B_base64,
            "input_image": img_A_base64,
            "metrics": metrics
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/api/glutevia/generate_3d_video", methods=["POST"])
def generate_3d_video():
    try:
        data = request.json
        session_id = data.get("session_id")
        pre_image_path = os.path.join(TEMP_IMAGE_DIR, f"pre_{session_id}.png")
        post_image_path = os.path.join(TEMP_IMAGE_DIR, f"post_{session_id}.png")

        if not (os.path.exists(pre_image_path) and os.path.exists(post_image_path)):
            return jsonify({"error": "Cached images not found"}), 400

        # Validate image integrity
        for img_path in [pre_image_path, post_image_path]:
            try:
                img = Image.open(img_path)
                img.verify()
                print(f"✅ Valid image: {img_path}")
            except Exception as e:
                print(f"❌ Invalid image {img_path}: {str(e)}")
                return jsonify({"error": f"Invalid image file: {img_path}", "details": str(e)}), 400

        # Define prompts for video generation
        prompt_template = (
            "Generate an 8-second MP4 video in 720p (1280x720, 16:9). "
            "Create a 3D human-like figure from the provided image, with smooth neutral textures and realistic proportions, "
            "rotating 360 degrees in a clean, brightly lit studio with a white background."
        )
        
        pre_video_path = os.path.join(MODEL_VIDEO_DIR, f"pre_{session_id}.mp4")
        post_video_path = os.path.join(MODEL_VIDEO_DIR, f"post_{session_id}.mp4")

        if client is None:
            raise RuntimeError("GEMINI_API_KEY is required for video generation.")

        # --- Generate pre video ---
        try:
            pre_image_file = client.files.upload(path=pre_image_path)
            # FIX: Use client.generate_videos directly
            operation = client.models.generate_videos(
                model="veo-3.1-generate-preview",
                prompt=pre_prompt, # or post_prompt
                image=pre_image_file # or post_image_file
            )

            while not operation.done:
                print("Waiting for pre video generation...")
                time.sleep(5)
                operation = client.operations.get(operation)

            if not getattr(operation, "response", None) or not getattr(operation.response, "generated_videos", None):
                desc = str(getattr(operation.response, "candidates", "")) if getattr(operation, "response", None) else ""
                return jsonify({"error": "Pre video generation failed: No video returned", "details": desc}), 400

            pre_video = operation.response.generated_videos[0]
            if hasattr(pre_video, 'download_uri') and pre_video.download_uri:
                urllib.request.urlretrieve(pre_video.download_uri, pre_video_path)
            else:
                client.files.download(file=pre_video, destination=pre_video_path)
            print(f"✅ Pre video saved: {pre_video_path}")

        except Exception as e:
            traceback.print_exc()
            return jsonify({
                "error": "Pre video generation via Veo failed. Check SDK version, model access, or API key.",
                "details": str(e)
            }), 400

        # --- Generate post video ---
        try:
            post_image_file = client.files.upload(path=post_image_path)
            # FIX: Use client.generate_videos directly
            # The line `operation = client.models.generate_videos(...)` was changed to `client.generate_videos(...)`
            operation = client.models.generate_videos(
                model="veo-3.1-generate-preview",
                prompt=post_prompt,
                image=post_image_file
            )

            while not operation.done:
                print("Waiting for post video generation...")
                time.sleep(5)
                operation = client.operations.get(operation)

            if not getattr(operation, "response", None) or not getattr(operation.response, "generated_videos", None):
                desc = str(getattr(operation.response, "candidates", "")) if getattr(operation, "response", None) else ""
                return jsonify({"error": "Post video generation failed: No video returned", "details": desc}), 400

            post_video = operation.response.generated_videos[0]
            if hasattr(post_video, 'download_uri') and post_video.download_uri:
                urllib.request.urlretrieve(post_video.download_uri, post_video_path)
            else:
                client.files.download(file=post_video, destination=post_video_path)
            print(f"✅ Post video saved: {post_video_path}")

        except Exception as e:
            traceback.print_exc()
            return jsonify({
                "error": "Post video generation via Veo failed. Check SDK version, model access, or API key.",
                "details": str(e)
            }), 400

        # --- Combine side-by-side ---
        pre_clip = VideoFileClip(pre_video_path).resize((1280, 720))
        post_clip = VideoFileClip(post_video_path).resize((1280, 720))
        combined = clips_array([[pre_clip, post_clip]])
        video_path = os.path.join(MODEL_VIDEO_DIR, f"video_{session_id}.mp4")
        combined.write_videofile(
            video_path, fps=7, codec='libx264', audio=False,
            temp_audiofile='temp-audio.m4a', remove_temp=True
        )

        # Cleanup
        pre_clip.close()
        post_clip.close()
        combined.close()
        try:
            # Delete temporary video files generated by Veo (now combined)
            os.remove(pre_video_path)
            os.remove(post_video_path)
            # Delete temporary image files used as input
            os.remove(pre_image_path)
            os.remove(post_image_path)
        except Exception as e:
            print(f"⚠️ Failed to delete temporary files: {str(e)}")

        print(f"✅ Generated 3D video: {video_path}")

        return jsonify({"video_url": f"/videos/video_{session_id}.mp4"})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"3D video generation failed: {str(e)}"}), 500

@app.route("/api/glutevia/chat", methods=["POST"])
def chat():
    try:
        data = request.json
        image_base64 = data.get("image")
        message = data.get("message", "").strip()

        # Construct the detailed prompt for the AI
        prompt = (
            "You are presented with an image of a post-operative surgery. "
            "Based on the user's message, explain how the details might affect their BBL surgery. "
            "Provide a general description of this image without markdown formatting. "
            "After numbered sections, add a disclaimer: 'This information is for educational purposes only and is not medical advice. Consult a qualified doctor.' "
            f"Image data: [Image: {image_base64[:500]}...]. User info: {message}."
        )

        if openai is None:
            return jsonify({"error": "OPENAI_API_KEY is required for image analysis."}), 500

        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}}
                    ]
                }
            ],
            max_tokens=200
        )

        chat_response = response.choices[0].message.content
        return jsonify({"response": chat_response})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Chat failed: {str(e)}"}), 500

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

# -------------------------------
# Run server
# -------------------------------
if __name__ == "__main__":
    print("🚀 BBL PREDICTOR BACKEND STARTING...")
    print(f"✅ Model loaded on {DEVICE}")
    print(f"✅ API Endpoints:")
    print(f" POST /api/glutevia/predict")
    print(f" POST /api/glutevia/generate_3d")
    print(f" POST /api/glutevia/generate_3d_video")
    print(f" POST /api/glutevia/chat")
    print(f" GET /api/masks")
    print(f" GET /mask/<filename>")
    print(f" GET /3d/<filename>")
    print(f" GET /videos/<filename>")
    print(f" GET / (index.html)")
    # Note: host="0.0.0.0" is used for external access, ensure you know the security implications.
    app.run(debug=True, host="0.0.0.0", port=5000)
