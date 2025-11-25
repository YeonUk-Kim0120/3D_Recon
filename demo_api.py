# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
VGGT API Server
===============
FastAPI-based REST API for 3D reconstruction using VGGT model.
Send a video or images via POST request and receive a 3D model (GLB or PLY file).

Usage:
    uv run --extra demo demo_api.py

API Endpoints:
    POST /reconstruct - Upload video/images for 3D reconstruction
    GET /health - Health check endpoint
"""

import os
import cv2
import torch
import numpy as np
import sys
import shutil
from datetime import datetime
import glob
import gc
import tempfile
from pathlib import Path
from typing import Optional, List
import zipfile
import io

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

sys.path.append("vggt/")

from visual_util import predictions_to_glb
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

# Global model instance
device = "cuda" if torch.cuda.is_available() else "cpu"
model = None

# Output directory for temporary files
OUTPUT_DIR = Path("api_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_model():
    """Load VGGT model once at startup"""
    global model
    print("Initializing and loading VGGT model...")
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
    model.eval()
    model = model.to(device)
    print(f"Model loaded successfully on {device}")


from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Load model when server starts"""
    load_model()
    yield
    # Cleanup on shutdown
    print("Shutting down...")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="VGGT 3D Reconstruction API",
    description="API for generating 3D reconstructions from videos or images using VGGT model",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)


def extract_frames_from_video(video_path: str, output_dir: str, fps: float = 1.0) -> List[str]:
    """
    Extract frames from video at specified fps
    
    Args:
        video_path: Path to input video file
        output_dir: Directory to save extracted frames
        fps: Frames per second to extract (default: 1 frame/second)
    
    Returns:
        List of paths to extracted frame images
    """
    print(f"Extracting frames from video: {video_path}")
    
    vs = cv2.VideoCapture(video_path)
    video_fps = vs.get(cv2.CAP_PROP_FPS)
    frame_interval = int(video_fps * (1.0 / fps))
    
    image_paths = []
    count = 0
    frame_num = 0
    
    while True:
        gotit, frame = vs.read()
        if not gotit:
            break
        count += 1
        if count % frame_interval == 0:
            image_path = os.path.join(output_dir, f"{frame_num:06d}.png")
            cv2.imwrite(image_path, frame)
            image_paths.append(image_path)
            frame_num += 1
    
    vs.release()
    print(f"Extracted {len(image_paths)} frames")
    return sorted(image_paths)


def run_model(target_dir: str, model) -> dict:
    """
    Run the VGGT model on images in the 'target_dir/images' folder and return predictions.
    
    Args:
        target_dir: Directory containing 'images' subfolder
        model: VGGT model instance
    
    Returns:
        Dictionary of predictions
    """
    print(f"Processing images from {target_dir}")

    if not torch.cuda.is_available():
        print("Warning: CUDA is not available, using CPU (will be slower)")

    model = model.to(device)
    model.eval()

    # Load and preprocess images
    image_names = glob.glob(os.path.join(target_dir, "images", "*"))
    image_names = sorted(image_names)
    print(f"Found {len(image_names)} images")
    
    if len(image_names) == 0:
        raise ValueError("No images found in the directory")

    images = load_and_preprocess_images(image_names).to(device)
    print(f"Preprocessed images shape: {images.shape}")

    # Run inference
    print("Running inference...")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            predictions = model(images)

    # Convert pose encoding to extrinsic and intrinsic matrices
    print("Converting pose encoding to extrinsic and intrinsic matrices...")
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    # Convert tensors to numpy
    for key in predictions.keys():
        if isinstance(predictions[key], torch.Tensor):
            predictions[key] = predictions[key].cpu().numpy().squeeze(0)
    predictions['pose_enc_list'] = None

    # Generate world points from depth map
    print("Computing world points from depth map...")
    depth_map = predictions["depth"]
    world_points = unproject_depth_map_to_point_map(depth_map, predictions["extrinsic"], predictions["intrinsic"])
    predictions["world_points_from_depth"] = world_points

    # Clean up
    torch.cuda.empty_cache()
    return predictions


def predictions_to_ply(
    predictions: dict,
    ply_path: str,
    conf_thres: float = 50.0,
    mask_black_bg: bool = False,
    mask_white_bg: bool = False,
    mask_sky: bool = False,
    target_dir: str = None,
    prediction_mode: str = "Pointmap Regression"
):
    """
    Convert VGGT predictions directly to PLY format with color preservation
    
    Args:
        predictions: Model predictions dictionary
        ply_path: Path to output PLY file
        conf_thres: Confidence threshold for filtering points
        mask_black_bg: Filter black background
        mask_white_bg: Filter white background
        mask_sky: Filter sky points
        target_dir: Directory for intermediate files
        prediction_mode: Prediction mode to use
    """
    print(f"Creating PLY file: {ply_path}")
    
    # Select point source based on prediction mode
    if "Pointmap" in prediction_mode:
        print("Using Pointmap Branch")
        if "world_points" in predictions:
            pred_world_points = predictions["world_points"]
            pred_world_points_conf = predictions.get("world_points_conf", np.ones_like(pred_world_points[..., 0]))
        else:
            print("Warning: world_points not found, falling back to depth-based points")
            pred_world_points = predictions["world_points_from_depth"]
            pred_world_points_conf = predictions.get("depth_conf", np.ones_like(pred_world_points[..., 0]))
    else:
        print("Using Depthmap and Camera Branch")
        pred_world_points = predictions["world_points_from_depth"]
        pred_world_points_conf = predictions.get("depth_conf", np.ones_like(pred_world_points[..., 0]))
    
    # Get images for colors
    images = predictions["images"]
    
    # Reshape to point cloud
    vertices_3d = pred_world_points.reshape(-1, 3)
    
    # Handle different image formats
    if images.ndim == 4 and images.shape[1] == 3:  # NCHW format
        colors_rgb = np.transpose(images, (0, 2, 3, 1))
    else:  # NHWC format
        colors_rgb = images
    colors_rgb = (colors_rgb.reshape(-1, 3) * 255).astype(np.uint8)
    
    # Get confidence scores
    confidence_flat = pred_world_points_conf.reshape(-1)
    
    # Apply confidence threshold
    conf_threshold_val = np.percentile(confidence_flat, conf_thres)
    valid_mask = confidence_flat >= conf_threshold_val
    
    # Apply background masks
    if mask_black_bg:
        black_mask = np.all(colors_rgb > 10, axis=1)
        valid_mask = valid_mask & black_mask
    
    if mask_white_bg:
        white_mask = np.any(colors_rgb < 245, axis=1)
        valid_mask = valid_mask & white_mask
    
    # Filter points and colors
    filtered_vertices = vertices_3d[valid_mask]
    filtered_colors = colors_rgb[valid_mask]
    
    print(f"Writing {len(filtered_vertices)} points to PLY file...")
    
    # Write PLY file with color information
    with open(ply_path, 'w') as f:
        # Write header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(filtered_vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        # Write vertex data with colors
        for vertex, color in zip(filtered_vertices, filtered_colors):
            f.write(f"{vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} ")
            f.write(f"{color[0]} {color[1]} {color[2]}\n")
    
    print(f"PLY file created: {ply_path}")


def predictions_to_obj(
    predictions: dict,
    obj_path: str,
    conf_thres: float = 50.0,
    mask_black_bg: bool = False,
    mask_white_bg: bool = False,
    mask_sky: bool = False,
    target_dir: str = None,
    prediction_mode: str = "Pointmap Regression",
    poisson_depth: int = 9
):
    """
    Convert VGGT predictions to OBJ mesh using Poisson surface reconstruction
    
    Args:
        predictions: Model predictions dictionary
        obj_path: Path to output OBJ file
        conf_thres: Confidence threshold for filtering points
        mask_black_bg: Filter black background
        mask_white_bg: Filter white background
        mask_sky: Filter sky points
        target_dir: Directory for intermediate files
        prediction_mode: Prediction mode to use
        poisson_depth: Poisson reconstruction depth (default: 9, higher = more detail but slower)
    """
    import open3d as o3d
    
    print(f"Creating OBJ mesh with Poisson reconstruction: {obj_path}")
    
    # Select point source based on prediction mode
    if "Pointmap" in prediction_mode:
        print("Using Pointmap Branch")
        if "world_points" in predictions:
            pred_world_points = predictions["world_points"]
            pred_world_points_conf = predictions.get("world_points_conf", np.ones_like(pred_world_points[..., 0]))
        else:
            print("Warning: world_points not found, falling back to depth-based points")
            pred_world_points = predictions["world_points_from_depth"]
            pred_world_points_conf = predictions.get("depth_conf", np.ones_like(pred_world_points[..., 0]))
    else:
        print("Using Depthmap and Camera Branch")
        pred_world_points = predictions["world_points_from_depth"]
        pred_world_points_conf = predictions.get("depth_conf", np.ones_like(pred_world_points[..., 0]))
    
    # Get images for colors
    images = predictions["images"]
    
    # Reshape to point cloud
    vertices_3d = pred_world_points.reshape(-1, 3)
    
    # Handle different image formats
    if images.ndim == 4 and images.shape[1] == 3:  # NCHW format
        colors_rgb = np.transpose(images, (0, 2, 3, 1))
    else:  # NHWC format
        colors_rgb = images
    colors_rgb = colors_rgb.reshape(-1, 3)  # Keep as 0-1 range for Open3D
    
    # Get confidence scores
    confidence_flat = pred_world_points_conf.reshape(-1)
    
    # Apply confidence threshold
    conf_threshold_val = np.percentile(confidence_flat, conf_thres)
    valid_mask = confidence_flat >= conf_threshold_val
    
    # Apply background masks
    colors_rgb_uint8 = (colors_rgb * 255).astype(np.uint8)
    if mask_black_bg:
        black_mask = np.all(colors_rgb_uint8 > 10, axis=1)
        valid_mask = valid_mask & black_mask
    
    if mask_white_bg:
        white_mask = np.any(colors_rgb_uint8 < 245, axis=1)
        valid_mask = valid_mask & white_mask
    
    # Filter points and colors
    filtered_vertices = vertices_3d[valid_mask]
    filtered_colors = colors_rgb[valid_mask]
    
    print(f"Creating point cloud with {len(filtered_vertices)} points...")
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(filtered_vertices)
    pcd.colors = o3d.utility.Vector3dVector(filtered_colors)
    
    # Downsample for faster processing (필수)
    # 점이 너무 많으면 voxel downsampling으로 줄이기
    if len(filtered_vertices) > 300000:
        print(f"Downsampling point cloud for faster processing...")
        voxel_size = 0.015  # 더 큰 voxel로 더 많이 줄이기
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        print(f"Downsampled to {len(pcd.points)} points")
    elif len(filtered_vertices) > 100000:
        print(f"Downsampling point cloud for faster processing...")
        voxel_size = 0.01
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        print(f"Downsampled to {len(pcd.points)} points")
    
    # Estimate normals (필수: Poisson reconstruction에 필요)
    print("Estimating normals...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=20)
    )
    
    # Orient normals consistently
    print("Orienting normals...")
    pcd.orient_normals_consistent_tangent_plane(k=15)
    
    # Poisson surface reconstruction
    print(f"Running Poisson surface reconstruction (depth={poisson_depth})...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth
    )
    
    # Remove low-density vertices (outliers)
    print("Cleaning mesh...")
    vertices_to_remove = densities < np.quantile(densities, 0.01)
    mesh.remove_vertices_by_mask(vertices_to_remove)
    
    # Export to OBJ
    print(f"Exporting to OBJ: {obj_path}")
    o3d.io.write_triangle_mesh(obj_path, mesh, write_vertex_colors=True)
    
    print(f"OBJ mesh created: {obj_path}")
    print(f"  Vertices: {len(mesh.vertices)}")
    print(f"  Triangles: {len(mesh.triangles)}")


def glb_to_ply(glb_path: str, ply_path: str):
    """
    Convert GLB file to PLY format with color preservation (fallback method)
    
    Args:
        glb_path: Path to input GLB file
        ply_path: Path to output PLY file
    """
    import trimesh
    
    print(f"Converting GLB to PLY: {glb_path} -> {ply_path}")
    
    # Load GLB file
    scene = trimesh.load(glb_path)
    
    # Extract all geometries from the scene
    if isinstance(scene, trimesh.Scene):
        # Combine all meshes in the scene
        meshes = []
        for geometry in scene.geometry.values():
            if isinstance(geometry, trimesh.Trimesh):
                meshes.append(geometry)
            elif isinstance(geometry, trimesh.PointCloud):
                meshes.append(geometry)
        
        if len(meshes) > 1:
            # Concatenate all meshes
            combined = trimesh.util.concatenate(meshes)
        elif len(meshes) == 1:
            combined = meshes[0]
        else:
            raise ValueError("No geometry found in GLB file")
    else:
        combined = scene
    
    # Export to PLY with colors
    combined.export(ply_path, file_type='ply')
    print(f"PLY file created: {ply_path}")


def create_glb(
    predictions: dict,
    target_dir: str,
    conf_thres: float = 50.0,
    mask_black_bg: bool = False,
    mask_white_bg: bool = False,
    show_cam: bool = True,
    mask_sky: bool = False,
    prediction_mode: str = "Pointmap Regression"
) -> str:
    """
    Convert predictions to GLB file
    
    Args:
        predictions: Model predictions dictionary
        target_dir: Directory to save GLB file
        conf_thres: Confidence threshold for filtering points
        mask_black_bg: Filter black background
        mask_white_bg: Filter white background
        show_cam: Show camera positions
        mask_sky: Filter sky points
        prediction_mode: Prediction mode to use
    
    Returns:
        Path to generated GLB file
    """
    print("Creating GLB file...")
    
    glbfile = os.path.join(
        target_dir,
        f"reconstruction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.glb"
    )

    glbscene = predictions_to_glb(
        predictions,
        conf_thres=conf_thres,
        filter_by_frames="All",
        mask_black_bg=mask_black_bg,
        mask_white_bg=mask_white_bg,
        show_cam=show_cam,
        mask_sky=mask_sky,
        target_dir=target_dir,
        prediction_mode=prediction_mode,
    )
    glbscene.export(file_obj=glbfile)
    
    print(f"GLB file created: {glbfile}")
    return glbfile


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "VGGT 3D Reconstruction API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/reconstruct": "POST - Upload video or images for 3D reconstruction"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device,
        "cuda_available": torch.cuda.is_available()
    }


@app.post("/reconstruct")
async def reconstruct(
    video: Optional[UploadFile] = File(None),
    images: Optional[List[UploadFile]] = File(None),
    conf_thres: float = Form(50.0),
    mask_black_bg: bool = Form(False),
    mask_white_bg: bool = Form(False),
    show_cam: bool = Form(True),
    mask_sky: bool = Form(False),
    fps: float = Form(1.0),
    prediction_mode: str = Form("Pointmap Regression"),
    output_format: str = Form("glb")
):
    """
    3D Reconstruction endpoint
    
    Args:
        video: Video file (optional if images provided)
        images: Multiple image files (optional if video provided)
        conf_thres: Confidence threshold for point filtering (default: 50.0)
        mask_black_bg: Filter black background points (default: False)
        mask_white_bg: Filter white background points (default: False)
        show_cam: Show camera positions in 3D model (default: True)
        mask_sky: Filter sky points (default: False)
        fps: Frames per second to extract from video (default: 1.0)
        prediction_mode: Prediction mode - "Pointmap Regression" or "Depthmap and Camera" (default: "Pointmap Regression")
        output_format: Output format - "glb", "ply", or "obj" (default: "glb")
    
    Returns:
        GLB or PLY file containing 3D reconstruction
    """
    
    if not video and not images:
        raise HTTPException(status_code=400, detail="Either video or images must be provided")
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if output_format not in ["glb", "ply", "obj"]:
        raise HTTPException(status_code=400, detail="output_format must be 'glb', 'ply', or 'obj'")
    
    # Create temporary directory for this request
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target_dir = OUTPUT_DIR / f"reconstruction_{timestamp}"
    target_dir.mkdir(exist_ok=True)
    images_dir = target_dir / "images"
    images_dir.mkdir(exist_ok=True)
    
    try:
        # Process video
        if video:
            print(f"Received video: {video.filename}")
            video_path = target_dir / video.filename
            
            # Save uploaded video
            with open(video_path, "wb") as f:
                content = await video.read()
                f.write(content)
            
            # Extract frames
            extract_frames_from_video(str(video_path), str(images_dir), fps=fps)
        
        # Process images
        if images:
            print(f"Received {len(images)} images")
            for idx, image in enumerate(images):
                image_path = images_dir / f"{idx:06d}_{image.filename}"
                with open(image_path, "wb") as f:
                    content = await image.read()
                    f.write(content)
        
        # Check if we have images
        image_files = list(images_dir.glob("*"))
        if not image_files:
            raise HTTPException(status_code=400, detail="No images found after processing")
        
        print(f"Starting reconstruction with {len(image_files)} images...")
        
        # Run model inference
        with torch.no_grad():
            predictions = run_model(str(target_dir), model)
        
        # Save predictions
        prediction_save_path = target_dir / "predictions.npz"
        np.savez(str(prediction_save_path), **predictions)
        
        # Create output file based on format
        if output_format == "ply":
            # Create PLY file directly from predictions (preserves colors)
            plyfile = str(target_dir / f"reconstruction_{timestamp}.ply")
            predictions_to_ply(
                predictions,
                plyfile,
                conf_thres=conf_thres,
                mask_black_bg=mask_black_bg,
                mask_white_bg=mask_white_bg,
                mask_sky=mask_sky,
                target_dir=str(target_dir),
                prediction_mode=prediction_mode
            )
            output_file = plyfile
            media_type = "application/octet-stream"
            file_extension = "ply"
        elif output_format == "obj":
            # Create OBJ mesh file with Poisson reconstruction
            objfile = str(target_dir / f"reconstruction_{timestamp}.obj")
            predictions_to_obj(
                predictions,
                objfile,
                conf_thres=conf_thres,
                mask_black_bg=mask_black_bg,
                mask_white_bg=mask_white_bg,
                mask_sky=mask_sky,
                target_dir=str(target_dir),
                prediction_mode=prediction_mode,
                poisson_depth=7  # 낮춰서 더 빠르게 (7-8이 적당)
            )
            output_file = objfile
            media_type = "application/octet-stream"
            file_extension = "obj"
        else:
            # Create GLB file
            glbfile = create_glb(
                predictions,
                str(target_dir),
                conf_thres=conf_thres,
                mask_black_bg=mask_black_bg,
                mask_white_bg=mask_white_bg,
                show_cam=show_cam,
                mask_sky=mask_sky,
                prediction_mode=prediction_mode
            )
            output_file = glbfile
            media_type = "model/gltf-binary"
            file_extension = "glb"
        
        # Clean up predictions from memory
        del predictions
        gc.collect()
        torch.cuda.empty_cache()
        
        print(f"Reconstruction complete! Output file: {output_file}")
        
        # Return the file
        return FileResponse(
            output_file,
            media_type=media_type,
            filename=f"reconstruction_{timestamp}.{file_extension}",
            headers={
                "Content-Disposition": f"attachment; filename=reconstruction_{timestamp}.{file_extension}"
            }
        )
    
    except Exception as e:
        # Clean up on error
        if target_dir.exists():
            shutil.rmtree(target_dir)
        print(f"Error during reconstruction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Reconstruction failed: {str(e)}")


@app.delete("/cleanup/{session_id}")
async def cleanup_session(session_id: str):
    """
    Clean up a specific reconstruction session
    
    Args:
        session_id: Session ID (timestamp) to clean up
    
    Returns:
        Cleanup status
    """
    target_dir = OUTPUT_DIR / f"reconstruction_{session_id}"
    
    if not target_dir.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    
    try:
        shutil.rmtree(target_dir)
        return {"status": "success", "message": f"Session {session_id} cleaned up"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")


@app.post("/cleanup_all")
async def cleanup_all():
    """
    Clean up all reconstruction sessions
    
    Returns:
        Cleanup status
    """
    try:
        count = 0
        for item in OUTPUT_DIR.iterdir():
            if item.is_dir() and item.name.startswith("reconstruction_"):
                shutil.rmtree(item)
                count += 1
        
        return {"status": "success", "message": f"Cleaned up {count} sessions"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")


if __name__ == "__main__":
    print("Starting VGGT API Server...")
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    # Run the server
    uvicorn.run(
        app,
        host="0.0.0.0",  # Listen on all interfaces
        port=8000,
        log_level="info"
    )
