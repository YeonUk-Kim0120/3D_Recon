#!/usr/bin/env python3
"""
VGGT API Client Example
=======================
Example script showing how to use the VGGT API server to reconstruct 3D models.

Usage:
    # Start the API server first:
    uv run --extra demo demo_api.py
    
    # Then run this client (in another terminal):
    
    # With your own video:
    python3 api_client_example.py --video your_video.mp4 --output result.ply --format ply
    
    # Or run examples:
    python3 api_client_example.py
"""

import requests
import sys
import argparse
from pathlib import Path

# API server URL
API_URL = "http://localhost:8000"


def check_health():
    """Check if API server is healthy"""
    try:
        response = requests.get(f"{API_URL}/health")
        response.raise_for_status()
        data = response.json()
        print("✓ API Server Health Check:")
        print(f"  Status: {data['status']}")
        print(f"  Model Loaded: {data['model_loaded']}")
        print(f"  Device: {data['device']}")
        print(f"  CUDA Available: {data['cuda_available']}")
        return True
    except Exception as e:
        print(f"✗ API Server Health Check Failed: {e}")
        return False


def reconstruct_from_video(video_path: str, output_path: str = "output.glb", output_format: str = "glb", **kwargs):
    """
    Send video to API for 3D reconstruction
    
    Args:
        video_path: Path to video file
        output_path: Where to save the output file
        output_format: Output format - "glb" or "ply" (default: "glb")
        **kwargs: Additional parameters (conf_thres, mask_black_bg, etc.)
    """
    video_path = Path(video_path)
    
    if not video_path.exists():
        print(f"✗ Video file not found: {video_path}")
        return False
    
    print(f"\n📹 Uploading video: {video_path.name}")
    print(f"   Size: {video_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"   Output format: {output_format.upper()}")
    
    try:
        # Prepare files and data
        files = {
            'video': (video_path.name, open(video_path, 'rb'), 'video/mp4')
        }
        
        data = {
            'conf_thres': kwargs.get('conf_thres', 3.0),
            'mask_black_bg': kwargs.get('mask_black_bg', False),
            'mask_white_bg': kwargs.get('mask_white_bg', False),
            'show_cam': kwargs.get('show_cam', True),
            'mask_sky': kwargs.get('mask_sky', False),
            'fps': kwargs.get('fps', 1.0),
            'prediction_mode': kwargs.get('prediction_mode', 'Pointmap Regression'),
            'output_format': output_format
        }
        
        print(f"   Parameters: {data}")
        print("   Processing... (this may take a while)")
        
        # Send request
        response = requests.post(
            f"{API_URL}/reconstruct",
            files=files,
            data=data,
            timeout=600  # 10 minutes timeout
        )
        
        files['video'][1].close()
        response.raise_for_status()
        
        # Save the output file
        output_path = Path(output_path)
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        print(f"✓ Success! 3D model saved to: {output_path}")
        print(f"   Output size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
        return True
        
    except requests.exceptions.Timeout:
        print("✗ Request timed out. The video might be too long.")
        return False
    except requests.exceptions.RequestException as e:
        print(f"✗ Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"   Response: {e.response.text}")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def reconstruct_from_images(image_paths: list, output_path: str = "output.glb", output_format: str = "glb", **kwargs):
    """
    Send multiple images to API for 3D reconstruction
    
    Args:
        image_paths: List of paths to image files
        output_path: Where to save the output file
        output_format: Output format - "glb" or "ply" (default: "glb")
        **kwargs: Additional parameters (conf_thres, mask_black_bg, etc.)
    """
    image_paths = [Path(p) for p in image_paths]
    
    # Check all files exist
    for img_path in image_paths:
        if not img_path.exists():
            print(f"✗ Image file not found: {img_path}")
            return False
    
    print(f"\n🖼️  Uploading {len(image_paths)} images")
    print(f"   Output format: {output_format.upper()}")
    
    try:
        # Prepare files and data
        files = [
            ('images', (img.name, open(img, 'rb'), 'image/png'))
            for img in image_paths
        ]
        
        data = {
            'conf_thres': kwargs.get('conf_thres', 3.0),
            'mask_black_bg': kwargs.get('mask_black_bg', False),
            'mask_white_bg': kwargs.get('mask_white_bg', False),
            'show_cam': kwargs.get('show_cam', True),
            'mask_sky': kwargs.get('mask_sky', False),
            'prediction_mode': kwargs.get('prediction_mode', 'Pointmap Regression'),
            'output_format': output_format
        }
        
        print(f"   Parameters: {data}")
        print("   Processing... (this may take a while)")
        
        # Send request
        response = requests.post(
            f"{API_URL}/reconstruct",
            files=files,
            data=data,
            timeout=600  # 10 minutes timeout
        )
        
        # Close all file handles
        for _, (_, fh, _) in files:
            fh.close()
        
        response.raise_for_status()
        
        # Save the output file
        output_path = Path(output_path)
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        print(f"✓ Success! 3D model saved to: {output_path}")
        print(f"   Output size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
        return True
        
    except requests.exceptions.Timeout:
        print("✗ Request timed out.")
        return False
    except requests.exceptions.RequestException as e:
        print(f"✗ Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"   Response: {e.response.text}")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def cleanup_all():
    """Clean up all reconstruction sessions on server"""
    try:
        response = requests.post(f"{API_URL}/cleanup_all")
        response.raise_for_status()
        data = response.json()
        print(f"✓ Cleanup: {data['message']}")
        return True
    except Exception as e:
        print(f"✗ Cleanup failed: {e}")
        return False


def main():
    """Main function - handles both CLI args and example mode"""
    parser = argparse.ArgumentParser(
        description='VGGT API Client - 3D Reconstruction from video/images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 동영상으로 PLY 생성
  python3 api_client_example.py --video my_video.mp4 --output result.ply --format ply
  
  # 동영상으로 OBJ 메쉬 생성 (Poisson reconstruction)
  python3 api_client_example.py --video my_video.mp4 --output result.obj --format obj
  
  # 동영상으로 GLB 생성
  python3 api_client_example.py --video my_video.mp4 --output result.glb --format glb
  
  # 이미지들로 OBJ 생성
  python3 api_client_example.py --images img1.jpg img2.jpg img3.jpg --output result.obj --format obj
  
  # 예제 실행 (인자 없이)
  python3 api_client_example.py
        """
    )
    
    parser.add_argument('--video', '-v', type=str, help='동영상 파일 경로')
    parser.add_argument('--images', '-i', nargs='+', help='이미지 파일 경로들 (여러 개)')
    parser.add_argument('--output', '-o', type=str, default='output.ply', help='출력 파일 경로 (기본: output.ply)')
    parser.add_argument('--format', '-f', type=str, choices=['glb', 'ply', 'obj'], default='ply', help='출력 형식: glb, ply, 또는 obj (기본: ply)')
    parser.add_argument('--conf-thres', type=float, default=50.0, help='신뢰도 임계값 (기본: 50.0)')
    parser.add_argument('--fps', type=float, default=1.0, help='비디오에서 추출할 FPS (기본: 1.0)')
    parser.add_argument('--show-cam', action='store_true', default=False, help='카메라 표시 (GLB만)')
    parser.add_argument('--mask-black-bg', action='store_true', help='검은 배경 마스킹')
    parser.add_argument('--mask-white-bg', action='store_true', help='흰 배경 마스킹')
    parser.add_argument('--mask-sky', action='store_true', help='하늘 마스킹')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("VGGT API Client")
    print("=" * 60)
    
    # Check server health
    if not check_health():
        print("\n⚠️  API 서버를 먼저 시작하세요:")
        print("   uv run --extra demo demo_api.py")
        return
    
    # CLI 모드: 사용자가 video나 images를 지정한 경우
    if args.video or args.images:
        print("\n" + "=" * 60)
        print(f"사용자 지정 입력으로 {args.format.upper()} 생성")
        print("=" * 60)
        
        kwargs = {
            'conf_thres': args.conf_thres,
            'fps': args.fps,
            'show_cam': args.show_cam,
            'mask_black_bg': args.mask_black_bg,
            'mask_white_bg': args.mask_white_bg,
            'mask_sky': args.mask_sky,
        }
        
        if args.video:
            reconstruct_from_video(
                args.video,
                output_path=args.output,
                output_format=args.format,
                **kwargs
            )
        elif args.images:
            reconstruct_from_images(
                args.images,
                output_path=args.output,
                output_format=args.format,
                **kwargs
            )
        
        print("\n✅ 완료!")
        return
    
    # 예제 모드: 인자가 없으면 예제 실행
    print("\n" + "=" * 60)
    print("예제 모드 (인자가 지정되지 않음)")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("Example 1: Reconstruct from Video (GLB format)")
    print("=" * 60)
    
    # Example video paths (modify these to your actual paths)
    example_videos = [
        "examples/videos/room.mp4",
        "examples/videos/kitchen.mp4",
        "examples/videos/fern.mp4",
    ]
    
    # Find first existing video
    video_to_use = None
    for video in example_videos:
        if Path(video).exists():
            video_to_use = video
            break
    
    if video_to_use:
        reconstruct_from_video(
            video_to_use,
            output_path="reconstruction_video.glb",
            output_format="glb",
            conf_thres=3.0,
            show_cam=True,
            fps=1.0
        )
    else:
        print(f"⚠️  No example videos found. Please provide a video path.")
    
    print("\n" + "=" * 60)
    print("Example 2: Reconstruct from Video (PLY format)")
    print("=" * 60)
    
    if video_to_use:
        reconstruct_from_video(
            video_to_use,
            output_path="reconstruction_video.ply",
            output_format="ply",
            conf_thres=3.0,
            show_cam=True,
            fps=1.0
        )
    
    print("\n" + "=" * 60)
    print("Example 3: Reconstruct from Images (PLY format)")
    print("=" * 60)
    
    # Example image paths
    example_images_dir = Path("examples/room/images")
    
    if example_images_dir.exists():
        image_files = sorted(list(example_images_dir.glob("*.png")) + 
                           list(example_images_dir.glob("*.jpg")))[:10]  # Use first 10 images
        
        if image_files:
            reconstruct_from_images(
                [str(img) for img in image_files],
                output_path="reconstruction_images.ply",
                output_format="ply",
                conf_thres=3.0,
                show_cam=True
            )
        else:
            print("⚠️  No images found in examples/room/images")
    else:
        print("⚠️  Example images directory not found")
    
    print("\n" + "=" * 60)
    print("Finished!")
    print("=" * 60)


if __name__ == "__main__":
    main()
