from __future__ import annotations
import numpy as np
import open3d as o3d
from PIL import Image
from PIL.ExifTags import TAGS

def extract_intrinsics_from_exif(image_path: str) -> tuple[float,float,float,float]:
    """
    Reads EXIF FocalLength and image dimensions from the image file.
    Estimates fx = fy = (focal_length_mm / sensor_width_mm) * image_width_px.
    Uses a standard sensor width of 6.3mm as default if sensor data unavailable.
    cx = image_width / 2, cy = image_height / 2.
    Returns (fx, fy, cx, cy).
    Prints a warning if estimation is used rather than exact values.
    """
    img = Image.open(image_path)
    width, height = img.size
    cx = width / 2.0
    cy = height / 2.0
    
    fx = 500.0  # reasonable fallback
    fy = 500.0
    
    exif = img.getexif()
    if exif:
        focal_length_mm = None
        for k, v in dict(exif).items():
            if k in TAGS and TAGS[k] == "FocalLength":
                focal_length_mm = float(v)
                break
        if focal_length_mm:
            sensor_width_mm = 6.3
            fx = (focal_length_mm / sensor_width_mm) * width
            fy = fx
            print(f"Estimated focal length from EXIF: {fx:.2f} px")
        else:
            print("EXIF found but no FocalLength. Using fallback focal length.")
    else:
        print("No EXIF data. Using fallback focal length matching image width scale.")
        fx = max(width, height) * 0.8
        fy = fx
        
    return fx, fy, cx, cy

def get_intrinsics(image_path: str, config: dict) -> tuple[float,float,float,float]:
    """
    If config camera_fx/fy/cx/cy are all non-null, return them directly.
    Otherwise call extract_intrinsics_from_exif.
    """
    fx = config.get("camera_fx")
    fy = config.get("camera_fy")
    cx = config.get("camera_cx")
    cy = config.get("camera_cy")
    if fx is not None and fy is not None and cx is not None and cy is not None:
        return float(fx), float(fy), float(cx), float(cy)
    return extract_intrinsics_from_exif(image_path)

def unproject_depth_to_pointcloud(
    depth_map: np.ndarray,
    rgb_image: np.ndarray,
    fx: float, fy: float, cx: float, cy: float
) -> o3d.geometry.PointCloud:
    """
    Converts an HxW depth map and HxWx3 RGB image to a colored 3D point cloud.
    """
    h, w = depth_map.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    
    z = depth_map.flatten()
    valid = (z > 0) & (z <= 10.0)
    
    z_valid = z[valid]
    u_valid = u.flatten()[valid]
    v_valid = v.flatten()[valid]
    
    x = (u_valid - cx) * z_valid / fx
    y = (v_valid - cy) * z_valid / fy
    
    points = np.stack((x, y, z_valid), axis=-1)
    rgb = rgb_image.reshape(-1, 3)[valid] / 255.0
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    return pcd
