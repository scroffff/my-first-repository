
"""
用法（可选）：
    python reconstruct_from_plane_scanner1_simple.py [image_path] [plane_json] [out_ply]
"""
import sys, json
import cv2, numpy as np
from utils import loadIntrinsics, createRays, linePlaneIntersection
# 各项参数输入
IMAGE_DEFAULT="d:/workspace/images/out/9.png"               
PLANE_JSON_DEFAULT="d:/workspace/images/test/laser_planes.json"  
OUT_PLY_DEFAULT="D:/workspace/3D/laser-scanning-master/new_version/laser_line9.ply"       

def _save_ply(points, path, colors=None): 
    N=len(points)
    with open(path,"w",encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if colors is not None and len(colors)==N:
            for (x,y,z),(r,g,b) in zip(points, colors.astype(np.uint8)):
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        else:
            for (x,y,z) in points:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")

def main():
    image_path = sys.argv[1] if len(sys.argv)>1 else IMAGE_DEFAULT
    plane_json = sys.argv[2] if len(sys.argv)>2 else PLANE_JSON_DEFAULT
    out_ply    = sys.argv[3] if len(sys.argv)>3 else OUT_PLY_DEFAULT

    K, dist = loadIntrinsics()
    K_inv = np.linalg.inv(K)

    with open(plane_json,"r",encoding="utf-8") as f:
        data=json.load(f)
    if "origin" in data and "normal" in data:
        origin=np.array(data["origin"],dtype=float).reshape(3)
        normal=np.array(data["normal"],dtype=float).reshape(3)
    else:
        planes=data.get("laser_planes",[])
        if not planes: raise RuntimeError("plane_json must contain 'origin'/'normal' or non-empty 'laser_planes'.")
        origin=np.array(planes[0]["origin"],dtype=float).reshape(3)
        normal=np.array(planes[0]["normal"],dtype=float).reshape(3)
    normal = normal / (np.linalg.norm(normal)+1e-12)

    img=cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None: raise IOError(f"Cannot read image: {image_path}")
    und=cv2.undistort(img, K, dist)

    gray=cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
    pts=cv2.findNonZero(gray)
    if pts is None: raise RuntimeError("No laser pixels found; ensure the laser line is visible.")

    homo=np.hstack([pts[:,0].astype(np.float64), np.ones((pts.shape[0],1),dtype=np.float64)])
    rays=createRays(homo, K_inv)

    plane=(origin, normal)
    Xs=[linePlaneIntersection(plane, r) for r in rays]
    P=np.vstack(Xs).astype(np.float64)

    ij=pts.reshape(-1,2)
    C=und[ij[:,1], ij[:,0], ::-1]
    _save_ply(P, out_ply, C)

    print(f"[OK] Reconstructed {len(P)} points -> {out_ply}")

if __name__=="__main__":
    main()
