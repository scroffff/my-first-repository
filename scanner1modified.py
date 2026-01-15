"""
Modified scanner1.py (minimal changes):
- 在逐帧处理时，收集每一帧拟合得到的激光平面 (origin, normal)
- 在处理完毕后，保存到 JSON: <输入图像文件夹>/laser_planes.json
"""

import glob
import os
from pickle import TRUE

import cv2
import numpy as np
import open3d as o3d
import sys
import getopt
import json                   
from datetime import datetime 

from utils import (
    loadIntrinsics,
    sortCorners,
    createRays,
    linePlaneIntersection,
    fitPlane,
    outerContour,
    findPlaneFromHomography,
    findPointsInsidePoly
)

# 参考矩形的实际尺寸（保持不变）
rectWidth = 16.8
rectHeight = 10.2

kernel2 = np.ones((2, 2), np.uint8)
kernel4 = np.ones((4, 4), np.uint8)


def findRectanglePatterns(firstFrame):
    """
    给定首帧，找出图像中的矩形参考板（浮点坐标）
    """
    gray = cv2.cvtColor(firstFrame, cv2.COLOR_RGBA2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    winSize = (3, 3)
    zeroZone = (-1, -1)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TermCriteria_COUNT, 200, 0.1)
    minContourLength = 25
    polys = []
    for contour in contours:
        if len(contour) >= minContourLength:
            epsilon = 0.01 * cv2.arcLength(contour, True)
            curve = cv2.approxPolyDP(contour, epsilon, True)

            if len(curve) == 4 and cv2.isContourConvex(curve):
                curve = cv2.cornerSubPix(gray, np.float32(curve), winSize, zeroZone, criteria)
                sortedCurve = sortCorners(curve)
                score = outerContour(sortedCurve.astype(np.int32), gray)
                polys.append((sortedCurve, score))

    polys.sort(key=lambda x: x[1], reverse=False)
    return [p[0] for p in polys]


def findReference3DPoints(img, rect, plane, K_inv):
    """
    在给定矩形 rect 的多边形范围内取 2D 图像点，射线-平面交点求 3D
    """
    imgPoints = findPointsInsidePoly(img, rect.astype(np.int32))
    if imgPoints is None:
        return None, None

    homoImgPoints = np.hstack((imgPoints[:, 0], np.ones(imgPoints.shape[0]).reshape(-1, 1),))
    rays = createRays(homoImgPoints, K_inv)
    points3D = [linePlaneIntersection(plane, ray) for ray in rays]
    return points3D, imgPoints


def processFrame(firstFrame, undistorted, K_inv, upperRect, lowerRect, upperPlane, lowerPlane, debug=False):
    """
    单帧处理：求该帧的 laserPlane,并可返回点云点和颜色（保持原流程）
    """
    final = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)
    laserPts = cv2.findNonZero(final)

    if debug:
        dbg = undistorted.copy()
        if laserPts is not None:
            for p in laserPts:
                cv2.circle(dbg, (p[0][0], p[0][1]), 1, (0, 0, 255), -1)
        cv2.imshow('View', dbg)
        cv2.waitKey(1)

    upper3DPoints, upperImgPoints = findReference3DPoints(final, upperRect, upperPlane, K_inv)
    lower3DPoints, lowerImgPoints = findReference3DPoints(final, lowerRect, lowerPlane, K_inv)

    if upper3DPoints is not None and lower3DPoints is not None:
        referencePoints = np.array(upper3DPoints + lower3DPoints)
        laserPlane = fitPlane(referencePoints)  

        if laserPts is not None:
            homoImgPoints = np.hstack((laserPts[:, 0], np.ones(laserPts.shape[0]).reshape(-1, 1),))
            rays = createRays(homoImgPoints, K_inv)
            points3D = [linePlaneIntersection(laserPlane, ray) for ray in rays]

            x = laserPts.squeeze(1)
            colors = np.flip(firstFrame[x[:, 1], x[:, 0]].astype(np.float64) / 255.0, axis=1)
            return points3D, colors, laserPlane  # 改变 多返回 laserPlane
        else:
            return None, None, laserPlane  # 改变 即使没点也返回该帧平面
    return None, None, None


def run(path, debug=False):
    # 相机参数
    K, dist = loadIntrinsics()
    K_inv = np.linalg.inv(K)

    # 载入帧序列（*.png）
    framesname = sorted(glob.glob(os.path.join(path, "*.png")))
    frames = [cv2.imread(im) for im in framesname]
    if not frames:
        print("No frames found in:", path)
        return

    firstFrameDistorted = frames[0]
    firstFrame = cv2.undistort(firstFrameDistorted, K, dist)

    # 首帧找参考矩形
    polys = findRectanglePatterns(firstFrame)
    if len(polys) < 2:
        print("Not enough reference rectangles found.")
        return
    upperRect, lowerRect = polys[0:2]

    if debug:
        firstFrameDbg = firstFrame.copy()
        cv2.drawContours(firstFrameDbg, [upperRect.astype(np.int32), lowerRect.astype(np.int32)], -1, (0, 0, 255))
        cv2.imshow("debug rect contours", firstFrameDbg)
        cv2.waitKey(0)

    # 两块参考矩形对应的平面（保持不变）
    upperDestPoints: np.ndarray = np.array([[[0, rectHeight]], [[0, 0]], [[rectWidth, 0]], [[rectWidth, rectHeight]]])
    upperRectHomo = cv2.findHomography(sortCorners(upperDestPoints), upperRect)[0]
    upperPlane = findPlaneFromHomography(upperRectHomo, K_inv)

    lowerDestPoints: np.ndarray = np.array([[[0, rectHeight]], [[0, 0]], [[rectWidth, 0]], [[rectWidth, rectHeight]]])
    lowerRectHomo = cv2.findHomography(sortCorners(lowerDestPoints), lowerRect)[0]
    lowerPlane = findPlaneFromHomography(lowerRectHomo, K_inv)

    # 点云累积（保持不变）
    objPoints = []
    objColors = []

    # 改 新增：逐帧平面记录与保存路径
    laser_plane_records = []                      # 改
    json_save_path = os.path.join(path, "laser_planes.json")  # 改

    isRecording = True

    #从第二帧开始遍历（与原始逻辑一致）
    for idx, frame in enumerate(frames[1:], start=1):
        if isRecording:
            undistorted = cv2.undistort(frame, K, dist)
            framePts, frameColors, laserPlane = processFrame(
                firstFrame, undistorted, K_inv, upperRect, lowerRect, upperPlane, lowerPlane, debug
            )

            # 改 记录该帧平面
            if laserPlane is not None:
                plane_origin = np.asarray(laserPlane[0]).reshape(-1).tolist()
                plane_normal = np.asarray(laserPlane[1]).reshape(-1).tolist()
                laser_plane_records.append({
                    "frame_index": idx,      # 注意：这里从1开始，对应 frames[1]
                    "origin": plane_origin,
                    "normal": plane_normal
                })   

            # 点云累积
            if framePts is not None and frameColors is not None:
                objPoints.extend(framePts)
                objColors.extend(frameColors)


            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('p'):
                isRecording = False
            if key == ord('c'):
                isRecording = True

    # 写出点云
    if objPoints and objColors:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.vstack(objPoints).astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(np.vstack(objColors))
        o3d.io.write_point_cloud("2025_02_21_2.ply", pcd)
        o3d.visualization.draw_geometries(
            [pcd], point_show_normal=True, mesh_show_wireframe=True, mesh_show_back_face=False
        )

    # 写出 JSON（逐帧平面）
    meta = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "num_frames": len(frames),
        "num_planes": len(laser_plane_records),
        "input_folder": os.path.abspath(path),
        "note": "Per-frame laser planes (origin, normal) computed from reference rectangles."
    }
    payload = {
        "meta": meta,
        "laser_planes": laser_plane_records
    }
    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved {len(laser_plane_records)} laser planes to: {json_save_path}")

    cv2.destroyAllWindows()


opts, args = getopt.getopt(sys.argv, "v")
debug = args.count("-v") > 0
path = args[-1] if len(args) > 0 else "."

run(path, debug)
