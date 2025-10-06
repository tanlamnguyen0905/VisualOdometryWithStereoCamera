# file: bucketed_gftt.py
import cv2
import numpy as np
import argparse
import random
import time
import os 
from read_KITTI import read_calib_file
from Matching import Matching
def triangulate_kitti_direct(matches, kp1, kp2, P1, P2):
    """
    Triangulation trực tiếp từ ma trận chiếu P1 và P2
    """
    # Lấy tọa độ điểm ảnh từ matches
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    
    # Triangulation trực tiếp (OpenCV sẽ tự xử lý)
    points4D = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    
    # Chuyển đổi từ tọa độ đồng nhất sang 3D
    points3D = points4D[:3] / points4D[3]
    
    return points3D.T  # Shape: (N, 3)
def read_poses_file(poses_file):
    """
    Đọc file poses.txt của KITTI.
    Trả về list các ma trận 4x4 (pose).
    """
    poses = []
    with open(poses_file, 'r') as f:
        for line in f:
            vals = list(map(float, line.strip().split()))
            if len(vals) == 12:
                T = np.eye(4)
                T[:3, :4] = np.array(vals).reshape(3, 4)
                poses.append(T)
    return poses



# ---------------------------Đường dẫn đến thư mục chứa dữ liệu
kitti_root = '00'
image_left = os.path.join(kitti_root, 'image_0')
image_right = os.path.join(kitti_root, 'image_1')
times_file = os.path.join(kitti_root, 'times.txt')
poses_file = os.path.join(kitti_root, 'poses.txt')
gt_poses = read_poses_file(poses_file)

# lấy intrinsic of camera

fx, fy, ox, oy, baseline, P, P1 = read_calib_file(os.path.join(kitti_root,'calib.txt'))

K = P[:3,:3]

trajectory = np.zeros((600, 600, 3), dtype=np.uint8)  # canvas để vẽ quỹ đạo
gt_pose = np.eye(4)
# ---------------------------Đọc danh sách file ảnh
#trái 
image_files_left = sorted(os.listdir(image_left))
image_paths_left = [os.path.join(image_left, f) for f in image_files_left if f.endswith('.png')]
# #phải
image_files_right = sorted(os.listdir(image_right))
image_paths_right = [os.path.join(image_right, f) for f in image_files_right if f.endswith('.png')]


trajectory = np.zeros((600, 600, 3), dtype=np.uint8)  # canvas để vẽ quỹ đạo
gt_pose = np.eye(4)
curr_pose = np.eye(4)


# Đọc dấu thời gian từ file times.txt
with open(times_file, 'r') as f:
    times = f.readlines()
times = [float(t.strip()) for t in times]

match = Matching()
prev_img = None
prev_kpt = None
prev_des = None
points_3d = []
match.totalFeature = 3000
# Đồng bộ và xử lý từng khung hình
for i in range(len(image_paths_left)):
    # Lấy đường dẫn ảnh và dấu thời gian tương ứng

    image_pathl = image_paths_left[i]
    image_pathr = image_paths_right[i]


    # Đọc ảnh
    left = cv2.imread(image_pathl,cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(image_pathr,cv2.IMREAD_GRAYSCALE)
    if left is None and right is None:
        print(f"Không thể đọc file: {image_pathl} hoặc {image_pathr}")
        continue

    # -------------------------Extract feature point with ORB in grid
    
    kpl, desl, kpr, desr, matches_ste = match.compute_matches(left,right,True)
    # left = draw_keypoints(left, kpl, 6, 8)

    
    #---------------------------Triangulation

    point_3d_curr = triangulate_kitti_direct(matches_ste,kpl,kpr,P,P1)

    valid_mask = (point_3d_curr[:, 2] > 1.0) & (point_3d_curr[:, 2] < 100.0)
    point_3d_curr = point_3d_curr[valid_mask]
    # print(valid_mask)
    matches_ste = [match for i, match in enumerate(matches_ste) if valid_mask[i]]
    if len(point_3d_curr) < 30:
        continue

    #---------------------vẽ matches stereo
    img = cv2.drawMatches(left, kpl, right, kpr, matches_ste, None, 
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    points_3d.append(point_3d_curr)

    curr_kpt = []
    curr_des = []
    for m in matches_ste:
        curr_des.append(desl[m.queryIdx])
        curr_kpt.append(kpl[m.queryIdx])
    
    if prev_kpt == None or prev_des == None or len(points_3d) ==0:
        prev_kpt = curr_kpt
        prev_des = curr_des
        prev_img = left

        continue

    #----------------------------Tracking 
    matches_tracking= match.ComputeMatching(prev_img, left, prev_kpt, prev_des, curr_kpt, curr_des,
                                            episolarFilter=True,threshold=20, diparityFilter=False
                                            )

    
    kpt_tracking = np.float32([curr_kpt[m.trainIdx].pt for m in matches_tracking])
    point_3d_prev = np.float32([points_3d[len(points_3d)-2][m.queryIdx] for m in matches_tracking])

    img_tracking = cv2.drawMatches(prev_img, prev_kpt, left, curr_kpt, matches_tracking, None, 
                                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    prev_kpt = curr_kpt
    prev_des = curr_des
    prev_img = left


    if len(kpt_tracking)<10:
        # cv2.imshow("Frame Tracking", img_tracking)
        # cv2.imshow("stereo", img)
        # cv2.waitKey()
        continue

    #--------------------------estimate Pose

    success, rvec, tvec, inliers = cv2.solvePnPRansac(point_3d_prev, kpt_tracking, K, None,
                                                    iterationsCount=100, reprojectionError=3.0,
                                                    confidence=0.99)
    # print("Frame",i)
    # if not success or len(inliers) < 6:
    #     continue
    print("Frame",i)
    # Ground truth
    T_gt = gt_poses[i]               # pose camera wrt world
    gt_x, gt_z = T_gt[0,3], T_gt[2,3]
    cv2.circle(trajectory, (int(gt_x)+300, int(gt_z)+100), 1, (0,0,255), 2)

    # PnP pose
    R, _ = cv2.Rodrigues(rvec)
    T_p = np.eye(4)
    T_p[:3,:3] = R
    T_p[:3,3] = tvec.squeeze()

    # Cập nhật trajectory (camera wrt world)
    curr_pose = curr_pose @ np.linalg.inv(T_p)
    x, z = curr_pose[0,3], curr_pose[2,3]
    cv2.circle(trajectory, (int(x)+300, int(z)+100), 1, (0,255,0), 2)

    print("Frame",i)
    cv2.imshow("Trajectory", trajectory)
    cv2.imshow("Frame Tracking", img_tracking)
    cv2.imshow("stereo", img)

    # cv2.waitKey()

    if  cv2.waitKey(1) == 27:  # Nhấn 'Esc' để thoát
        break
cv2.destroyAllWindows()