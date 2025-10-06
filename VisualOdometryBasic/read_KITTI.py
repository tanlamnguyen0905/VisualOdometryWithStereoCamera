import cv2
import numpy as np
import matplotlib.pyplot as plt

def read_calib_file(filepath):
    """Đọc file hiệu chỉnh camera với format chuẩn"""
    calib = {}
    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('P0') or line.startswith('P1'):
                    key, value = line.split(':', 1)
                    calib[key] = np.array([float(x) for x in value.split()]).reshape(3, 4)
        
        # Tính toán thông số
        fx = calib['P0'][0, 0]  # Focal length
        fy = calib['P0'][1, 1]  # Focal length Y
        cx = calib['P0'][0, 2]  # Principal point X
        cy = calib['P0'][1, 2]  # Principal point Y
        
        # Baseline: khoảng cách giữa 2 camera
        # P1[0,3] = -fx * baseline
        baseline = abs(calib['P1'][0, 3] / calib['P1'][0, 0])
        
        print(f"Camera parameters:")
        print(f"fx: {fx:.2f}, fy: {fy:.2f}")
        print(f"cx: {cx:.2f}, cy: {cy:.2f}")
        print(f"baseline: {baseline:.4f}")
        
        return fx, fy, cx, cy, baseline, calib['P0'], calib['P1']
    
    except Exception as e:
        print(f"Error reading calibration file: {e}")
        return None

