
from gms_matcher import GmsMatcher
import numpy as np
class FilterMatch:
    def __init__(self):
        pass
    def filter_matches_by_gms(self,img1,img2,kp1,kp2,matches):
        if len(matches)<10:
            return [], []
        gms = GmsMatcher()
        valid_matches, error_matches = gms.compute_matches_upgrade(img1,img2,kp1,kp2,matches)
        return valid_matches, error_matches


        
    def filter_matches_by_epipolar_constraint(self,points_left, points_right, matches, threshold=1.0):
        """Lọc matches dựa trên epipolar constraint"""
        if len(matches) < 10:
            return [],[]
        
        valid_matches = []
        error_matches = []
        # Đối với rectified stereo images, các điểm tương ứng phải có cùng y-coordinate
        # print(matches)
        for m in matches:
            # Lấy tọa độ điểm
            left_pt = points_left[m.queryIdx].pt
            right_pt = points_right[m.trainIdx].pt
            
            # Tính sự khác biệt về tọa độ y
            y_diff = np.abs(left_pt[1] - right_pt[1])
            
            # Kiểm tra nếu thỏa mãn epipolar constraint
            if y_diff < threshold:
                valid_matches.append(m)
            else:
                error_matches.append(m)
        
        return valid_matches, error_matches
    def filter_matches_by_disparity_constraint(self,points_left, points_right, matches, 
                                            min_disparity=None, max_disparity=None):
        """Lọc matches dựa trên ràng buộc disparity"""
        if len(matches) < 10:
            return [],[]

        # Nếu không cung cấp min/max disparity, tự động ước tính
        # print(len(matches))
        if min_disparity is None or max_disparity is None:
            min_disparity, max_disparity = self.estimate_disparity_range(points_left, points_right, matches)
            # print(min_disparity,max_disparity)
        valid_matches = []
        error_matches = []
        for m in matches:
            # Lấy tọa độ điểm
            left_pt = points_left[m.queryIdx].pt
            right_pt = points_right[m.trainIdx].pt
            
            # Tính disparity (x_right - x_left)
            disparity = np.abs(left_pt[0] - right_pt[0])
            # Kiểm tra nếu thỏa mãn disparity constraint
            if (disparity >= min_disparity) and (disparity <= max_disparity):
                valid_matches.append(m)
            else:
                error_matches.append(m)
        
        return valid_matches, error_matches
    def estimate_disparity_range(self,points_left, points_right, matches, percentile_low=10, percentile_high=90):
        """Ước tính khoảng disparity hợp lý từ dữ liệu"""
        if len(matches) <10 :
            return 1, 50  # Default values
        
        disparities = []
        for m in matches:
            left_pt = points_left[m.queryIdx].pt
            right_pt = points_right[m.trainIdx].pt
            disparity = left_pt[0] - right_pt[0]  # disparity = x_right - x_left
            disparities.append(disparity)
            # print(disparity)
        
        # Lọc bỏ disparity âm (không hợp lệ)
        valid_disparities = [x for x in disparities if x > 0]
        if len(valid_disparities) == 0:
            return 1, 50
        
        min_disp = max(1, np.percentile(valid_disparities, percentile_low))
        max_disp = np.percentile(valid_disparities, percentile_high)
        
        return int(min_disp), int(max_disp)


