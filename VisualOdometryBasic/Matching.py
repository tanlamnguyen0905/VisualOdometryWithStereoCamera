
import cv2 
from FilterMatch import FilterMatch
import numpy as np
class Matching:
    def __init__(self, totalFeature = 3000, FilterMatch = FilterMatch):
        # # bộ mô tả (orb, sift ...)
        self.descriptor = cv2.ORB_create(
                                nfeatures=max(1, totalFeature),
                                scaleFactor=1.2,
                                nlevels=8,
                                edgeThreshold=15,
                                firstLevel=0,
                                scoreType=cv2.ORB_HARRIS_SCORE,
                                patchSize=31,
                                fastThreshold=20
                            )
        # # bộ khớp 
        # self.matcher = matcher

        # key point
        self.kp_img1 = []
        self.kp_img2 = []
        self.des_img1 = []
        self.des_img2 = []

        # list các cặp key point
        self.matches = []

        # bộ lọc nhiểu
        self.filterMatch = FilterMatch()
        # số feature 
        self.totalFeature = totalFeature 
    def compute_matches(self,img1, img2, episolarFilter = True, threshold = 1, diparityFilter = True, gmsFilter = True):
        self.kp_img1, self.des_img1 = self.detect_bucketed_orb(img1,total_features = self.totalFeature)
        self.kp_img2, self.des_img2 = self.detect_bucketed_orb(img2,total_features = self.totalFeature)
        # print("số key point tìm được của stereo:", len(self.kp_img1),len(self.kp_img2))

        # self.kp_img1, self.des_img1 = self.extract_features_with_bucketing(img1,self.descriptor,self.totalFeature,6,8)
        # self.kp_img2, self.des_img2 = self.extract_features_with_bucketing(img2,self.descriptor,self.totalFeature,6,8)
        print("số key point tìm được của stereo:", len(self.kp_img1),len(self.kp_img2))
        self.matches = self.bruteForceMatcher(self.kp_img1, self.des_img1,
                                              self.kp_img2, self.des_img2,
                                              rate_matches=0.9)
        print("số key point match cơ bản của stereo : ",len(self.matches))
        if episolarFilter:
            self.matches,_ = self.filterMatch.filter_matches_by_epipolar_constraint(self.kp_img1, 
                                                                                  self.kp_img2, 
                                                                                  self.matches,threshold)

        # print(len(self.matches))
        if diparityFilter:
            self.matches,_ = self.filterMatch.filter_matches_by_disparity_constraint(self.kp_img1, 
                                                                                  self.kp_img2, 
                                                                                  self.matches)
        # print(len(self.matches))

        if gmsFilter:
            self.matches, _ = self.filterMatch.filter_matches_by_gms(img1,
                                                                  img2,
                                                                  self.kp_img1,
                                                                  self.kp_img2,
                                                                  self.matches)
        print("số key point sau khi lọc của stereo: ", len(self.matches))
        return self.kp_img1, self.des_img1, self.kp_img2, self.des_img2, self.matches
    def ComputeMatching(self,img1, img2,kp1,des1, kp2, des2,
                        episolarFilter = False, threshold=1, diparityFilter = True, gmsFilter = True):
        # print(type(kp1), type(des1), type(kp2), type(des2))
        # print(type(kp1[0]), type(des1[0]), type(kp2[0]), type(des2[0]))

        matches = self.bruteForceMatcher(kp1, des1, kp2, des2, rate_matches=0.9)
        print("số key point match cơ bản của mono: ",len(matches))
        
        if episolarFilter:
            matches,_ = self.filterMatch.filter_matches_by_epipolar_constraint(kp1,  kp2,matches,threshold)

        # print(len(self.matches))
        if diparityFilter:
            matches,_ = self.filterMatch.filter_matches_by_disparity_constraint(kp1,  kp2,matches)
        # print(len(self.matches))

        if gmsFilter:
            matches, _ = self.filterMatch.filter_matches_by_gms(img1,
                                                                img2,
                                                                kp1,  kp2,matches)
        print("số key point sau khi lọc của mono: ", len(matches))
        return matches
        
    def detect_bucketed_orb(self,gray, total_features, grid_rows=6, grid_cols=8, 
                       scale_factor=1.2, n_levels=8, edge_threshold=15,
                       fast_threshold=20, patch_size=31):
        """
        Phát hiện đặc trưng ORB với bucketing theo lưới cải tiến.
        """
        if gray is None or gray.size == 0:
            return [], None

        h, w = gray.shape
        if h < grid_rows or w < grid_cols:
            # Fallback cho ảnh quá nhỏ
            orb = cv2.ORB_create(nfeatures=total_features)
            kpts = orb.detect(gray, None)
            kpts, descs = orb.compute(gray, kpts)
            return kpts[:total_features] if kpts else [], descs
        
        cell_h = h // grid_rows
        cell_w = w // grid_cols
        
        # Phân phối đều features cho mỗi cell
        base_features_per_cell = total_features // (grid_rows * grid_cols)
        extra_features = total_features % (grid_rows * grid_cols)
        
        # Tạo ORB detector
        orb = cv2.ORB_create(
            nfeatures=max(1, total_features),
            scaleFactor=scale_factor,
            nlevels=n_levels,
            edgeThreshold=edge_threshold,
            firstLevel=0,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=patch_size,
            fastThreshold=fast_threshold
        )
        
        all_keypoints = []
        
        for r in range(grid_rows):
            for c in range(grid_cols):
                # Tính vùng ROI
                x0, y0 = c * cell_w, r * cell_h
                x1 = w if c == grid_cols - 1 else (c + 1) * cell_w
                y1 = h if r == grid_rows - 1 else (r + 1) * cell_h
                
                roi = gray[y0:y1, x0:x1]
                
                # Phát hiện keypoints trong ROI
                cell_kpts = orb.detect(roi, None)
                
                if len(cell_kpts) > 0:
                    # Điều chỉnh tọa độ về hệ tọa độ gốc
                    for kpt in cell_kpts:
                        kpt.pt = (kpt.pt[0] + x0, kpt.pt[1] + y0)
                    pad_point = 1 if extra_features > 0 else 0
                    target_features = base_features_per_cell + pad_point
                    
                    selected_kpts = cell_kpts[:target_features]
                    extra_features += ((target_features - len(selected_kpts)) - pad_point)
                    all_keypoints.extend(selected_kpts)
                else:
                    extra_features += base_features_per_cell
        
        # Tính descriptors cho tất cả keypoints
        if len(all_keypoints) > 0:
            all_keypoints, descriptors = orb.compute(gray, all_keypoints)
            # print(len(all_keypoints))
            return all_keypoints, descriptors
        else:
            return [], None
    from collections import defaultdict

    def extract_features_with_bucketing(
        self,
        gray,
        detector,
        total_features=3000,
        grid_rows=6,
        grid_cols=8,
        min_dist=4.0   # NMS trong từng ô (pixel)
    ):
        """
        Trích chọn đặc trưng với bucketing đều khắp ảnh.
        - Pha 1: mỗi ô lấy cùng một quota cơ bản.
        - Pha 2: phân phối phần dư theo vòng tròn (round-robin) trên các ô còn nhiều điểm tốt.
        - Có NMS trong từng ô để tránh điểm quá sát nhau.
        """
        h, w = gray.shape[:2]
        kps, descs = detector.detectAndCompute(gray, None)
        if not kps or descs is None or len(kps) == 0:
            return [], np.empty((0, 0), dtype=np.uint8)

        # Kích thước ô lưới
        cell_w = max(1, w // grid_cols)
        cell_h = max(1, h // grid_rows)

        # 2D buckets: [row][col]
        buckets = [[[] for _ in range(grid_cols)] for _ in range(grid_rows)]

        # Phân phối keypoints vào ô đúng theo (y->row, x->col)
        for idx, kp in enumerate(kps):
            j = int(min(kp.pt[0] // cell_w, grid_cols - 1))  # col theo x
            i = int(min(kp.pt[1] // cell_h, grid_rows - 1))  # row theo y
            buckets[i][j].append((kp, descs[idx]))

        # NMS trong từng bucket + sort theo response giảm dần
        def nms_bucket(items, radius):
            selected = []
            r2 = radius * radius
            for kp, d in sorted(items, key=lambda x: x[0].response, reverse=True):
                if all((kp.pt[0] - s.pt[0])**2 + (kp.pt[1] - s.pt[1])**2 >= r2 for s, _ in selected):
                    selected.append((kp, d))
            return selected

        for i in range(grid_rows):
            for j in range(grid_cols):
                buckets[i][j] = nms_bucket(buckets[i][j], min_dist)

        # Pha 1: quota cơ bản cho mỗi ô
        num_cells = grid_rows * grid_cols
        base_quota = total_features // num_cells
        remainder = total_features - base_quota * num_cells

        selected_kps, selected_descs = [], []

        # Lấy quota cơ bản
        leftovers = []  # (i, j, items còn lại)
        for i in range(grid_rows):
            for j in range(grid_cols):
                take = min(base_quota, len(buckets[i][j]))
                for kp, d in buckets[i][j][:take]:
                    selected_kps.append(kp)
                    selected_descs.append(d)
                remain = buckets[i][j][take:]
                if remain:
                    leftovers.append(((i, j), remain))

        # Pha 2: chia phần dư theo round-robin trên các ô còn nhiều ứng viên
        # (đảm bảo công bằng, ổn định)
        if remainder > 0 and leftovers:
            # sắp xếp ô theo số còn lại (nhiều -> ít) để ưu tiên vùng giàu đặc trưng
            leftovers.sort(key=lambda x: len(x[1]), reverse=True)

            ptr = [0] * len(leftovers)  # con trỏ từng ô
            idx = 0
            while remainder > 0 and any(ptr[k] < len(leftovers[k][1]) for k in range(len(leftovers))):
                (i, j), items = leftovers[idx]
                if ptr[idx] < len(items):
                    kp, d = items[ptr[idx]]
                    selected_kps.append(kp)
                    selected_descs.append(d)
                    ptr[idx] += 1
                    remainder -= 1
                    if remainder == 0:
                        break
                idx = (idx + 1) % len(leftovers)

        # Kết quả descriptors (vstack để đúng shape cho ORB/BRIEF/SIFT...)
        if selected_descs:
            selected_descs = np.vstack(selected_descs)
        else:
            # giữ đúng dtype/width nếu cần
            selected_descs = np.empty((0, descs.shape[1]), dtype=descs.dtype)

        return selected_kps, selected_descs

    def bruteForceMatcher(self,kpts1, des1, kpts2, des2, rate_matches=0.75):
        """Brute Force Matcher với BFMatcher"""
        if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
            return [], []
            
        # bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        # matches = bf.match(des1, des2)
        des1np = np.array(des1, dtype=np.uint8)
        des2np = np.array(des2, dtype=np.uint8)

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1np,des2np,k=2)
        
        # Apply ratio test
        good = []
        for m,n in matches:
            if m.distance < rate_matches*n.distance:
                good.append(m)
        
        # Sort by distance
        # matches = sorted(matches, key=lambda x: x.distance)
        
        # Lọc matches tốt (top rate_matches% và distance threshold)
        # good = matches[:max(1, int(len(matches) * rate_matches))]
        # if len(matches) > 10:
        #     distance_threshold = matches[int(len(matches) * rate_matches)].distance
        #     good = [m for m in matches if m.distance <= distance_threshold]
        # else:
        #     good = matches[:max(1, int(len(matches) * rate_matches))]

        return good


    # @totalFeature.setter
    # def totalFeature(self, value):
    #     if not value:
    #         raise ValueError("Tên không được để trống")
    #     self.totalFeature = value