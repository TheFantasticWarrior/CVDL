import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QTextEdit, 
                             QFileDialog, QGroupBox, QMessageBox,
                             QLineEdit, QSpinBox, QGridLayout, QScrollArea)
from PyQt5.QtCore import Qt,QTimer
from PyQt5.QtGui import QPixmap, QImage, QFont

class ImageDisplayWindow(QMainWindow):
    """Separate window for displaying multiple images in a grid"""
    def __init__(self, title="Image Display"):
        super().__init__()
        self.setWindowTitle(title)
        self.setGeometry(200, 200, 1000, 800)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Create scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        self.grid_layout = QGridLayout(scroll_content)
        scroll.setWidget(scroll_content)
        
        layout.addWidget(scroll)
        
    def display_images(self, images, titles=None):
        """Display multiple images in a grid layout"""
        # Clear previous images
        for i in reversed(range(self.grid_layout.count())):
            self.grid_layout.itemAt(i).widget().setParent(None)
        
        # Calculate grid dimensions
        num_images = len(images)
        cols = min(3, num_images)  # Maximum 3 columns
        rows = (num_images + cols - 1) // cols
        
        for i, (img, title) in enumerate(zip(images, titles if titles else [f"Image {i+1}" for i in range(num_images)])):
            row = i // cols
            col = i % cols
            
            # Create image widget
            img_widget = QWidget()
            img_layout = QVBoxLayout(img_widget)
            
            # Image label
            img_label = QLabel()
            img_label.setAlignment(Qt.AlignCenter)
            img_label.setMinimumSize(300, 200)
            img_label.setStyleSheet("border: 1px solid gray;")
            
            # Convert and display image
            if len(img.shape) == 3:
                rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            scaled_pixmap = pixmap.scaled(300, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            img_label.setPixmap(scaled_pixmap)
            
            # Title label
            title_label = QLabel(title)
            title_label.setAlignment(Qt.AlignCenter)
            title_label.setStyleSheet("font-weight: bold;")
            
            img_layout.addWidget(title_label)
            img_layout.addWidget(img_label)
            
            self.grid_layout.addWidget(img_widget, row, col)
        
        self.show()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.initData()
        self.loadCalibrationImages("Dataset_CvDl_Hw1/Q1_Image")
        
    def initData(self):
        # Initialize variables to store loaded images and data
        self.images = []
        self.imgL = None
        self.imgR = None
        self.img1 = None
        self.img2 = None
        self.transform_img = None
        self.calibration_params = {}
        self.image_windows = []  # Keep track of open image windows
        
    def initUI(self):
        self.setWindowTitle('Computer Vision and Deep Learning - Homework 1')
        
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Create left panel for controls (wider now)
        left_panel = QWidget()
        left_panel.setFixedWidth(1000)
        left_layout = QVBoxLayout(left_panel)
        
        # Title
        title = QLabel("Computer Vision and Deep Learning - Homework 1")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        left_layout.addWidget(title)
        
        # Create a grid layout for the 5 questions
        grid_layout = QGridLayout()
        
        # Question 1: Camera Calibration
        q1_group = self.createQuestion1()
        grid_layout.addWidget(q1_group, 0, 0)
        
        # Question 2: Augmented Reality
        q2_group = self.createQuestion2()
        grid_layout.addWidget(q2_group, 0, 1)
        
        # Question 3: Stereo Disparity Map
        q3_group = self.createQuestion3()
        grid_layout.addWidget(q3_group, 1, 0)
        
        # Question 4: SIFT
        q4_group = self.createQuestion4()
        grid_layout.addWidget(q4_group, 1, 1)
        
        
        left_layout.addLayout(grid_layout)
        left_layout.addStretch()
        
        # Add panels to main layout
        main_layout.addWidget(left_panel)
        
    def createQuestion1(self):
        group = QGroupBox("1. Camera Calibration")
        layout = QVBoxLayout(group)
        
        # Load images section
        load_layout = QHBoxLayout()
        btn_load_calibration = QPushButton("Load Calibration Images")
        btn_load_calibration.clicked.connect(lambda:self.loadCalibrationImages(None))
        load_layout.addWidget(btn_load_calibration)
        
        
        layout.addLayout(load_layout)
        
        # Calibration tasks in a grid
        tasks_layout = QGridLayout()
        
        btn_corners = QPushButton("1.1 Find Corners")
        btn_corners.clicked.connect(self.findCorners)
        tasks_layout.addWidget(btn_corners, 0, 0)
        
        btn_intrinsic = QPushButton("1.2 Find Intrinsic")
        btn_intrinsic.clicked.connect(self.findIntrinsicMatrix)
        tasks_layout.addWidget(btn_intrinsic, 0, 1)
        
        btn_extrinsic = QPushButton("1.3 Find Extrinsic")
        btn_extrinsic.clicked.connect(self.findExtrinsicMatrix)
        tasks_layout.addWidget(btn_extrinsic, 1, 0)
        
        btn_distortion = QPushButton("1.4 Find Distortion")
        btn_distortion.clicked.connect(self.findDistortionMatrix)
        tasks_layout.addWidget(btn_distortion, 1, 1)
        
        btn_undistort = QPushButton("1.5 Show Result")
        btn_undistort.clicked.connect(self.showUndistortedResult)
        tasks_layout.addWidget(btn_undistort, 2, 0, 1, 2)
        
        layout.addLayout(tasks_layout)
        
        return group
    
    def createQuestion2(self):
        group = QGroupBox("2. Augmented Reality")
        layout = QVBoxLayout(group)
        
        # Load images section
        load_layout = QHBoxLayout()
        btn_load_ar = QPushButton("Load AR Images")
        btn_load_ar.clicked.connect(self.loadARImages)
        load_layout.addWidget(btn_load_ar)

        layout.addLayout(load_layout)
        
        # Text input for word
        text_layout = QHBoxLayout()
        text_layout.addWidget(QLabel("Word:"))
        self.word_input = QLineEdit()
        self.word_input.setPlaceholderText("Enter word (max 6 chars)")
        self.word_input.setMaximumWidth(150)
        text_layout.addWidget(self.word_input)
        text_layout.addStretch()
        
        layout.addLayout(text_layout)
        
        # AR tasks
        tasks_layout = QHBoxLayout()
        
        btn_words_board = QPushButton("2.1 Show on Board")
        btn_words_board.clicked.connect(lambda:self.showWordsOnBoard(True))
        tasks_layout.addWidget(btn_words_board)
        
        btn_words_vertical = QPushButton("2.2 Show Vertically")
        btn_words_vertical.clicked.connect(lambda:self.showWordsOnBoard(False))
        tasks_layout.addWidget(btn_words_vertical)
        
        layout.addLayout(tasks_layout)
        
        return group
    
    def createQuestion3(self):
        group = QGroupBox("3. Stereo Disparity Map")
        layout = QVBoxLayout(group)
        
        # Load images section
        load_layout = QHBoxLayout()
        btn_load_L = QPushButton("Load Image_L")
        btn_load_L.clicked.connect(self.loadLeftImage)
        load_layout.addWidget(btn_load_L)
        
        btn_load_R = QPushButton("Load Image_R")
        btn_load_R.clicked.connect(self.loadRightImage)
        load_layout.addWidget(btn_load_R)
        
        
        layout.addLayout(load_layout)
        
        # Stereo task
        btn_disparity = QPushButton("3.1 Stereo Disparity Map")
        btn_disparity.clicked.connect(self.computeDisparityMap)
        layout.addWidget(btn_disparity)
        
        return group
    
    def createQuestion4(self):
        group = QGroupBox("4. SIFT")
        layout = QVBoxLayout(group)
        
        # Load images section
        load_layout = QHBoxLayout()
        btn_load_img1 = QPushButton("Load Image 1")
        btn_load_img1.clicked.connect(self.loadImage1)
        load_layout.addWidget(btn_load_img1)
        
        btn_load_img2 = QPushButton("Load Image 2")
        btn_load_img2.clicked.connect(self.loadImage2)
        load_layout.addWidget(btn_load_img2)

        layout.addLayout(load_layout)
        
        # SIFT tasks
        tasks_layout = QHBoxLayout()
        
        btn_keypoints = QPushButton("4.1 Keypoints")
        btn_keypoints.clicked.connect(self.showKeypoints)
        tasks_layout.addWidget(btn_keypoints)
        
        btn_matched = QPushButton("4.2 Matched Keypoints")
        btn_matched.clicked.connect(self.showMatchedKeypoints)
        tasks_layout.addWidget(btn_matched)
        
        layout.addLayout(tasks_layout)
        
        return group
        # Image loading methods
    def loadCalibrationImages(self,folder_path=None):
        if folder_path is None:
            folder_path = QFileDialog.getExistingDirectory(self, "Select Calibration Images Folder")
        if folder_path:
            image_extensions = ('.bmp', '.jpg', '.jpeg', '.png', '.tiff', '.tif')
            self.images = []
            for file in sorted(os.listdir(folder_path)):
                if file.lower().endswith(image_extensions):
                    img_path = os.path.join(folder_path, file)
                    self.images.append(cv2.imread(img_path,cv2.IMREAD_GRAYSCALE))

    def loadARImages(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select AR Images Folder")
        if folder_path:
            image_extensions = ('.bmp', '.jpg', '.jpeg', '.png', '.tiff', '.tif')
            self.images = []
            for file in sorted(os.listdir(folder_path)):
                if file.lower().endswith(image_extensions):
                    img_path = os.path.join(folder_path, file)
                    self.images.append(img_path)
    def loadLeftImage(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Left Image")
        if file_path:
            self.imgL = cv2.imread(file_path)
    def loadRightImage(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Right Image")
        if file_path:
                self.imgR = cv2.imread(file_path)
    def loadImage1(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image 1")
        if file_path:
            self.img1 = cv2.imread(file_path)

    def loadImage2(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image 2")
        if file_path:
            self.img2 = cv2.imread(file_path)

    # Task implementation methods
    def findCorners(self):
        if not self.images:
            QMessageBox.warning(self, "No Images", "Please load calibration images first.")
            return
        print("=== Corner Detection Results ===")
        
        # Process all images and display results
        processed_images = []
        titles = []
        self.imagepoints=[]
        
        for i, img in enumerate(self.images[:15]):  # Process up to 15 images
            if img is not None:
                ret, corners = cv2.findChessboardCorners(img, (11,8))
                corners = cv2.cornerSubPix(img, corners, (5,5), (-1,-1), (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 30, 0.001)) 
                nimg=cv2.drawChessboardCorners(img.copy(),(11,8),corners,ret)
                processed_images.append(nimg)
                cv2.imshow(f"Corners {i+1}",nimg)
                self.imagepoints.append(corners)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def findIntrinsicMatrix(self):
        if not self.images:
            QMessageBox.warning(self, "No Images", "Please load calibration images first.")
            return
        objp = np.zeros((11 * 8, 3), np.float32)
        objp[:, :2] = np.mgrid[0:11, 0:8].T.reshape(-1, 2) * 0.02
                # Process all images and display results
        
        try:
            _,ins, dist, rvec, tvec=cv2.calibrateCamera([objp for _ in range(15)], self.imagepoints, (2048,2048),None,None)
            self.ins=ins
            self.dist=dist
            self.rvec=rvec
            self.tvec=tvec
            print(ins)
        except:
            QApplication.instance().quit()
            import traceback;traceback.print_exc();import pdb;
            QTimer.singleShot(0,lambda:pdb.post_mortem())
            raise 
    def findExtrinsicMatrix(self):
        if not self.images:
            QMessageBox.warning(self, "No Images", "Please load calibration images first.")
            return
        for i in range(15):
            rotation_matrix = cv2.Rodrigues(self.rvec[i])[0]
            extrinsic_matrix = np.hstack([rotation_matrix , self.tvec[i]])

            print(i,extrinsic_matrix,"\n")
    def findDistortionMatrix(self):
        if not self.images:
            QMessageBox.warning(self, "No Images", "Please load calibration images first.")
            return
        print(self.dist)

    def showUndistortedResult(self):
        if not self.images:
            QMessageBox.warning(self, "No Images", "Please load calibration images first.")
            return
        
        print("=== Undistorted Result ===")
        
        # Process all images and display results
        
        for i, img in enumerate(self.images[:15]):  # Process up to 15 images
            if img is not None:
                undistorted=cv2.undistort(img,self.ins,self.dist,None,self.ins)
                comparison = np.hstack([img, undistorted])
                comparison=cv2.resize(comparison,(800,400))
                cv2.imshow(f"Undistorted {i+1}",comparison)
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def showWordsOnBoard(self,flat=False):
        if not self.images:
            QMessageBox.warning(self, "No Images", "Please load AR images first.")
            return
        file='alphabet_db_onboard.txt' if flat else 'alphabet_db_vertical.txt'
        fs = cv2.FileStorage("Dataset_CvDl_Hw1/Q2_Image/Q2_db/"+file, cv2.FILE_STORAGE_READ)
        def charPoints(x):return fs.getNode(x).mat()
        word = self.word_input.text().strip()[:6].upper()
        if not word:
            QMessageBox.warning(self, "No Word", "Please enter a word to display.")
            return
        
        print(f"=== AR On Board: {word} ===")
        
        # Process all images and display results
        processed_images = []
        titles = []
        corners=[]
        objp = np.zeros((11 * 8, 3), np.float32)
        objp[:, :2] = np.mgrid[0:11, 0:8].T.reshape(-1, 2)
        for i, img_path in enumerate(self.images):
            img = cv2.imread(img_path)
            if img is not None:
                # Add text to simulate AR
                h, w = img.shape[:2]
                ret, corner = cv2.findChessboardCorners(img, (11,8))
                corners.append(corner)
        _,ins, dist, rvec, tvec=cv2.calibrateCamera ([objp for _ in range(5)], corners, (w, h),None,None)
        for j, img_path in enumerate(self.images):
            img = cv2.imread(img_path)
            if img is not None:

                for i,x in enumerate(word):
                    points=charPoints(x)
                    offset_x = 7- (i % 3) * 3
                    offset_y = 5-(i // 3) * 5
                    points_offset = points + [offset_x, offset_y, 0]
                    points_flat = points_offset.reshape(-1, 3).astype(np.float32)

                    # Project points for the j-th image
                    newCharPoints, _ = cv2.projectPoints(points_flat, rvec[j], tvec[j], ins, dist)
                    # newCharPoints shape: (n_lines*2, 1, 2)

                    # Reshape to (n_lines, 2, 2) for drawing lines
                    newCharPoints = newCharPoints.reshape(-1, 2, 2).astype(int)

                    # Draw lines
                    for line in newCharPoints:
                        pt1 = tuple(line[0])
                        pt2 = tuple(line[1])
                        cv2.line(img, pt1, pt2, (0, 255, 0), 3) 
        
            h,w=img.shape[:2]
            img=cv2.resize(img,(1080*h//w,int(1080)))
            cv2.imshow(str(j),img)
            cv2.waitKey(1000)
            cv2.destroyAllWindows()
    def computeDisparityMap(self):
        if self.imgL is None or self.imgR is None:
            QMessageBox.warning(self, "Missing Images", "Please load both left and right images.")
            return
        
        print("=== Stereo Disparity Map ===")
        # For demonstration, create a simulated disparity map
        if self.imgL is not None and self.imgR is not None:
            # Convert to grayscale
            grayL = cv2.cvtColor(self.imgL, cv2.COLOR_BGR2GRAY)
            grayR = cv2.cvtColor(self.imgR, cv2.COLOR_BGR2GRAY)
            
            # Create stereo matcher
            stereo = cv2.StereoBM.create(
                numDisparities=432,
                blockSize=25
            )
            
            # Compute disparity
            disparity = stereo.compute(grayL, grayR)
            
            # Normalize for display
            disparity_normalized = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
            disparity_normalized = np.uint8(disparity_normalized)
            
            # Display both original images and disparity map
            images = [self.imgL, self.imgR, disparity_normalized]
            titles = ["Left Image", "Right Image", "Disparity Map"]
            
            window = ImageDisplayWindow("Stereo Disparity Results")
            window.display_images(images, titles)
            self.image_windows.append(window)

    def showKeypoints(self):
        if self.img1 is None:
            QMessageBox.warning(self, "No Image", "Please load Image 1 first.")
            return
        
        print("=== SIFT Keypoints ===")
        # Create SIFT detector
        sift = cv2.SIFT_create()
        gray = cv2.cvtColor(self.img1, cv2.COLOR_BGR2GRAY)
        
        # Detect keypoints and descriptors
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        self.sift=[keypoints,descriptors]
        # Draw keypoints
        img_with_keypoints = cv2.drawKeypoints(self.img1, keypoints, None, color=(0, 255, 0), flags=0)
        
        # Display original and keypoints image
        images = [self.img1, img_with_keypoints]
        titles = ["Original Image", f"SIFT Keypoints ({len(keypoints)} points)"]
        
        window = ImageDisplayWindow("SIFT Keypoints")
        window.display_images(images, titles)
        self.image_windows.append(window)
        
        print(f"Found {len(keypoints)} keypoints")

    def showMatchedKeypoints(self):
        if self.img1 is None or self.img2 is None:
            QMessageBox.warning(self, "Missing Images", "Please load both Image 1 and Image 2.")
            return
        
        print("=== Matched Keypoints ===")
        # Create SIFT detector
        sift = cv2.SIFT_create()
        
        # Detect keypoints and descriptors for both images
        gray1 = cv2.cvtColor(self.img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(self.img2, cv2.COLOR_BGR2GRAY)
        
        keypoints1, descriptors1 = self.sift
        keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
        
        # Match keypoints
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)
        
        # Apply ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
        
        # Draw matches
        img_matches = cv2.drawMatches(self.img1, keypoints1, self.img2, keypoints2, 
                                    good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        h,w=img_matches.shape[:2]
        img_matches=cv2.resize(img_matches,(1920,1920*h//w))
        
        cv2.imshow("Matched Keypoints",img_matches)
        print(f"Found {len(good_matches)} good matches")
    def displayImage(self, img, title=""):
        """Convert OpenCV image to QPixmap and display in the image label"""
        if img is None:
            return
        
        # Convert BGR to RGB
        if len(img.shape) == 3:
            rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        # Get image dimensions
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        
        # Convert to QImage
        q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale image to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self.image_label.width(), 
            self.image_label.height(),
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.app=app
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()