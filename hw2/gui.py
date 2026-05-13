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
import torch
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import torchvision
from torchvision.models import resnet18,ResNet18_Weights
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.initData()
        
    def initData(self):
        self.path = "Q1_InferenceImages/000835.jpg"
        self.image=cv2.imread(self.path)
        model=torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
        num_classes_voc=21
        in_features=model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor.cls_score=torch.nn.Linear(in_features,num_classes_voc)
        model.roi_heads.box_predictor.bbox_pred=torch.nn.Linear(in_features,num_classes_voc*4)
        model.load_state_dict(torch.load("rcnn.pth"))
        self.model1=model.eval()
        
        model=resnet18()
        #model.requires_grad_(False)
        model.conv1=torch.nn.Conv2d(3,64,3,1,1)
        model.maxpool=torch.nn.Identity()
        model.fc=torch.nn.Linear(512,10)
        model.load_state_dict(torch.load("res.pth"))
        self.model2=model.eval()
    def initUI(self):
        self.setWindowTitle('Computer Vision and Deep Learning - Homework 2')
        
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Create left panel for controls (wider now)
        left_panel = QWidget()
        left_panel.setFixedWidth(1000)
        left_layout = QVBoxLayout(left_panel)
        
        # Title
        title = QLabel("Computer Vision and Deep Learning - Homework 2")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        left_layout.addWidget(title)
        
        # Create a grid layout for the 5 questions
        #grid_layout = QGridLayout()
        
        # Question 1: Camera Calibration
        q1_group = self.createQuestion1()
        q2_group = self.createQuestion2()
        load_layout = QHBoxLayout()
        btn_load_calibration = QPushButton("Load Image")
        btn_load_calibration.clicked.connect(self.loadImages)
        load_layout.addWidget(btn_load_calibration)
        main_layout.addLayout(load_layout)
        main_layout.addWidget(q1_group)
        main_layout.addWidget(q2_group)
        
            
    def loadImages(self):
        self.path,_ = QFileDialog.getOpenFileName(self,"Select image")
        self.image=cv2.imread(self.path)
        
    def createQuestion1(self):
        group = QGroupBox("")
        layout = QVBoxLayout(group)
                # Load images section

        
        # Load images section
        q1 = QHBoxLayout()
        
        q11show = QPushButton("show architecture")
        q11show.clicked.connect(lambda:print(self.model1))
        q1.addWidget(q11show)
        
        q12show = QPushButton("show loss")
        q12show.clicked.connect(lambda:cv2.imshow("rcnn_loss",cv2.imread("rcnn_loss.png")))
        q1.addWidget(q12show)
        
        q1i = QPushButton("inference")
        q1i.clicked.connect(self.inference1)
        q1.addWidget(q1i)
        
        layout.addLayout(q1)
        
        return group
    def inference1(self):
        image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB) 
        
        with torch.no_grad():
            predictions=self.model1((torch.tensor([image])/255).permute(0,3,1,2))
        
        print(max(predictions[0]['scores']))
        mask=predictions[0]['scores']>0.8
        pred_boxes = predictions[0]['boxes'][mask].numpy()
        pred_scores = predictions[0]['scores'][mask].numpy()
        pred_labels = predictions[0]['labels'][mask].numpy()
        classes = ['__background__',  
                       'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                       'bus', 'car', 'cat', 'chair', 'cow',
                       'diningtable', 'dog', 'horse', 'motorbike', 'person',
                       'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
        #image=self.image
        height, width = image.shape[:2]
        #print(image.shape[:2])
        color_iter=ColorIterator()
        for box, score, label in zip(pred_boxes, pred_scores, pred_labels):
        # Ensure coordinates are integers
            x1,y1,x2,y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width - 1, x2), min(height - 1, y2)
        
        # Get color for this class
            box_color = color_iter.get_color(int(label))
            image=cv2.rectangle(image, (x1, y1), (x2, y2),box_color,  thickness=4)
            label_text = f'{classes[label]}: {score:.2f}'
            font_scale=0.5
            font_thickness=1
        # Calculate text size and position
            (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            text_y = y1 - 5 if y1 - 5 > text_height else y1 + text_height
            image=cv2.putText(
                image, 
                label_text, 
                (x1, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, 
                (255, 255, 255),  # White text
                font_thickness, 
                cv2.LINE_AA
            )
            print((x1, text_y))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) 
        
        cv2.imshow("box",image)
                    
    def createQuestion2(self):
        group = QGroupBox("")
        layout = QVBoxLayout(group)
        
        # Load images section
        q1 = QHBoxLayout()
        
        q10show = QPushButton("show image")
        q10show.clicked.connect(lambda:cv2.imshow("image",cv2.resize(cv2.resize(self.image,(32,32)),(512,512))))
        q1.addWidget(q10show)
        
        q11show = QPushButton("show architecture")
        q11show.clicked.connect(lambda:print(self.model2))
        q1.addWidget(q11show)
        def show():
            cv2.imshow("res_loss",cv2.imread("res_loss.png"))
            cv2.imshow("res_acc",cv2.imread("res_acc.png"))
        q12show = QPushButton("show loss")
        q12show.clicked.connect(show)
        q1.addWidget(q12show)
        
        q1i = QPushButton("inference")
        q1i.clicked.connect(self.inference2)
        q1.addWidget(q1i)
        
        layout.addLayout(q1)
        
        return group
    def inference2(self):
        classes=['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
        image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB) 
        image=cv2.resize(image,(32,32))
        with torch.no_grad():
            pred=self.model2((torch.tensor([image])/255).permute(0,3,1,2))[0]
            pred=torch.nn.functional.softmax(pred,-1)
        i=torch.argmax(pred)
        if pred[i]>0.5:
            print(classes[i],pred[i])
        else:
            print("others",pred[i])
            
        plt.bar(classes,pred.numpy())
        plt.show(block=False)

class ColorIterator:
    """Cyclic color iterator for distinct bounding box colors"""
    def __init__(self, colormap_name='tab20'):
        self.cmap = cm.get_cmap(colormap_name)
        self.num_colors = 20  # tab20 has 20 distinct colors
        self.index = 0
        self.color_cache = {}  # Cache colors by class_id
        
    def get_color(self, class_id=None):
        """Get color for a class (cached) or next color in sequence"""
        if class_id is not None:
            if class_id not in self.color_cache:
                # Assign a color based on class_id modulo num_colors
                color_idx = class_id % self.num_colors
                rgba = self.cmap(color_idx)
                self.color_cache[class_id] = (
                    int(rgba[2] * 255),  # B
                    int(rgba[1] * 255),  # G
                    int(rgba[0] * 255)   # R
                )
            return self.color_cache[class_id]
        else:
            # Get next color in sequence
            rgba = self.cmap(self.index % self.num_colors)
            self.index += 1
            return (
                int(rgba[2] * 255),  # B
                int(rgba[1] * 255),  # G
                int(rgba[0] * 255)   # R
            )
            
def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.app=app
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()