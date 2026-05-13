import torch
import torchvision
from torchvision.datasets import VOCDetection
from torch.utils.data import DataLoader,Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights,fasterrcnn_resnet50_fpn
import torchvision.transforms as T
import numpy as np
import matplotlib.pyplot as plt
device="cuda"
class VOCDatasetWrapper(Dataset):
    def __init__(self, voc_dataset, transform=None):
        """
        包装 torchvision 的 VOCDetection 数据集，适配 Faster R-CNN
        
        Args:
            voc_dataset: 已创建的 VOCDetection 对象
            transform (callable, optional): 图像变换
        """
        self.voc_dataset = voc_dataset
        self.transform = transform
        
        
        self.classes = ['__background__',  
                       'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                       'bus', 'car', 'cat', 'chair', 'cow',
                       'diningtable', 'dog', 'horse', 'motorbike', 'person',
                       'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
        
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
    
    def __len__(self):
        return len(self.voc_dataset)
    
    def __getitem__(self, idx):
        
        image, annotation = self.voc_dataset[idx]
        
        boxes = []
        labels = []
        
        if 'annotation' in annotation:
            annotation = annotation['annotation']
        
        if 'size' in annotation:
            size = annotation['size']
            width = int(size['width'])
            height = int(size['height'])
        
        
        objects = annotation.get('object', [])
        if isinstance(objects, dict):
            
            objects = [objects]
        
        for obj in objects:
            
            cls_name = obj.get('name', '')
            if not cls_name:
                continue
            
            if cls_name not in self.class_to_idx:
                continue  
            
            bbox = obj.get('bndbox', {})
            if not bbox:
                continue
            
            try:
                xmin = float(bbox.get('xmin', 0))
                ymin = float(bbox.get('ymin', 0))
                xmax = float(bbox.get('xmax', 0))
                ymax = float(bbox.get('ymax', 0))
                
                
                if xmin >= xmax or ymin >= ymax:
                    continue
                    
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(self.class_to_idx[cls_name])
            except (ValueError, TypeError):
                continue
        
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        
        
        target = {
            'boxes': boxes.to(device),
            'labels': labels.to(device),
            'image_id': torch.tensor([idx]),
            'area': (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.tensor([]),
            'iscrowd': torch.zeros((len(boxes),), dtype=torch.int64)
        }
        
        
        if self.transform:
            image = self.transform(image)
        else:
            
            image =T.ToTensor()(image).to(device)
        
        return image, target
def collate_fn(batch):
    return tuple(zip(*batch))
def inference(model,image=None):
    import cv2
    if image is None:
        image=cv2.imread("Q1_InferenceImages/000835.jpg")
        image=cv2.imread("data/VOCtrainval_06-Nov-2007/VOCdevkit/VOC2007/JPEGImages/000012.jpg")
    model.eval().cpu()
    with torch.no_grad():
        predictions=model((torch.tensor([image])/255).swapaxes(1,3))

    model.train().cuda()
    print(predictions)
    
    mask=predictions[0]['scores']>0.05
    pred_boxes = predictions[0]['boxes'][mask].numpy()
    pred_scores = predictions[0]['scores'][mask].numpy()
    pred_labels = predictions[0]['labels'][mask].numpy()
    classes = ['__background__',  
                    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                    'bus', 'car', 'cat', 'chair', 'cow',
                    'diningtable', 'dog', 'horse', 'motorbike', 'person',
                    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
    height, width = image.shape[:2]
    #print(image.shape[:2])
    for box, score, label in zip(pred_boxes, pred_scores, pred_labels):
    # Ensure coordinates are integers
        y1,x1,y2, x2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        #print(box)
    # Get color for this class
        #breakpoint()
        cv2.rectangle(image, (x1, y1), (x2, y2),(0,255,0),  thickness=4)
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
        #print((x1, text_y))
    return image
if __name__=='__main__':
    #model = torchvision.models.detection.fasterrcnn_resnet50_fpn (num_classes=21) 
    root="data/VOCtrainval_06-Nov-2007"
    voc1=VOCDetection(root,year="2007",image_set="trainval",download=False)
    voc = VOCDatasetWrapper(voc1,transform=None)
    #breakpoint()
    trainloader=DataLoader(voc,batch_size=2,shuffle=True,collate_fn=collate_fn)
    weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn(weights=weights,num_classes=len(weights.meta["categories"]))
    
    model.requires_grad_(True)
    num_classes_voc=21
    in_features=model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor.cls_score=torch.nn.Linear(in_features,num_classes_voc)
    model.roi_heads.box_predictor.bbox_pred=torch.nn.Linear(in_features,num_classes_voc*4)
    model.load_state_dict(torch.load("rcnn.pth"))
    
    model.roi_heads.requires_grad_(True)
    #print(model)
    model.to(device)
    
    #breakpoint()
    initial_lr=0.0001
    optimizer=torch.optim.SGD(model.parameters(),lr=initial_lr,momentum=0.9,weight_decay=0.0005)
    #optimizer=torch.optim.SGD(model.roi_heads.box_predictor.parameters(),lr=initial_lr,momentum=0.9,weight_decay=5e-4)
    #scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor =0.8,patience=len(trainloader)//10)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,initial_lr,epochs=20,steps_per_epoch=len(trainloader))
    #def train(trainloader,model):
    ll=[]
    for epoch in range(20):
        l=[]
        for i,(x,y) in enumerate(trainloader):
            loss=torch.stack(tuple(model(x,y).values())).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            l.append(loss.item())
            if (i+1)%100==0:
                print(np.mean(l))
        plt.imshow(inference(model))
        plt.savefig(f"out/{epoch}_{i}.png")
        train_loss=np.mean(l)
        ll.append(train_loss)
        print(epoch,train_loss,scheduler.get_last_lr())
    plt.close()
    plt.plot(ll)
    plt.savefig("rcnn_loss.png")
    model.to("cpu")
    torch.save(model.state_dict(),"rcnn2.pth")