import torch
import torchvision
from torchvision.models import resnet18,ResNet18_Weights
import torchvision.transforms as T
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader,Subset

class CIFAR10PreloadedGPU(Dataset):
    def __init__(self, root, train=True, download=True, device="cuda"):
        ds = torchvision.datasets.CIFAR10(root=root, train=train, download=download)
        
        # Convert to tensor and pre-load to GPU
        self.data = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().to(device) / 255.0
        self.targets = torch.tensor(ds.targets).to(device)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]
def collate_fn(batch):
    x,y=zip(*batch)
    x=torch.stack(x)
    y=torch.tensor(y)
    return x,y
if __name__=='__main__':
    train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),          # Pad and random crop
    transforms.RandomHorizontalFlip(p=0.5),        # Random horizontal flip
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1), # Mild color jitter
    transforms.ToTensor()
    ])
    transform = transforms.Compose(
    [transforms.ToTensor()])
    #train_transform=transform
    ds=CIFAR10PreloadedGPU("data", download=True, train=True)
    train_dataset, test_dataset = train_test_split(ds, random_state=42, stratify=ds.targets.cpu().numpy())
    
    indices = list(range(len(ds)))
    train_indices, test_indices = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=ds.targets.cpu().numpy()
)
    train_dataset = torchvision.datasets.CIFAR10(
    "data", train=True, transform=train_transform
    )
    train_dataset = Subset(train_dataset, train_indices)
    pm=False
    trainloader=DataLoader(train_dataset,batch_size=512,shuffle=True,collate_fn=collate_fn,
    num_workers=0,  # Adjust based on your CPU cores
    pin_memory=pm)
    testloader=DataLoader(test_dataset,batch_size=2048,shuffle=True,collate_fn=collate_fn,
    num_workers=0,  # Adjust based on your CPU cores
    pin_memory=pm)
    weights=ResNet18_Weights.DEFAULT
    model=resnet18(weights)
    #model.requires_grad_(False)
    model.conv1=torch.nn.Conv2d(3,64,3,1,1)
    model.maxpool=torch.nn.Identity()
    model.fc=torch.nn.Linear(512,10)
    #model.fc.requires_grad_(True)
    print(model)
    #breakpoint()
    model.to("cuda")
    
    #breakpoint()
    initial_lr=0.0001
    optimizer=torch.optim.AdamW(model.parameters(),lr=initial_lr,weight_decay=1)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    criterion=torch.nn.CrossEntropyLoss()
    
    #def train(trainloader,model):
    ll=[]
    vll=[]
    acc=[]
    for epoch in range(20):
        l=[]
        l2=[]
        val_total=0
        val_correct=0
        model.train()
        for x,y in trainloader:
            pred=model(x.to("cuda"))
            loss=criterion(pred,y.cuda())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            l.append(loss.item())
        model.eval()
        for x,y in testloader:
            with torch.no_grad():
                pred=model(x.to("cuda"))
            loss=criterion(pred,y.cuda())
            _, predicted = pred.max(1)
            val_total += y.size(0)
            val_correct += predicted.eq(y.cuda()).sum().item()
            l2.append(loss.item())
        vloss=np.mean(l2)
        v=val_correct/val_total
        acc.append(v)
        scheduler.step(vloss)
        ll.append(np.mean(l))
        vll.append(vloss)
        print(epoch,ll[-1],vloss,v)
    plt.plot(ll)
    plt.plot(vll)
    plt.savefig("res_loss.png")
    plt.close()
    plt.plot(acc)
    plt.savefig("res_acc")
    plt.close()
    model.to("cpu")
    torch.save(model.state_dict(),"res.pth")