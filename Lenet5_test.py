import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score





class LeNet5(nn.Module):
    def __init__(self, num_classes=4):
        super(LeNet5, self).__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(2),

            nn.Conv2d(6, 16, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(2),

            nn.Conv2d(16, 120, kernel_size=5),
            nn.Tanh()
        )

        self.classifier = nn.Sequential(
            nn.Linear(120 * 49 * 49, 84),
            nn.Tanh(),
            nn.Linear(84, num_classes)
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x




train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


data_root = r"C:\Users\차상은\OneDrive\Desktop\POC_Dataset"

train_dir = os.path.join(data_root, "Training")
test_dir = os.path.join(data_root, "Testing")

train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)

batch_size = 16
num_workers = 4

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)





def train_one_epoch(model, loader, optimizer, device):
    model.train()

    all_preds = []
    all_labels = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        optimizer.step()

        _, preds = outputs.max(1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    train_acc = accuracy_score(all_labels, all_preds)
    train_precision = precision_score(all_labels, all_preds, average="macro")
    train_recall = recall_score(all_labels, all_preds, average="macro")
    train_f1 = f1_score(all_labels, all_preds, average="macro")

    return train_acc, train_precision, train_recall, train_f1



def evaluate(model, loader, device):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = outputs.max(1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = accuracy_score(all_labels, all_preds)
    test_precision = precision_score(all_labels, all_preds, average="macro")
    test_recall = recall_score(all_labels, all_preds, average="macro")
    test_f1 = f1_score(all_labels, all_preds, average="macro")

    return test_acc, test_precision, test_recall, test_f1





device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = LeNet5(num_classes=4).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
best_f1 = 0.0

for epoch in range(num_epochs):
    print(f"\n======== Epoch {epoch+1}/{num_epochs} ========")

    
    train_acc, train_prec, train_rec, train_f1 = train_one_epoch(model, train_loader, optimizer, device)
    
    test_acc, test_prec, test_rec, test_f1 = evaluate(model, test_loader, device)

    print(f"Train ACC: {train_acc*100:.2f}% | PREC: {train_prec*100:.2f}% | REC: {train_rec*100:.2f}% | F1: {train_f1*100:.2f}%")
    print(f"Test  ACC: {test_acc*100:.2f}% | PREC: {test_prec*100:.2f}% | REC: {test_rec*100:.2f}% | F1: {test_f1*100:.2f}%")

 
    if test_f1 > best_f1:
        best_f1 = test_f1
        torch.save(model.state_dict(), "best_lenet5.pth")
        print(f">>> best model saved! (F1 = {best_f1*100:.2f}%)")

print("\nTraining Completed.")
print(f"최종 Best F1-score: {best_f1*100:.2f}%")
