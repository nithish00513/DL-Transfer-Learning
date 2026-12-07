# DL- Developing a Neural Network Classification Model using Transfer Learning

## AIM
To develop an image classification model using transfer learning with VGG19 architecture for the given dataset.

## Problem Statement and Dataset
To classify chip images as defect or notdefect using a pretrained VGG19 model with transfer learning.

## Neural network model:
<img width="1122" height="865" alt="image" src="https://github.com/user-attachments/assets/be02701a-255e-4a75-bc47-32c0f6bf99e7" />

## DESIGN STEPS

### Step 1: 
Load the chip image dataset from Google Drive and organize it into train and test folders.

### Step 2:
Preprocess the images by resizing, converting to tensor, and normalizing them for VGG19.

### Step 3: 
Load the pretrained VGG19 model and modify its final layer for binary classification.

### Step 4:
Freeze selected layers and define the loss function and optimizer.

### Step 5:
Train the model using the training dataset and validate it using the test dataset.

### Step 6: 
Evaluate and predict results using accuracy, confusion matrix, classification report, and sample image prediction.


## PROGRAM

### Name:Ragul M

### Register Number: 212224100048

# Load Pretrained Model and Modify for Transfer Learning
```
from torchvision.models import VGG19_Weights
model=models.vgg19(weights=VGG19_Weights.DEFAULT)
```

# Modify the final fully connected layer to match the dataset classes
```
model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,1)
```


# Include the Loss function and optimizer
```

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(),lr=0.001)
```

# Train the model
```
def train_model(model, train_loader,test_loader,num_epochs=10):
    # Write your code here
    train_losses=[]
    val_losses=[]
    model.train()
    for epoch in range(num_epochs):
      running_loss=0.0
      for images,labels in train_loader:
        images,labels=images.to(device),labels.to(device)
        optimizer.zero_grad()
        outputs=model(images)
        loss=criterion(outputs,labels.unsqueeze(1).float())


        loss.backward()
        optimizer.step()
        running_loss+=loss.item()

      train_losses.append(running_loss/len(train_loader))


        # Compute validation loss
        # Write your code here
      model.eval()
      val_loss=0.0
      with torch.no_grad():
        for images,labels in test_loader:
          images,labels=images.to(device),labels.to(device)
          outputs=model(images)
          loss=criterion(outputs,labels.unsqueeze(1).float())
          val_loss+=loss.item()

      val_losses.append(val_loss/len(test_loader))
      model.train()


    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_losses[-1]:.4f}, Validation Loss: {val_losses[-1]:.4f}')

    # Plot training and validation loss
    print("Name:  Nithish kumar s ")
    print("Register Number: 212224230190    ")
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss', marker='o')
    plt.plot(range(1, num_epochs + 1), val_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.show()

```

### OUTPUT

## Training Loss, Validation Loss Vs Iteration Plot
<img width="1061" height="760" alt="Screenshot 2026-05-21 082307" src="https://github.com/user-attachments/assets/26334eb4-9ed2-4452-a697-c65275dc7496" />



## Confusion Matrix
<img width="1011" height="756" alt="Screenshot 2026-05-21 082419" src="https://github.com/user-attachments/assets/a294b370-64ee-44e7-a8fc-c2660a0b7ecb" />




## Classification Report

<img width="748" height="246" alt="image" src="https://github.com/user-attachments/assets/f5538a59-69f0-4ab3-9f39-38b8893bda9f" />

### New Sample Data Prediction

<img width="490" height="457" alt="image" src="https://github.com/user-attachments/assets/66edfb8e-094c-4006-846c-f931f28481a6" />

<img width="540" height="468" alt="image" src="https://github.com/user-attachments/assets/b8bc06ed-deac-475e-8cf1-f772ecad6bb2" />

## RESULT
Thus the program to developing a Neural Network Classification Model using Transfer Learning was executed successfully.
