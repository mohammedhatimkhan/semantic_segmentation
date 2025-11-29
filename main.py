import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torch import optim

from src.data.data_loader import Potsdam_data,val_transform,train_transform
from src.data.mask_making import label_making
from src.models.unet.unet import UNET
import src.models.unet.train_model as t_model




images , labels = label_making()

total_X_train, X_test, total_y_train, y_test = train_test_split(images, labels, test_size=0.1, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(total_X_train, total_y_train, test_size=0.1, random_state=42)

train_ds = Potsdam_data(X_train, y_train, tranform=train_transform())
valid_ds = Potsdam_data(X_val, y_val, tranform=val_transform() )

BATCH_SIZE = 32

train_loader = DataLoader(train_ds,
                          batch_size=BATCH_SIZE,
                          shuffle = True,
                          )
val_loader = DataLoader(valid_ds,
                          batch_size=BATCH_SIZE
                          )
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY = True if DEVICE == "cuda" else False

model = UNET()
optimizer = optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()             #nn.BCEWithLogitsLoss()
model = model.to(DEVICE)


t_model.train(model,train_loader,val_loader,optimizer,criterion,epochs=50, device=DEVICE)