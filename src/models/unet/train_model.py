# # import torch

# # from tqdm.auto import tqdm
# # from typing import Dict, List, Tuple

# # def train_step(model: torch.nn.Module, 
# #                dataloader: torch.utils.data.DataLoader, 
# #                loss_fn: torch.nn.Module, 
# #                optimizer: torch.optim.Optimizer,
# #                device: torch.device) -> Tuple[float, float]:
# #   """Trains a PyTorch model for a single epoch.

# #   Turns a target PyTorch model to training mode and then
# #   runs through all of the required training steps (forward
# #   pass, loss calculation, optimizer step).

# #   Args:
# #     model: A PyTorch model to be trained.
# #     dataloader: A DataLoader instance for the model to be trained on.
# #     loss_fn: A PyTorch loss function to minimize.
# #     optimizer: A PyTorch optimizer to help minimize the loss function.
# #     device: A target device to compute on (e.g. "cuda" or "cpu").

# #   Returns:
# #     A tuple of training loss and training accuracy metrics.
# #     In the form (train_loss, train_accuracy). For example:

# #     (0.1112, 0.8743)
# #   """
# #   # Put model in train mode
# #   model.train()

# #   # Setup train loss and train accuracy values
# #   train_loss, train_acc = 0, 0

# #   # Loop through data loader data batches
# #   for batch, (X, y) in enumerate(dataloader):
# #       # Send data to target device
# #       X, y = X.to(device), y.to(device)

# #       # 1. Forward pass
# #       y_pred = model(X)

# #       # 2. Calculate  and accumulate loss
# #       loss = loss_fn(y_pred, y)
# #       train_loss += loss.item() 

# #       # 3. Optimizer zero grad
# #       optimizer.zero_grad()

# #       # 4. Loss backward
# #       loss.backward()

# #       # 5. Optimizer step
# #       optimizer.step()

# #       # Calculate and accumulate accuracy metric across all batches
# #       y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
# #       train_acc += (y_pred_class == y).sum().item()/len(y_pred)

# #   # Adjust metrics to get average loss and accuracy per batch 
# #   train_loss = train_loss / len(dataloader)
# #   train_acc = train_acc / len(dataloader)
# #   return train_loss, train_acc

# # def test_step(model: torch.nn.Module, 
# #               dataloader: torch.utils.data.DataLoader, 
# #               loss_fn: torch.nn.Module,
# #               device: torch.device) -> Tuple[float, float]:
# #   """Tests a PyTorch model for a single epoch.

# #   Turns a target PyTorch model to "eval" mode and then performs
# #   a forward pass on a testing dataset.

# #   Args:
# #     model: A PyTorch model to be tested.
# #     dataloader: A DataLoader instance for the model to be tested on.
# #     loss_fn: A PyTorch loss function to calculate loss on the test data.
# #     device: A target device to compute on (e.g. "cuda" or "cpu").

# #   Returns:
# #     A tuple of testing loss and testing accuracy metrics.
# #     In the form (test_loss, test_accuracy). For example:

# #     (0.0223, 0.8985)
# #   """
# #   # Put model in eval mode
# #   model.eval() 

# #   # Setup test loss and test accuracy values
# #   test_loss, test_acc = 0, 0

# #   # Turn on inference context manager
# #   with torch.inference_mode():
# #       # Loop through DataLoader batches
# #       for batch, (X, y) in enumerate(dataloader):
# #           # Send data to target device
# #           X, y = X.to(device), y.to(device)

# #           # 1. Forward pass
# #           test_pred_logits = model(X)

# #           # 2. Calculate and accumulate loss
# #           loss = loss_fn(test_pred_logits, y)
# #           test_loss += loss.item()

# #           # Calculate and accumulate accuracy
# #           test_pred_labels = test_pred_logits.argmax(dim=1)
# #           test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))

# #   # Adjust metrics to get average loss and accuracy per batch 
# #   test_loss = test_loss / len(dataloader)
# #   test_acc = test_acc / len(dataloader)
# #   return test_loss, test_acc

# # def train(model: torch.nn.Module, 
# #           train_dataloader: torch.utils.data.DataLoader, 
# #           test_dataloader: torch.utils.data.DataLoader, 
# #           optimizer: torch.optim.Optimizer,
# #           loss_fn: torch.nn.Module,
# #           epochs: int,
# #           device: torch.device) -> Dict[str, List]:
# #   """Trains and tests a PyTorch model.

# #   Passes a target PyTorch models through train_step() and test_step()
# #   functions for a number of epochs, training and testing the model
# #   in the same epoch loop.

# #   Calculates, prints and stores evaluation metrics throughout.

# #   Args:
# #     model: A PyTorch model to be trained and tested.
# #     train_dataloader: A DataLoader instance for the model to be trained on.
# #     test_dataloader: A DataLoader instance for the model to be tested on.
# #     optimizer: A PyTorch optimizer to help minimize the loss function.
# #     loss_fn: A PyTorch loss function to calculate loss on both datasets.
# #     epochs: An integer indicating how many epochs to train for.
# #     device: A target device to compute on (e.g. "cuda" or "cpu").

# #   Returns:
# #     A dictionary of training and testing loss as well as training and
# #     testing accuracy metrics. Each metric has a value in a list for 
# #     each epoch.
# #     In the form: {train_loss: [...],
# #                   train_acc: [...],
# #                   test_loss: [...],
# #                   test_acc: [...]} 
# #     For example if training for epochs=2: 
# #                  {train_loss: [2.0616, 1.0537],
# #                   train_acc: [0.3945, 0.3945],
# #                   test_loss: [1.2641, 1.5706],
# #                   test_acc: [0.3400, 0.2973]} 
# #   """
# #   # Create empty results dictionary
# #   results = {"train_loss": [],
# #       "train_acc": [],
# #       "test_loss": [],
# #       "test_acc": []
# #   }

# #   # Loop through training and testing steps for a number of epochs
# #   for epoch in tqdm(range(epochs)):
# #       train_loss, train_acc = train_step(model=model,
# #                                           dataloader=train_dataloader,
# #                                           loss_fn=loss_fn,
# #                                           optimizer=optimizer,
# #                                           device=device)
# #       test_loss, test_acc = test_step(model=model,
# #           dataloader=test_dataloader,
# #           loss_fn=loss_fn,
# #           device=device)

# #       # Print out what's happening
# #       print(
# #           f"Epoch: {epoch+1} | "
# #           f"train_loss: {train_loss:.4f} | "
# #           f"train_acc: {train_acc:.4f} | "
# #           f"test_loss: {test_loss:.4f} | "
# #           f"test_acc: {test_acc:.4f}"
# #       )

# #       # Update results dictionary
# #       results["train_loss"].append(train_loss)
# #       results["train_acc"].append(train_acc)
# #       results["test_loss"].append(test_loss)
# #       results["test_acc"].append(test_acc)

# #   # Return the filled results at the end of the epochs
# #   return results

# import torch
# from tqdm.auto import tqdm
# from typing import Dict, List, Tuple

# def train_step(model: torch.nn.Module, 
#                dataloader: torch.utils.data.DataLoader, 
#                loss_fn: torch.nn.Module, 
#                optimizer: torch.optim.Optimizer,
#                device: torch.device) -> Tuple[float, float]:
#     model.train()
#     train_loss, train_acc = 0.0, 0.0

#     for batch, (X, y) in enumerate(dataloader):
#         # print(X.shape, y.shape)
#         X, y = X.to(device), y.to(device)

#         # Forward pass
#         y_pred = model(X)  # Shape: [B, C, H, W]

#         # Compute loss
#         loss = loss_fn(y_pred, y)  # y: [B, H, W]
#         train_loss += loss.item()

#         # Backprop
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         # Predictions and Accuracy
#         # y_pred_class = y_pred.argmax(dim=1)  # [B, H, W]
#         correct = (y_pred == y).float().sum()
#         total = torch.numel(y)
#         train_acc += correct / total

#     train_loss /= len(dataloader)
#     train_acc /= len(dataloader)
#     return train_loss, train_acc.item()

# def test_step(model: torch.nn.Module, 
#               dataloader: torch.utils.data.DataLoader, 
#               loss_fn: torch.nn.Module,
#               device: torch.device) -> Tuple[float, float]:
#     model.eval()
#     test_loss, test_acc = 0.0, 0.0

#     with torch.inference_mode():
#         for batch, (X, y) in enumerate(dataloader):
#             X, y = X.to(device), y.to(device)

#             y_pred = model(X)  # [B, C, H, W]
#             loss = loss_fn(y_pred, y)
#             test_loss += loss.item()

#             # y_pred_class = y_pred.argmax(dim=1)
#             correct = (y_pred == y).float().sum()
#             total = torch.numel(y)
#             test_acc += correct / total

#     test_loss = test_loss / len(dataloader)
#     test_acc = test_acc/ len(dataloader)
#     return test_loss, test_acc.item()

# def train(model: torch.nn.Module, 
#           train_dataloader: torch.utils.data.DataLoader, 
#           test_dataloader: torch.utils.data.DataLoader, 
#           optimizer: torch.optim.Optimizer,
#           loss_fn: torch.nn.Module,
#           epochs: int,
#           device: torch.device) -> Dict[str, List]:

#     results = {"train_loss": [],
#                "train_acc": [],
#                "test_loss": [],
#                "test_acc": []}

#     for epoch in tqdm(range(epochs)):
#         train_loss, train_acc = train_step(
#             model, train_dataloader, loss_fn, optimizer, device)
#         test_loss, test_acc = test_step(
#             model, test_dataloader, loss_fn, device)

#         print(
#             f"Epoch: {epoch+1} | "
#             f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
#             f"test_loss: {test_loss:.4f} | test_acc: {test_acc:.4f}"
#         )

#         results["train_loss"].append(train_loss)
#         results["train_acc"].append(train_acc)
#         results["test_loss"].append(test_loss)
#         results["test_acc"].append(test_acc)

#     return results


#-----------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from typing import Dict, List, Tuple, Optional

# ---------- Custom Loss Functions ----------
class DiceLoss(nn.Module):
    def __init__(self, epsilon: float = 1e-6, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.epsilon = epsilon
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Convert targets to class indices if one-hot encoded
        if targets.dim() == 4:
            targets = torch.argmax(targets, dim=1)
            
        probs = torch.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        
        targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        cardinality = (probs + targets_one_hot).sum(dim=(2, 3))
        
        dice = (2. * intersection + self.epsilon) / (cardinality + self.epsilon)
        dice_loss = 1 - dice
        
        if self.weight is not None:
            dice_loss = dice_loss * self.weight.unsqueeze(0)
        
        return dice_loss.mean()

class FocalLoss(nn.Module):
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Convert targets to class indices if one-hot encoded
        if targets.dim() == 4:
            targets = torch.argmax(targets, dim=1)
            
        ce_loss = F.cross_entropy(logits, targets, reduction='none', weight=self.alpha)
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

class IoULoss(nn.Module):
    def __init__(self, epsilon: float = 1e-6, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.epsilon = epsilon
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Convert targets to class indices if one-hot encoded
        if targets.dim() == 4:
            targets = torch.argmax(targets, dim=1)
            
        probs = torch.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        
        targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3)) - intersection
        
        iou = (intersection + self.epsilon) / (union + self.epsilon)
        iou_loss = 1 - iou
        
        if self.weight is not None:
            iou_loss = iou_loss * self.weight.unsqueeze(0)
        
        return iou_loss.mean()

# ---------- Training Functions ----------
def train_step(
    model: nn.Module, 
    dataloader: torch.utils.data.DataLoader, 
    loss_fn: nn.Module, 
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    model.train()
    train_loss, train_acc = 0.0, 0.0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        
        # Convert one-hot targets to class indices
        if y.dim() == 4:  # [B, C, H, W] format
            y = torch.argmax(y, dim=1)  # Convert to [B, H, W]
        
        # Forward pass
        y_pred = model(X)
        
        # Compute loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()
        
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Calculate accuracy
        y_pred_class = y_pred.argmax(dim=1)
        correct = (y_pred_class == y).sum().item()
        total = y.numel()
        train_acc += correct / total

    train_loss /= len(dataloader)
    train_acc /= len(dataloader)
    return train_loss, train_acc

def test_step(
    model: nn.Module, 
    dataloader: torch.utils.data.DataLoader, 
    loss_fn: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    model.eval()
    test_loss, test_acc = 0.0, 0.0

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            
            # Convert one-hot targets to class indices
            if y.dim() == 4:  # [B, C, H, W] format
                y = torch.argmax(y, dim=1)  # Convert to [B, H, W]
            
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            test_loss += loss.item()
            
            y_pred_class = y_pred.argmax(dim=1)
            correct = (y_pred_class == y).sum().item()
            total = y.numel()
            test_acc += correct / total

    test_loss /= len(dataloader)
    test_acc /= len(dataloader)
    return test_loss, test_acc

def train(
    model: nn.Module, 
    train_dataloader: torch.utils.data.DataLoader, 
    test_dataloader: torch.utils.data.DataLoader, 
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    epochs: int,
    device: torch.device
) -> Dict[str, List]:
    results = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }

    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model, train_dataloader, loss_fn, optimizer, device)
        test_loss, test_acc = test_step(model, test_dataloader, loss_fn, device)

        print(
            f"Epoch: {epoch+1} | "
            f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
            f"test_loss: {test_loss:.4f} | test_acc: {test_acc:.4f}"
        )

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)

    return results