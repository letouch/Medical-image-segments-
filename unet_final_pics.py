
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset

import os
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from urllib.parse import unquote, urlparse
from urllib.error import HTTPError
from zipfile import ZipFile
from src.dataset import ISICDataset

def evaluate_metrics(loader, model, device="cuda"):
    # Initialize counters for metrics
    jaccard_score = 0
    dice_score = 0
    sensitivity = 0
    specificity = 0
    accuracy = 0

    model.eval()  # Set the model to evaluation mode

    with torch.no_grad():  # Disable gradient computation
        for x,_, y in loader:
            x = x.to(device)  # Move input to the specified device
            y = y.to(device)  # Move labels to the specified device
            preds, _ = model(x)  # Unpack model's return values (assuming model may return more values)
            preds = torch.sigmoid(preds)  # Apply sigmoid to get probabilities
            preds = (preds > 0.5).float()  # Binarize predictions

            # Calculate intersection and union for Jaccard score
            intersection = (preds * y).sum()
            union = ((preds + y) > 0).sum()
            jaccard_score += intersection / (union + 1e-8)

            # Calculate TP, FP, FN, TN for other metrics
            TP = (preds * y).sum()
            FP = ((preds == 1) & (y == 0)).sum()
            FN = ((preds == 0) & (y == 1)).sum()
            TN = ((preds == 0) & (y == 0)).sum()

            # Dice coefficient
            dice_score += (2 * TP) / (2 * TP + FP + FN + 1e-8)

            # Sensitivity (Recall or True Positive Rate)
            sensitivity += TP / (TP + FN + 1e-8)

            # Specificity (True Negative Rate)
            specificity += TN / (TN + FP + 1e-8)

            # Accuracy
            accuracy += (TP + TN) / (TP + TN + FP + FN + 1e-8)

    # Average the metrics over all batches
    num_batches = len(loader)
    jaccard_score /= num_batches
    dice_score /= num_batches
    sensitivity /= num_batches
    specificity /= num_batches
    accuracy /= num_batches

    # Print the scores
    print(f"Jaccard Score: {jaccard_score:.4f}")
    print(f"Dice Score: {dice_score:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Accuracy: {accuracy:.4f}")

    model.train()  # Set the model back to training mode
    return jaccard_score, dice_score, sensitivity, specificity, accuracy

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


import torch
import torch.nn as nn
import torch.nn.functional as F
#import torchvision.transforms as T
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm


import os
import matplotlib.pyplot as plt

IMG_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Training_Input'
MASK_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Training_GroundTruth'
VAL_IMG_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Validation_Input'
VAL_MASK_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Validation_GroundTruth/ISIC2018_Task1_Validation_GroundTruth'
TEST_IMG_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Test_Input'
TEST_MASK_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Test_GroundTruth/ISIC2018_Task1_Test_GroundTruth'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE= 4
#SIZE = 256
LEARNING_RATE = 0.0005
NUM_EPOCHS = 20
NUM_WORKERS = 0 # 2
PIN_MEMORY = True

import os
import cv2
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from urllib.parse import unquote, urlparse
from urllib.error import HTTPError
from zipfile import ZipFile
import tarfile
import shutil
import numpy as np
import numpy.random as npr

import torch
import torch.nn as nn
import torch.nn.functional as F
#import torchvision.transforms as T
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2


import os
import matplotlib.pyplot as plt

import requests

def download_file(url, save_path):
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()  # 检查请求是否成功

        with open(save_path, 'wb') as file:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:  # 过滤掉保持活动的新块
                    file.write(chunk)
        print(f"File downloaded successfully and saved to {save_path}")
    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")
    except Exception as err:
        print(f"An error occurred: {err}")

# 下载文件
url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
save_path = "./medsam_vit_b.pth"

device = 'cuda'

class UNet(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Contracting path (encoder)
        self.conv1 = nn.Conv2d(self.n_channels, 64, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, 64)
        self.dropout1 = nn.Dropout(0.5)  # 添加 Dropout
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(16, 128)
        self.dropout2 = nn.Dropout(0.5)  # 添加 Dropout
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.gn3 = nn.GroupNorm(32, 256)
        self.dropout3 = nn.Dropout(0.5)  # 添加 Dropout
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.gn4 = nn.GroupNorm(64, 512)
        self.dropout4 = nn.Dropout(0.5)  # 添加 Dropout
        self.conv5 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.gn5 = nn.GroupNorm(128, 1024)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stu_proj = nn.Conv2d(1024, 256, kernel_size=1, padding=0)

        # Expansive path (decoder)
        self.upconv1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv6 = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        self.upconv2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv7 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv8 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.upconv4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv9 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.conv10 = nn.Conv2d(64, self.n_classes, kernel_size=1)

    def forward(self, x):
        # Contracting path (encoder)
        x1 = F.relu(self.gn1(self.conv1(x)))
        x1 = self.dropout1(x1)  # 使用 Dropout
        x2 = F.relu(self.gn2(self.conv2(self.pool(x1))))
        x2 = self.dropout2(x2)  # 使用 Dropout
        x3 = F.relu(self.gn3(self.conv3(self.pool(x2))))
        x3 = self.dropout3(x3)  # 使用 Dropout
        x4 = F.relu(self.gn4(self.conv4(self.pool(x3))))
        x4 = self.dropout4(x4)  # 使用 Dropout
        x5 = F.relu(self.gn5(self.conv5(self.pool(x4))))
        x5_proj = self.stu_proj(x5)

        # Expansive path (decoder)
        x6 = F.relu(self.upconv1(x5))
        x6 = torch.cat([x4, x6], dim=1)
        x6 = F.relu(self.conv6(x6))
        x7 = F.relu(self.upconv2(x6))
        x7 = torch.cat([x3, x7], dim=1)
        x7 = F.relu(self.conv7(x7))
        x8 = F.relu(self.upconv3(x7))
        x8 = torch.cat([x2, x8], dim=1)
        x8 = F.relu(self.conv8(x8))
        x9 = F.relu(self.upconv4(x8))
        x9 = torch.cat([x1, x9], dim=1)
        x9 = F.relu(self.conv9(x9))
        x10 = self.conv10(x9)

        return x10, x5_proj



class LesionInstructNet(nn.Module):
    def __init__(self, n_channels=256, n_classes=1):
        super(LesionInstructNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.gn_gps = int(self.n_channels // 8)

        #self.sam_mask_net = nn.Sequential(
        #    nn.Conv2d(1, self.n_channels, kernel_size=3, padding=1),
        #    nn.GroupNorm(self.gn_gps, self.n_channels),
        #    nn.ReLU(),
        #    nn.Conv2d(self.n_channels, self.n_channels, kernel_size=3, padding=1),
        #    nn.GroupNorm(self.gn_gps, self.n_channels),
        #    nn.ReLU(),
        #    nn.Conv2d(self.n_channels, self.n_channels, kernel_size=3, padding=1),
        #    nn.GroupNorm(self.gn_gps, self.n_channels),
        #    nn.AdaptiveAvgPool2d((1,1))
        #)

        self.mask_net = nn.Sequential(
            nn.Conv2d(1, self.n_channels, kernel_size=3, padding=1),
            nn.GroupNorm(self.gn_gps, self.n_channels),
            nn.ReLU(),
            nn.Conv2d(self.n_channels, self.n_channels, kernel_size=3, padding=1),
            nn.GroupNorm(self.gn_gps, self.n_channels),
            nn.ReLU(),
            nn.Conv2d(self.n_channels, self.n_channels, kernel_size=3, padding=1),
            nn.GroupNorm(self.gn_gps, self.n_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

        self.prompt_rev = nn.Conv2d(2 * self.n_channels, self.n_channels, kernel_size=1)

        self.sam_feat_net = nn.Sequential(
            nn.Conv2d(self.n_channels, self.n_channels, kernel_size=3, padding=1),
            nn.GroupNorm(self.gn_gps, self.n_channels),
            nn.ReLU(),
            nn.Conv2d(self.n_channels, self.n_channels, kernel_size=3, padding=1),
            nn.GroupNorm(self.gn_gps, self.n_channels),
            nn.ReLU(),
            nn.Conv2d(self.n_channels, self.n_channels, kernel_size=3, padding=1),
            nn.GroupNorm(self.gn_gps, self.n_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

        self.feat_rev = nn.Conv2d(2 * self.n_channels, self.n_channels, kernel_size=1)

        self.dropout = nn.Dropout(p=0.5)

        self.pred = nn.Conv2d(self.n_channels, self.n_classes, kernel_size=1)

    def forward(self, sam_feat, sam_mask, gt_mask):
        sam_mask_f = self.mask_net(sam_mask)
        gt_mask_f = self.mask_net(gt_mask)
        prompt_rev = self.prompt_rev(torch.cat( (sam_mask_f, gt_mask_f), dim=1))
        #prompt_rev = F.relu(torch.sigmoid(prompt_rev + 2.) - 0.5) * 2.
        prompt_rev = torch.abs(torch.sigmoid(prompt_rev + 2.) - 0.5) * 2.

        sam_feat_ = prompt_rev * sam_feat

        sam_feat_f = self.sam_feat_net(sam_feat_)
        feat_rev = self.feat_rev(torch.cat( (sam_feat_f, gt_mask_f), dim=1))
        feat_rev = F.relu(torch.sigmoid(feat_rev + 2.) - 0.5) * 2.

        overall_rev = self.dropout(prompt_rev * feat_rev)

        sam_feat_sub = overall_rev * sam_feat
        return self.pred(sam_feat_sub), overall_rev


def medsam_inference(medsam_model, img_embed, box_1024, H, W):
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,  # (B, 256, 64, 64)
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
        sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
        dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)  # (1, 1, 256, 256)

    low_res_pred = F.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )  # (1, 1, gt.shape)
    low_res_pred = low_res_pred #.squeeze().cpu().numpy()  # (256, 256)
    medsam_seg = (low_res_pred > 0.5).float() #.astype(np.uint8)
    return medsam_seg, low_res_pred

class RandomColorPatch(A.ImageOnlyTransform):
    def __init__(self, always_apply=False, min_patch_ratio=0.1, max_patch_ratio=0.4, p=0.5):
        super(RandomColorPatch, self).__init__(always_apply, p)
        self.min_patch_ratio = min_patch_ratio
        self.max_patch_ratio = max_patch_ratio

    def apply(self, img, **params):
        h, w, c = img.shape

        # 随机生成 patch 大小
        patch_height = np.random.randint(int(h * self.min_patch_ratio), int(h * self.max_patch_ratio))
        patch_width = np.random.randint(int(w * self.min_patch_ratio), int(w * self.max_patch_ratio))

        # 随机生成 patch 起始位置
        start_x = np.random.randint(0, w - patch_width)
        start_y = np.random.randint(0, h - patch_height)

        # 随机生成一种颜色
        random_color = np.random.randint(0, 256, size=(c,), dtype=np.uint8)

        # 创建一个全是随机颜色的矩形区域
        patch = np.full((patch_height, patch_width, c), random_color, dtype=np.uint8)

        # 将随机颜色的矩形区域应用到图像
        img[start_y:start_y + patch_height, start_x:start_x + patch_width] = patch

        return img

def save_one_shot_prediction(model, dataset, device, save_dir='./one_shot_result/unet'):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    # 获取 one-shot 样本
    img, _, mask = dataset[0]
    img_input = img.unsqueeze(0).to(device)

    with torch.no_grad():
        pred, _ = model(img_input)
        pred = torch.sigmoid(pred)
        pred_mask = (pred > 0.5).float()

    # 保存 input 图
    img_np = img.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * 255).astype('uint8')
    cv2.imwrite(os.path.join(save_dir, 'input.png'), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))

    # 保存 ground truth mask
    gt_np = mask.squeeze().cpu().numpy() * 255
    cv2.imwrite(os.path.join(save_dir, 'gt_mask.png'), gt_np.astype('uint8'))

    # 保存预测结果
    pred_np = pred_mask.squeeze().cpu().numpy() * 255
    cv2.imwrite(os.path.join(save_dir, 'pred_mask.png'), pred_np.astype('uint8'))

    print(f"✅ Saved: input.png, gt_mask.png, pred_mask.png in {save_dir}")

def save_epoch_scores(epoch, scores, save_path='./one_shot_result/unet/scores.txt'):
    """
    参数:
    - epoch: 当前 epoch 数
    - scores: tuple，(Jaccard, Dice, Sensitivity, Specificity, Accuracy)
    - save_path: 要保存的路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'a') as f:
        f.write(f"{epoch},{scores[0]:.4f},{scores[1]:.4f},{scores[2]:.4f},{scores[3]:.4f},{scores[4]:.4f}\n")
    print(f"📈 Epoch {epoch} scores saved to {save_path}")

device = 'cuda'
SIZE = 512#128
TEST_SIZE = 128
transform = A.Compose([
    A.Resize(height=SIZE, width=SIZE),  # 缩放图像
    A.Rotate(limit=15, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2, p=0.3),  # 调整色彩属性
    A.GaussianBlur(blur_limit=(3, 7), p=0.2),  # 添加高斯模糊
    A.ElasticTransform(alpha=2, sigma=50, alpha_affine=50, p=0.1),  # 弹性变形
    A.GridDistortion(p=0.1),  # 网格变形
    A.CoarseDropout(max_holes=4, max_height=32, max_width=32, min_holes=1, min_height=4, min_width=4, fill_value=0, p=0.5),  # 随机遮挡
    RandomColorPatch(p=0)
])

train_dataset = ISICDataset(images_path=IMG_PATH, masks_path=MASK_PATH, size=SIZE, is_train=True, transform=transform)

test_transform = A.Compose([
    A.Resize(height=TEST_SIZE, width=TEST_SIZE)
        ])
test_dataset = ISICDataset(images_path=TEST_IMG_PATH, masks_path=TEST_MASK_PATH, size=TEST_SIZE, is_train=False, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

val_dataset = ISICDataset(images_path=VAL_IMG_PATH, masks_path=VAL_MASK_PATH, size=TEST_SIZE, is_train=False, transform=test_transform)

val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

model = UNet(n_channels=3, n_classes=1).to(DEVICE)
lesion_net = LesionInstructNet(n_channels=256).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler()

import torchvision.transforms as transforms
from torchvision.utils import save_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for epoch in range(40):

    loop = tqdm(enumerate(train_loader), total=len(train_loader), leave=False)

    if epoch in range (40):
        checkpoint = {'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'epoch': epoch}
        evaluate_metrics(val_loader, model, device) #check_jaccard(test_loader, model, DEVICE)# torch.save(checkpoint, "checkpointN"+str(epoch)+"_.pth.tar")


    for batch_idx, (images, _, masks) in loop:
        images, masks = images.to(DEVICE), masks.to(DEVICE)

        # Gradients to 0
        optimizer.zero_grad()

        # Forward
        with torch.cuda.amp.autocast():
            outputs, stu_feat = model(images)
            loss = criterion(outputs, masks)

        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loop.set_description(f"Epoch[{epoch}/{NUM_EPOCHS}]")
        loop.set_postfix(loss = loss.item())

        jaccard, dice, sens, spec, acc = evaluate_metrics(val_loader, model, device)
        save_epoch_scores(epoch, (jaccard, dice, sens, spec, acc), save_path='./results/unet/scores.txt')

checkpoint = {'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict()}
torch.save(checkpoint, "checkpoint_last.pth.tar")
model.load_state_dict(torch.load('checkpoint_last.pth.tar')['state_dict'])
# unet_testing2.pycheck_jaccard(test_loader, model, DEVICE)
print(f"final test:")
evaluate_metrics(test_loader, model, device)
torch.save(model.state_dict(), "final_unet_model.pth")
save_one_shot_prediction(model, train_dataset, device, save_dir='./results/unet')