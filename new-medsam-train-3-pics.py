import os
import cv2
import sys
from zipfile import ZipFile
import tarfile
import shutil
import numpy as np
import numpy.random as npr
import copy
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.utils import *
from src.dataset import ISICDataset
from src.dataset_ph2 import PH2Dataset
from src.model import LesionInstructNet, UNet
from src.evals import evaluate_segmentation
from src.losses import FeatDistillKLLoss, FeatDistillMSELoss, FeatDistillL1Loss, FocalLoss

import os
import matplotlib.pyplot as plt
'''
## TODO: CHANGE PATH
KAGGLE_INPUT_PATH='./kaggle/input'
KAGGLE_WORKING_PATH='./kaggle/working'
KAGGLE_SYMLINK='kaggle'

IMG_PATH = './kaggle/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Training_Input'
MASK_PATH = './kaggle/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Training_GroundTruth'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE= 2
NUM_WORKERS = 1 # 2
PIN_MEMORY = True

VAL_IMG_PATH = './kaggle/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Validation_Input'
VAL_GT_PATH = './kaggle/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Validation_GroundTruth'

TEST_IMG_PATH = './kaggle/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Test_Input'
TEST_GT_PATH = './kaggle/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Test_GroundTruth'
'''
IMG_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Training_Input'
MASK_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Training_GroundTruth'

#IMG_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/dermoscopic_dest'
#MASK_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/lesion_dest'

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE= 1
NUM_WORKERS = 0 # 2
PIN_MEMORY = True

VAL_IMG_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Validation_Input'
VAL_GT_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Validation_GroundTruth/ISIC2018_Task1_Validation_GroundTruth'

TEST_IMG_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Test_Input'
TEST_GT_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Test_GroundTruth/ISIC2018_Task1_Test_GroundTruth'

device = 'cuda'
from segment_anything import sam_model_registry
medsam_model = sam_model_registry["vit_b"](checkpoint='/home/y14wang/y14wang/medsam/medsam_vit_b.pth')
medsam_model = medsam_model.to(device)
medsam_model.eval()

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

    low_res_logits = F.interpolate(
        low_res_logits,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )  # (1, 1, gt.shape)

    low_res_pred = F.avg_pool2d(low_res_logits, 7, stride=1, padding=3) #.squeeze().cpu().numpy()  # (256, 256)
    medsam_seg = (torch.sigmoid(low_res_pred) > 0.5).float() #.astype(np.uint8)
    return medsam_seg, low_res_pred

def save_epoch_metrics_numpy(epoch, metrics_dict, save_path="./results/medsam/epoch_scores_numpy.csv"):
    """
    Save evaluation metrics from a numpy-based evaluate_segmentation() output to CSV.

    Parameters:
        epoch (int): Epoch number.
        metrics_dict (dict): Dictionary returned by evaluate_segmentation().
        save_path (str): File path to save the metrics CSV.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    file_exists = os.path.isfile(save_path)

    fieldnames = ["epoch"] + list(metrics_dict.keys())

    with open(save_path, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        # Ensure float formatting
        row = {"epoch": epoch}
        row.update({k: float(v) for k, v in metrics_dict.items()})
        writer.writerow(row)

device = 'cuda'
SIZE = 320 # 224 320 480 512
scales = [SIZE, SIZE+8] #[224, 232, 240]
crop_size = [SIZE, SIZE]
transform = A.Compose([
    A.OneOf([
        A.Resize(int(scale), int(scale)) for scale in scales
    ], p=1.0),  # Resize randomly to one of the scales
    A.RandomCrop(height=crop_size[0], width=crop_size[1]),
    #A.Resize(height=SIZE, width=SIZE),  # 缩放图像
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.1),
    A.VerticalFlip(p=0.1),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2, p=0.1),  # 调整色彩属性
])

train_dataset = ISICDataset(images_path=IMG_PATH, masks_path=MASK_PATH, size=SIZE, is_train=True, transform=transform)

#train_dataset = PH2Dataset(images_path=IMG_PATH, masks_path=MASK_PATH, size=SIZE, is_train=True, transform=transform)

test_transform = A.Compose([
    A.Resize(height=SIZE, width=SIZE),  # 缩放图像
])

val_dataset = ISICDataset(images_path=VAL_IMG_PATH, masks_path=VAL_GT_PATH, size=SIZE, is_train=False, transform=test_transform)
test_dataset = ISICDataset(images_path=TEST_IMG_PATH, masks_path=TEST_GT_PATH, size=SIZE, is_train=False, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
val_loader = DataLoader(val_dataset, batch_size=1, num_workers=NUM_WORKERS, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, num_workers=NUM_WORKERS, shuffle=False)

stu_model = UNet(n_channels=3, n_classes=1).to(DEVICE)
lesion_net = LesionInstructNet(n_channels=256).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler()

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
## This is Test prior to training
stu_model.load_state_dict(torch.load("best_unet_model.pth", map_location=device, weights_only=True))
test_size = len(test_loader)
test_prog_bar = tqdm(enumerate(test_loader), total=test_size, desc="Evaluating", leave=False)
#test_size = len(val_loader)
#test_prog_bar = tqdm(enumerate(val_loader), total=test_size, desc="Evaluating", leave=False)
stu_model.eval()
outs = []
gts = []
for bid, (img, img_m, target) in test_prog_bar:
    img, img_m, target = img.to(device), img_m.to(device), target.to(device)
    stu_logits, stu_feat = stu_model(img)  # 解包模型的返回值，使用特征图进行训练
    stu_preds = torch.sigmoid(stu_logits)
    stu_mask = (stu_preds > 0.5).long()
    #outs.append(stu_mask.squeeze().data.cpu().numpy())

    # Ensemble
    t_img = F.interpolate(img, size=[1024,1024], mode='bilinear')
    img_emb = medsam_model.image_encoder(t_img)  # (1, 256, 64, 64)

    im_h, im_w = img.shape[2:]
    masks = stu_mask.detach().cpu().numpy()
    boxes = extract_bounding_box(masks) # B 4
    boxes_1024 = boxes * 1024
    seg_mask, logit = medsam_inference(medsam_model, img_emb[0, None, ...], boxes_1024[0, None, ...], im_h, im_w)

    preds = torch.sigmoid(0.8 * logit + 0.2 * stu_logits)
    seg_mask = (preds > 0.5).long()

    outs.append(seg_mask.squeeze().data.cpu().numpy())
    gts.append(target.squeeze().data.cpu().numpy())  
results = evaluate_segmentation(outs, gts)
import pdb; pdb.set_trace()
"""

# 准备模型
stu_model.train()
#lesion_net.train()

focal_cls_loss = FocalLoss()

# 实例化自定义蒸馏损失
Feat_Distill = FeatDistillKLLoss()
#Feat_Distill = FeatDistillMSELoss()
#Feat_Distill = FeatDistillL1Loss()

# 定义优化器
optimizer = optim.Adam(stu_model.parameters(), lr=0.005)
optimizer_lei = optim.Adam(lesion_net.parameters(), lr=0.005)

NUM_EP = 500
VALIDATE_EP = 20
best_perf = 0
best_ep = -1
for epoch in range(NUM_EP):
    stu_model.train()
    train_size = len(train_loader)
    train_prog_bar = tqdm(enumerate(train_loader), total=train_size, desc="Learning", leave=False)

    cls_loss_v = 0
    cls_distill_v = 0
    feat_dist_loss_v = 0
    lei_cls_loss_v = 0
    for bid, (img, img_m, target) in train_prog_bar:
        img, img_m, target = img.to(device), img_m.to(device), target.to(device)
        stu_out, stu_feat = stu_model(img)  # 解包模型的返回值，使用特征图进行训练

        with torch.no_grad():
            t_img = F.interpolate(img, size=[1024,1024], mode='bilinear')
            img_emb = medsam_model.image_encoder(t_img)  # (1, 256, 64, 64)

            if img_emb.dim() == 3:
                img_emb = img_emb.unsqueeze(0)

            masks = target.detach().cpu().numpy()
            gt_boxes = extract_bounding_box(masks) # B 4

            boxes = np.clip(gt_boxes + npr.uniform(low=-0.1, high=0.1, size=gt_boxes.shape), a_min=0., a_max=1.)
            
            boxes_1024 = boxes * 1024

            if boxes_1024.ndim == 2:
                boxes_1024 = boxes_1024[np.newaxis, ...] 

            #import pdb; pdb.set_trace()
            im_h, im_w = img.shape[2:]
            sam_logits = []
            sam_masks = []
            for ii in range(BATCH_SIZE):
                seg_mask, logit = medsam_inference(medsam_model, img_emb[ii, None, ...], boxes_1024[ii, None, ...], im_h, im_w)
                sam_masks.append(seg_mask)
                sam_logits.append(logit)

                #seg_mask = seg_mask.squeeze().cpu().data.numpy().astype(np.uint8)
                #im = (img[ii].permute(1,2,0).cpu().data.numpy() * 255.).astype(np.uint8).copy()
                #gt = target[ii].squeeze().cpu().data.numpy().astype(np.uint8)
                #box = boxes[ii]
                #im = cv2.rectangle(im, (int(box[0] * im_w), int(box[1] * im_h)), (int(box[2] * im_w), int(box[3] * im_h)), (0,255,0))
                #total_loss = cls_loss + 1.0 * distill_loss  + 0  * feat_distill_losscv2.imshow('img', im[:,:,::-1])
                #cv2.imshow('mask', seg_mask * 250)
                #cv2.imshow('gt', gt * 250)
                #cv2.waitKey(0)
            sam_masks = torch.cat(sam_masks, dim=0)
            sam_logits = torch.cat(sam_logits, dim=0)
            
        ## 

        T = 10.0  # temperature
        teacher_probs = torch.sigmoid(sam_logits / T)
        student_probs = torch.sigmoid(stu_out / T)
        distill_loss = F.mse_loss(student_probs, teacher_probs) * (T ** 2)

        # N 1 h w - N 1 1 1
        adapt_sam_logits, overall_rev = lesion_net(img_emb, sam_masks, target, im_h, im_w)
        #lei_cls_loss = F.binary_cross_entropy_with_logits(adapt_sam_logits, target)
        lei_cls_loss = focal_cls_loss(adapt_sam_logits, target)

        feat_distill_loss = Feat_Distill(stu_feat, img_emb, overall_rev)

        # 使用 student_features 和 teacher_features 进行损失计算
        #cls_loss = F.binary_cross_entropy_with_logits(stu_out, target)
        cls_loss = focal_cls_loss(stu_out, target)

        total_loss = 1.0 * cls_loss + 0.1 * distill_loss  + 1.0  * feat_distill_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        optimizer_lei.zero_grad()
        lei_cls_loss.backward()
        optimizer_lei.step()

        cls_loss_v += cls_loss.item()
        cls_distill_v += distill_loss.item()
        feat_dist_loss_v += feat_distill_loss.item()
        lei_cls_loss_v += lei_cls_loss.item()


    cls_loss_v = cls_loss_v / train_size
    cls_distill_v = cls_distill_v / train_size
    feat_dist_loss_v = feat_dist_loss_v / train_size
    #evaluate_segmentation(outs, gts)
    print(f"\nEpoch {epoch}, CLS Loss: {cls_loss_v}, Distill CLS Loss: {cls_distill_v}, Feat Dist Loss: {feat_dist_loss_v}") 
    print(f"\t Leision Instruct CLS Loss: {lei_cls_loss_v}") 

    if epoch % VALIDATE_EP == VALIDATE_EP - 1 or epoch == NUM_EP - 1:
        val_size = len(val_loader)
        val_prog_bar = tqdm(enumerate(val_loader), total=val_size, desc="Evaluating", leave=False)
        stu_model.eval()
        outs = []
        gts = []
        for bid, (img, img_m, target) in val_prog_bar:
            img, img_m, target = img.to(device), img_m.to(device), target.to(device)
            stu_logits, stu_feat = stu_model(img)  
            stu_preds = torch.sigmoid(stu_logits)
            stu_mask = (stu_preds > 0.5).long()
            #outs.append(stu_mask.squeeze().data.cpu().numpy())
            # Ensemble
            t_img = F.interpolate(img, size=[1024,1024], mode='bilinear')
            img_emb = medsam_model.image_encoder(t_img)  # (1, 256, 64, 64)

            im_h, im_w = img.shape[2:]
            masks = stu_mask.detach().cpu().numpy()
            boxes = extract_bounding_box(masks) # B 4
            boxes_1024 = boxes * 1024
            seg_mask, logit = medsam_inference(medsam_model, img_emb[0, None, ...], boxes_1024[0, None, ...], im_h, im_w)

            preds = torch.sigmoid(0.9 * logit + 0.1 * stu_logits)
            seg_mask = (preds > 0.5).long()

            outs.append(seg_mask.squeeze().data.cpu().numpy())    
            gts.append(target.squeeze().data.cpu().numpy())  
        results = evaluate_segmentation(outs, gts)
        save_epoch_metrics_numpy(epoch, results)

        perf = results["Mean Jaccard Index"]
        if perf > best_perf:
            best_perf = perf
            best_ep = epoch
            torch.save(stu_model.state_dict(), "best_unet_model.pth")
            torch.save(lesion_net.state_dict(), "best_lesion_net_model.pth")

        print(f'Best validation score: {best_perf} from EP {best_ep}')

'''
#This is final evaluation
stu_model.load_state_dict(torch.load("best_unet_model.pth", map_location=device, weights_only=True))
test_size = len(test_loader)
test_prog_bar = tqdm(enumerate(test_loader), total=test_size, desc="Evaluating", leave=False)
#test_size = len(val_loader)
#test_prog_bar = tqdm(enumerate(val_loader), total=test_size, desc="Evaluating", leave=False)
stu_model.eval()
outs = []
gts = []
for bid, (img, img_m, target) in test_prog_bar:
    img, img_m, target = img.to(device), img_m.to(device), target.to(device)
    stu_logits, stu_feat = stu_model(img)  # 解包模型的返回值，使用特征图进行训练
    stu_preds = torch.sigmoid(stu_logits)
    stu_mask = (stu_preds > 0.5).long()

    t_img = F.interpolate(img, size=[1024,1024], mode='bilinear')
    img_emb = medsam_model.image_encoder(t_img)  # (1, 256, 64, 64)

    im_h, im_w = img.shape[2:]
    masks = stu_mask.detach().cpu().numpy()
    boxes = extract_bounding_box(masks) # B 4
    boxes_1024 = boxes * 1024
    seg_mask, logit = medsam_inference(medsam_model, img_emb[0, None, ...], boxes_1024[0, None, ...], im_h, im_w)

    preds = torch.sigmoid(0.8 * logit + 0.2 * stu_logits)
    seg_mask = (preds > 0.5).long()

    outs.append(seg_mask.squeeze().data.cpu().numpy())
    gts.append(target.squeeze().data.cpu().numpy())  
results = evaluate_segmentation(outs, gts)

print(f"final test:")
print("Segmentation Results:", results)
'''

# This is final evaluation
stu_model.load_state_dict(torch.load("best_unet_model.pth", map_location=device, weights_only=True))
test_size = len(test_loader)
test_prog_bar = tqdm(enumerate(test_loader), total=test_size, desc="Evaluating", leave=False)
stu_model.eval()

outs = []
gts = []

save_dir = "./results/medsam"
os.makedirs(save_dir, exist_ok=True)

def save_input_gt_pred(img_tensor, gt_tensor, pred_tensor, index, save_dir="./results/medsam"):
    os.makedirs(save_dir, exist_ok=True)

    img_np = img_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * 255).astype(np.uint8)

    gt_np = gt_tensor.squeeze().cpu().numpy() * 255
    gt_np = gt_np.astype(np.uint8)

    pred_np = pred_tensor.squeeze().cpu().numpy() * 255
    pred_np = pred_np.astype(np.uint8)

    cv2.imwrite(os.path.join(save_dir, f"input_{index}.png"), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(save_dir, f"gt_{index}.png"), gt_np)
    cv2.imwrite(os.path.join(save_dir, f"pred_{index}.png"), pred_np)

train_prog_bar = tqdm(enumerate(train_loader),
                      total=len(train_loader),
                      desc="Saving from train set",
                      leave=False)

stu_model.load_state_dict(torch.load("best_unet_model.pth", map_location=device))
stu_model.eval()

for bid, (img, img_m, target) in train_prog_bar:
    img, img_m, target = img.to(device), img_m.to(device), target.to(device)
    
    if bid == 0:
          with torch.no_grad():
              stu_logits, _ = stu_model(img[0].unsqueeze(0))
              stu_mask = (torch.sigmoid(stu_logits) > 0.5).float()
          save_input_gt_pred(img[0], target[0], stu_mask[0], index="train_first", save_dir="./results/medsam")

    # 获取 student model 输出
    stu_logits, stu_feat = stu_model(img)
    stu_preds = torch.sigmoid(stu_logits)
    stu_mask = (stu_preds > 0.5).long()

    # 调整 img_emb 的维度，使其兼容 batch_size = 1 或 > 1 的情况
    t_img = F.interpolate(img, size=[1024, 1024], mode='bilinear')
    img_emb = medsam_model.image_encoder(t_img)  # (B, 256, 64, 64)
    
    # 确保 img_emb 是 4 维 (B, C, H, W)
    img_emb = img_emb.unsqueeze(0) if img_emb.dim() == 3 else img_emb

    im_h, im_w = img.shape[2:]
    masks = stu_mask.detach().cpu().numpy()
    boxes = extract_bounding_box(masks)  # (B, 4)
    boxes_1024 = boxes * 1024
    
    # 确保 boxes_1024 是 3 维 (B, 4)
    boxes_1024 = boxes_1024[np.newaxis, ...] if boxes_1024.ndim == 2 else boxes_1024
    
    sam_masks = []
    sam_logits = []

    for ii in range(len(boxes_1024)):
        seg_mask, logit = medsam_inference(medsam_model, img_emb[ii, None, ...], boxes_1024[ii, None, ...], im_h, im_w)
        sam_masks.append(seg_mask)
        sam_logits.append(logit)

    # 将 list 转为 tensor
    sam_masks = torch.cat(sam_masks, dim=0)
    sam_logits = torch.cat(sam_logits, dim=0)

    # 融合 student logits 和 SAM logits
    preds = torch.sigmoid(0.8 * sam_logits + 0.2 * stu_logits)
    seg_mask = (preds > 0.5).long()

    outs.append(seg_mask.squeeze().data.cpu().numpy())
    gts.append(target.squeeze().data.cpu().numpy())  

results = evaluate_segmentation(outs, gts)
print(f"Evaluation Results: {results}")
