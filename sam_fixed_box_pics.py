import torch
import cv2
import numpy as np
import os
from segment_anything import SamPredictor, sam_model_registry
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from src.dataset import ISICDataset
from src.evals import evaluate_segmentation
from torch.utils.data import Subset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
# Load SAM Model
MODEL_PATH = "./checkpoints/sam_vit_h_4b8939.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry["vit_h"](checkpoint=MODEL_PATH)
sam.to(device=DEVICE)
predictor = SamPredictor(sam)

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

# Expand Paths
IMAGE_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1-2_Training_Input'
MASK_PATH = '~/y14wang/medsam/input/isic2018-challenge-task1-data-segmentation/ISIC2018_Task1_Training_GroundTruth'
OUTPUT_PATH = os.path.join("./results", "sam_masks")
os.makedirs(OUTPUT_PATH, exist_ok=True)
SIZE = 512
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


# Load ISIC Dataset
dataset = ISICDataset(images_path=IMAGE_PATH, masks_path=MASK_PATH, size=512, is_train=True , transform=transform)
#subset_indices = list(range(10))  # Select first 10 images
#dataset = Subset(dataset, subset_indices)
data_loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Function to compute centered bounding box
def get_center_box(image_shape, scale=1/3):
    """Generate a bounding box at the center of the image."""
    h, w = image_shape[:2]
    box_w, box_h = int(w * scale), int(h * scale)
    x1, y1 = (w - box_w) // 2, (h - box_h) // 2
    x2, y2 = x1 + box_w, y1 + box_h
    return np.array([x1, y1, x2, y2])

scores = []

def save_sam_one_shot_images(predictor, dataset, save_dir="./sam_one_shot_result"):
    """
    用 SAM 模型保存 input、gt、预测的 segmentation（用固定 bbox prompt）
    """
    import numpy as np
    os.makedirs(save_dir, exist_ok=True)

    # 只用第一张 one-shot 图像
    img_tensor, _, mask = dataset[0]
    img = img_tensor.permute(1, 2, 0).numpy()  # C,H,W -> H,W,C
    mask_np = mask.squeeze().cpu().numpy()

    # 输入 SAM
    predictor.set_image(img)
    H, W = img.shape[:2]
    center_box = [W//3, H//3, W*2//3, H*2//3]  # 中心框
    masks, _, _ = predictor.predict(box=np.array([center_box]), multimask_output=False)
    pred_mask = masks[0].astype(np.uint8)

    # 保存 input
    cv2.imwrite(os.path.join(save_dir, 'input.png'), cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    # 保存 gt
    cv2.imwrite(os.path.join(save_dir, 'gt_mask.png'), (mask_np * 255).astype(np.uint8))
    # 保存 pred
    cv2.imwrite(os.path.join(save_dir, 'pred_mask.png'), (pred_mask * 255).astype(np.uint8))

    print(f"✅ SAM one-shot saved to {save_dir}")

'''
for i, (image, _, gt_mask) in enumerate(data_loader):  # Unpack only required values
    image = image.squeeze().permute(1, 2, 0).numpy()  # Convert to HWC
    gt_mask = gt_mask.squeeze().numpy()
    
    # Load Image into SAM
    predictor.set_image(image)
    
    # Generate central bounding box
    bbox = get_center_box(image.shape)
    
    # Run SAM prediction
    masks, _, _ = predictor.predict(box=bbox[None, :], multimask_output=False)
    sam_mask = masks[0].astype(np.uint8)
    
    # Evaluate
    score = evaluate_segmentation(sam_mask, gt_mask)
    scores.append(score)
    
    # Save results
    mask_filename = os.path.join(OUTPUT_PATH, f"sam_mask_{i}.png")
    Image.fromarray((sam_mask * 255).astype(np.uint8)).save(mask_filename)
    
    # Corrected print statement
    print(f"Image {i}: Jaccard = {score.get('Jaccard', 0):.4f}, Dice = {score.get('Dice', 0):.4f}")

# Print final average score
print(f"Image {i}: Jaccard = {score.get('Jaccard', 0):.4f}, Dice = {score.get('Dice', 0):.4f}")
print(f"Current scores: {scores}")

avg_jaccard = np.mean([s.get('Mean Jaccard Index', 0) for s in scores])
avg_dice = np.mean([s.get('Mean Dice Coefficient', 0) for s in scores])
print(f"Average Jaccard: {avg_jaccard:.4f}, Average Dice: {avg_dice:.4f}")
'''
predictor = SamPredictor(sam)

save_sam_one_shot_images(predictor, dataset)
