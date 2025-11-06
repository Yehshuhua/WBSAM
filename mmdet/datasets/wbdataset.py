import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
from skimage import measure


class WTDataset(Dataset):
    def __init__(self, cfg, split_file=None):
        super().__init__()
        self.img_dir = cfg.dataset.img_dir
        self.gt_img_dir = cfg.dataset.gt_img_dir
        self.train_split = cfg.dataset.train_split
        self.test_split = cfg.dataset.test_split
        self.val_split = cfg.dataset.val_split
        self.sample_num = cfg.dataset.sample_num
        self.outputs = cfg.dataset.outputs
        self.out_dir = cfg.out_dir
        self.sam_checkpoint = cfg.model.sam_checkpoint
        self.checkpoint = cfg.model.checkpoint
        self.model_type = cfg.model.type
        self.device = cfg.device
        self.target_size = cfg.dataset.target_size
        
        self.split_file = split_file if split_file else self.train_split
        
        self.image_paths = []
        self.mask_paths = []
        
        try:
            with open(self.split_file, 'r') as f:
                img_names = [line.strip() for line in f.readlines()]                
            for img_name in img_names:
                img_path = os.path.join(self.img_dir, img_name + '.png')
                gt_path = os.path.join(self.gt_img_dir, img_name + '.png')
                if os.path.exists(img_path) and os.path.exists(gt_path):
                    self.image_paths.append(img_path)
                    self.mask_paths.append(gt_path)                    
        except FileNotFoundError:
            raise FileNotFoundError(f"数据分割文件未找到: {self.split_file}")            
        print(f"\n在{os.path.basename(self.split_file)}中找到 {len(self.image_paths)} 张图片")


    def __len__(self):
        return len(self.image_paths)


    def __getitem__(self, idx):
        try:
            img_path = self.image_paths[idx]
            mask_path = self.mask_paths[idx]
            
            img = Image.open(img_path)
            transform = transforms.ToTensor()
            img_data = transform(img)
            
            mask_orig = self.mask_tf(mask_path)
            if torch.all(mask_orig == 0) or torch.all(mask_orig == 1):
                return self.__getitem__((idx + 1) % len(self))
            bboxes = self.get_boxes_from_mask(mask_orig)                
            input_point, input_label = self.init_point_sampling(mask_orig, bboxes,self.sample_num)

            
            mask_sam = self.maskinput(mask_path)
             
            return {
                "images": img_data,
                "masks": mask_sam,
                "point_coords": input_point,
                "point_labels": input_label,
                "bboxes": bboxes,
                "real_masks": mask_orig
            }
            
        except Exception as e:
            print(f"处理样本 {idx} 时出错: {str(e)}，尝试下一个样本")
            return self.__getitem__((idx + 1) % len(self))


    @staticmethod
    def maskinput(mask_path):
        """处理掩码用于SAM的输入
        Args:
            mask_path: 掩码图像路径
        Returns:
            torch.Tensor: 形状为(1, 256, 256)的二值掩码张量
        """

        mask = Image.open(mask_path).convert('L')
        mask = mask.resize((256, 256), Image.NEAREST)
        mask_np = np.array(mask)
        mask_np = (mask_np > 128).astype(np.float32)  
        mask_tensor = torch.from_numpy(mask_np)
        mask_tensor = mask_tensor.unsqueeze(0)  
        
        return mask_tensor
    
    @staticmethod
    def mask_tf(mask_path):
        """处理掩码用于点采样和框生成
        Args:
            mask_path: 掩码图像路径
        Returns:
            torch.Tensor: 保持原始分辨率的二值掩码张量
        """
        mask = Image.open(mask_path).convert('L')
        mask_np = np.array(mask)
        mask_np = (mask_np > 128).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np)
        mask_tensor = mask_tensor.unsqueeze(0)  # 添加通道维度
        
        return mask_tensor

    @staticmethod
    def pixel_tf(img_path):
        # 使用 numpy 操作替代逐像素处理会更快
        img = np.array(Image.open(img_path).convert('L'))
        img[img != 0] = 255
        Image.fromarray(img).save(img_path)
        return img_path


    @staticmethod
    def init_point_sampling(mask, bboxes, get_point=1):
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()

        # Get coordinates of black/white pixels
        fg_coords = np.argwhere(mask == 1)[:, ::-1][:,:2]
        bg_coords = np.argwhere(mask == 0)[:, ::-1][:,:2]
        fg_size = len(fg_coords)
        bg_size = len(bg_coords)
        if get_point == 1:
            if fg_size > 0:
                index = np.random.randint(fg_size)
                fg_coord = fg_coords[index]
                label = 1
            else:
                index = np.random.randint(bg_size)
                bg_coord = bg_coords[index]
                label = 0
            return torch.as_tensor([fg_coord.tolist()], dtype=torch.int), torch.as_tensor([label], dtype=torch.int)
        else:
            num_fg = get_point -1
            num_bg = get_point - num_fg
            fg_indices = np.random.choice(fg_size, size=num_fg, replace=True)
            bg_indices = np.random.choice(bg_size, size=num_bg, replace=True)
            fg_coords = fg_coords[fg_indices]
            bg_coords = bg_coords[bg_indices]
            coords = np.concatenate([fg_coords, bg_coords], axis=0)
            labels = np.concatenate([np.ones(num_fg), np.zeros(num_bg)]).astype(int)
            coords, labels = torch.as_tensor(coords), torch.as_tensor(labels)
            return coords, labels
    

    @staticmethod
    def get_boxes_from_mask(mask, box_num=1):
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()
        
        if len(mask.shape) > 2:
            mask = mask.squeeze()

        try:
            label_img = measure.label(mask, connectivity=2)
            regions = measure.regionprops(label_img)
            
            if not regions:
                return torch.as_tensor([(0, 0, mask.shape[1], mask.shape[0])] * box_num)
            if len(regions) > box_num:
                regions = sorted(regions, key=lambda x: x.area, reverse=True)[:box_num]            
            boxes = []
            for region in regions:
                min_row, min_col, max_row, max_col = region.bbox
                boxes.append((min_col, min_row, max_col, max_row))            
            while len(boxes) < box_num:
                boxes.append(boxes[0] if boxes else (0, 0, mask.shape[1], mask.shape[0]))          
            return torch.as_tensor(boxes[:box_num])
        
        except Exception as e:
            print(f"Error in get_boxes_from_mask: {e}")
            return torch.as_tensor([(0, 0, mask.shape[1], mask.shape[0])] * box_num)
    

    def visualize_sample(self, idx):
        """可视化数据集中的样本
        Args:
            idx: 样本索引
        """
        data = self.__getitem__(idx)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        img = data['images'].permute(1, 2, 0)  # CHW -> HWC
        axes[0, 0].imshow(img)
        axes[0, 0].set_title('Original Image')
       
        mask = data['masks'][0]  
        axes[0, 1].imshow(mask, cmap='gray')
        axes[0, 1].set_title(f'Mask (unique values: {torch.unique(mask).numpy()})')       
        axes[0, 2].imshow(img)
        
        points = data['point_coords']
        labels = data['point_labels']
        for point, label in zip(points, labels):
            color = 'red' if label == 0 else 'green'
            axes[0, 2].scatter(point[0], point[1], c=color, s=100)
        
        boxes = data['bboxes']
        for box in boxes:
            x1, y1, x2, y2 = box.numpy()
            width = x2 - x1
            height = y2 - y1
            rect = plt.Rectangle((x1, y1), width, height, fill=False, color='blue')
            axes[0, 2].add_patch(rect)
        axes[0, 2].set_title('Image + Points + Boxes')
        
        info_text = (
            f"Image shape: {data['images'].shape}\n"
            f"Mask shape: {data['masks'].shape}\n"
            f"Number of points: {len(data['point_coords'])}\n"
            f"Number of boxes: {len(data['bboxes'])}\n"
            f"Point labels: {data['point_labels'].numpy()}\n"
            f"Point coords:\n{data['point_coords'].numpy()}\n"
            f"Box coords:\n{data['bboxes'].numpy()}"
        )
        axes[1, 0].text(0.1, 0.1, info_text, fontsize=10)
        axes[1, 0].axis('off')
        
        mask_info = (
            f"Mask statistics:\n"
            f"Min value: {mask.min().item()}\n"
            f"Max value: {mask.max().item()}\n"
            f"Mean value: {mask.mean().item():.4f}\n"
            f"Unique values: {torch.unique(mask).numpy()}\n"
            f"Foreground ratio: {(mask > 0.5).float().mean().item():.4f}"
        )
        axes[1, 1].text(0.1, 0.1, mask_info, fontsize=10)
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        save_dir = os.path.join(self.out_dir, 'debug')
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f'sample_{idx}.png'))
        plt.close()
        
        print(f"调试图像已保存到 {save_dir}/sample_{idx}.png")
    
    

class Drawmask:
    def show_mask(mask, ax, random_color=False):
        if random_color:
            color = np.concatenate([np.random.random(3), np.array([0.5])], axis=0)
        else:
            color = np.array([1, 0, 0,0.5 ])
        h, w = mask.shape[-2:]
        mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
        ax.imshow(mask_image)
        
    def show_points(coords, labels, ax, marker_size=375):
        pos_points = coords[labels==1]
        neg_points = coords[labels==0]
        ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
        ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   
        
    def show_box(box, ax):
        x0, y0 = box[0], box[1]
        w, h = box[2] - box[0], box[3] - box[1]
        ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))   


class TestDataset(Dataset):
    def __init__(self, cfg):
        self.img_dir = cfg.dataset.img_dir
        self.test_gt_dir = cfg.dataset.test_gt_dir
        self.test_list = cfg.dataset.test_list
        self.orig_gt_dir = cfg.dataset.gt_img_dir
        self.sample_num = cfg.dataset.sample_num

        self.image_paths = []
        self.seg_mask_paths = []
        self.orig_mask_paths = []
        
        try:
            with open(self.test_list, 'r') as f:
                img_names = [line.strip() for line in f.readlines()]                
            for img_name in img_names:
                img_path = os.path.join(self.img_dir, img_name + '.jpg')
                seg_gt_path = os.path.join(self.test_gt_dir, img_name + '.png')
                orig_gt_path = os.path.join(self.orig_gt_dir, img_name + '.png')
                if os.path.exists(img_path) and os.path.exists(seg_gt_path):
                    self.image_paths.append(img_path)
                    self.seg_mask_paths.append(seg_gt_path)                    
                    self.orig_mask_paths.append(orig_gt_path)
        except FileNotFoundError:
            raise FileNotFoundError(f"数据分割文件未找到: {self.test_list}")            
        print(f"\n在{os.path.basename(self.test_list)}中找到 {len(self.image_paths)} 张图片")

    def __len__(self):
        return len(self.image_paths)


    def __getitem__(self, idx):
        try:
            img_path = self.image_paths[idx]
            seg_mask_path = self.seg_mask_paths[idx]
            orig_mask_path = self.orig_mask_paths[idx]
            
            img = Image.open(img_path)
            transform = transforms.ToTensor()
            img_data = transform(img)
            
            mask_orig = WTDataset.mask_tf(orig_mask_path)
            mask_seg = WTDataset.mask_tf(seg_mask_path)
            if torch.all(mask_seg == 0) or torch.all(mask_seg == 1):
                return self.__getitem__((idx + 1) % len(self))
            
            bboxes = WTDataset.get_boxes_from_mask(mask_seg)                
            input_point, input_label = WTDataset.init_point_sampling(mask_seg, bboxes,self.sample_num)
           
            mask_sam = WTDataset.maskinput(seg_mask_path)
             
            return {
                "images": img_data,
                "masks": mask_sam,
                "point_coords": input_point,
                "point_labels": input_label,
                "bboxes": bboxes,
                "real_masks": mask_orig
            }
        except Exception as e:
            print(f"处理样本 {idx} 时出错: {str(e)}，尝试下一个样本")
            return self.__getitem__((idx + 1) % len(self))        


def load_train_datasets(cfg):
    """单独加载训练集数据加载器"""
    train_dataset = WTDataset(cfg, cfg.dataset.train_split)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    return train_dataloader


def load_val_dataset(cfg):
    """单独加载验证集数据加载器"""
    val_dataset = WTDataset(cfg, cfg.dataset.val_split)
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    return val_dataloader


def load_test_dataset(cfg):
    """单独加载测试集数据加载器"""
    test_dataset = TestDataset(cfg)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    return test_dataloader
