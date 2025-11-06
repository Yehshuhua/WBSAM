import os
import sys

sys.path.insert(0, sys.path[0]+'/.')

import numpy as np
import cv2

from PIL import Image
import torch
import imgviz
import mmcv
from mmengine.dataset import Compose
from mmpl.registry import MODELS, VISUALIZERS
from mmpl.utils import register_all_modules
from configs.config import cfg
from modules.segment_anything import sam_model_registry

register_all_modules()

def save_colored_mask(mask, save_path):
    lbl_pil = Image.fromarray(mask.astype(np.uint8), mode="P")
    colormap = imgviz.label_colormap()
    lbl_pil.putpalette(colormap.flatten())
    lbl_pil.save(save_path)
from tqdm import tqdm
def find_contours(sub_mask):
    _, thresh = cv2.threshold(sub_mask, 0, 255, cv2.THRESH_BINARY)

    return cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]
import cv2
def fill_hollow_area(mask):

    _, binary_mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        contour_mask = np.zeros_like(binary_mask)
        masked_image = cv2.bitwise_and(binary_mask, binary_mask, mask=contour_mask)
    
        if np.any(masked_image == 0):
        
            cv2.drawContours(mask, [contour], 0, 1, -1)
    _, binary_mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if abs(cv2.contourArea(contour))<100*100 or cv2.boundingRect(contour)[2] < 100 or cv2.boundingRect(contour)[3] < 100:
            cv2.drawContours(mask, [contour], 0, 0, -1)   
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    _, binary_mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    

    for contour in contours:
        contour_mask = np.zeros_like(binary_mask)
        masked_image = cv2.bitwise_and(binary_mask, binary_mask, mask=contour_mask)
    
        if np.any(masked_image == 0):
            cv2.drawContours(mask, [contour], 0, 1, -1)
    return mask
def calculate_ac(true_positive, false_positive,false_negatives):
    precision = true_positive / (true_positive + false_positive)
    recall=true_positive / (true_positive + false_negatives)
    f1_score=2*precision*recall/(precision+recall)
    return precision,recall,f1_score

def construct_sample(img, pipeline):
    img = np.array(img)[:, :, ::-1]
    inputs = {
        'ori_shape': img.shape[:2],
        'img': img,
    }
    pipeline = Compose(pipeline)
    sample = pipeline(inputs)
    return sample



device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

def build_model(cp, model_cfg):
    model_cpkt = torch.load(cp, map_location='cpu')
    model = MODELS.build(model_cfg)
    model.load_state_dict(model_cpkt['state_dict'], strict=True)
    model.to(device=device)
    model.eval()
    return model




def cal_pr_f1(true_masks,pred_masks):
        
    pred_contours=find_contours(pred_masks)
    true_contours=find_contours(true_masks)
    iou_matrix = np.zeros((len(pred_contours), len(true_contours)))
    for idx in range(len(pred_contours)):
        for jdx in range(len(true_contours)):
            mask = np.zeros((1024, 1024), dtype=np.uint8)
            contour_pred_mask=cv2.drawContours(mask, pred_contours,idx, color=1, thickness=cv2.FILLED)
            mask = np.zeros((1024, 1024), dtype=np.uint8)
            contour_true_mask=cv2.drawContours(mask, true_contours,jdx, color=1, thickness=cv2.FILLED)

            intersection = np.logical_and(contour_pred_mask, contour_true_mask)
            union = np.logical_or(contour_pred_mask, contour_true_mask)
            iou = np.sum(intersection) / np.sum(union)
            iou_matrix[idx, jdx] = iou
    threshold = 0.0 
    true_positives_cnt=0
    false_positives_cnt=0
    for i in range(len(pred_contours)):
        best_match = np.argmax(iou_matrix[i])
        if iou_matrix[i, best_match] > threshold:
            true_positives_cnt+=1
            iou_matrix[:, best_match] = 0
        else:
            false_positives_cnt+=1
    false_negatives_cnt = len(true_contours)- true_positives_cnt 
    return true_positives_cnt,false_positives_cnt,false_negatives_cnt

if __name__ == "__main__":
    checkpoint = cfg.checkpoint
    model_type = cfg.model_type
    model = sam_model_registry[model_type](checkpoint=checkpoint)
    model.to(device=device)
    gt_folder=cfg.gt_img_dir
    im_folder=cfg.test_split

    sam_iou=[]
    sam_precision=[]
    sam_recall=[]
    sam_f1=[]

    seg_root_dir="./results_inference"
    if not os.path.exists(seg_root_dir):
        os.mkdir(seg_root_dir)
        
    
    cnt_idx=0
    SAM_bdata= np.zeros([len(os.listdir(im_folder)), 1024, 1024, 2]).astype(bool)

    sam_tp=0
    sam_fp=0
    sam_fn=0

    for im_file in tqdm(sorted(os.listdir(im_folder))):

        im = mmcv.imread(os.path.join(im_folder, im_file))
        sample = construct_sample(im, cfg.predict_pipeline)
        sample['inputs'] = [sample['inputs']]
        sample['data_samples'] = [sample['data_samples']]

        
        ground_truth = Image.open(gt_folder+im_file)
            
        ground_truth = np.array(ground_truth)

        height = im.shape[0]
        width = im.shape[1]

        one_image_mask=np.zeros((1024,1024),dtype=np.uint8)

        with torch.no_grad():
            outputs = model.predict_step(sample, batch_idx=0)
        masks=np.array(outputs[0].pred_sem_seg.data.cpu().numpy(), dtype=np.uint8)


        pred_masks =  masks.reshape(1024,1024)
        pred_boxes=[]
        pred_contours = find_contours(pred_masks)

        one_image_mask=np.zeros((1024,1024),dtype=np.uint8)

        for idx,contour in enumerate(pred_contours):
            contour_mask = np.zeros_like(pred_masks)

            cv2.drawContours(contour_mask, [contour], 0, 255, thickness=cv2.FILLED)

            contour_box=cv2.boundingRect(contour)
            contour_box=[contour_box[0],contour_box[1],contour_box[0]+contour_box[2],contour_box[1]+contour_box[3]]
            if abs(cv2.contourArea(contour)) > 100*100 and  contour_box[2]>100 and contour_box[3]>100:
                mask = np.zeros((height, width), dtype=np.uint8)
                one_image_mask+=cv2.drawContours(mask, pred_contours,idx, color=1, thickness=cv2.FILLED)
                pred_boxes.append(contour_box)
        one_image_mask[one_image_mask>1]=1

        temp=cal_pr_f1(ground_truth,one_image_mask)      
        sam_tp+=temp[0]
        sam_fp+=temp[1]
        sam_fn+=temp[2]
        

        save_colored_mask(one_image_mask.reshape(1024,1024), seg_root_dir+im_file)
        
        sam_pred=one_image_mask.reshape(1024,1024).copy()

        SAM_bdata[cnt_idx, :, :, 0] = ground_truth == 1
        SAM_bdata[cnt_idx, :, :, 1] = sam_pred == 1 

        cnt_idx+=1
    sam_iou.append(np.sum(SAM_bdata[..., 0] & SAM_bdata[..., 1])/np.sum(SAM_bdata[..., 0] | SAM_bdata[..., 1]))
    temp=calculate_ac(sam_tp,sam_fp,sam_fn)
    sam_precision.append(temp[0])
    sam_recall.append(temp[1])
    sam_f1.append(temp[2])
    print(f"IoU:{sam_iou[1]:.3f}, F1: {sam_f1[1]:.3f}, Recall: {sam_recall[1]:.3f}, Precision: {sam_precision[1]:.3f}")


