import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry
from segment_anything import SamPredictor
from segformer_pytorch import Segformer


class WBSAM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.segmap = Segformer()
        self.batch_norm = nn.BatchNorm2d(256)

    def setup(self):

        self.model = sam_model_registry[self.cfg.model.type](checkpoint=None)
        
        checkpoint = torch.load(self.cfg.model.sam_checkpoint)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        
        model_state_dict = self.model.state_dict()
        filtered_state_dict = {
            k: v for k, v in state_dict.items() 
            if k in model_state_dict and model_state_dict[k].shape == v.shape
        }        
        self.model.load_state_dict(filtered_state_dict, strict=False)
        
        self.model.train()
        
        for name, param in self.model.image_encoder.named_parameters():
            param.requires_grad = False            
        for name, param in self.model.image_encoder.named_parameters():
            if 'adapter' in name:
                param.requires_grad = True
                
        if self.cfg.model.freeze.prompt_encoder:
            for name, param in self.model.prompt_encoder.named_parameters():
                param.requires_grad = False

        if self.cfg.model.freeze.mask_decoder:
            for name, param in self.model.mask_decoder.named_parameters():
                param.requires_grad = False

    def forward(self, images, mask, point_coords, point_labels, bboxes = None):
        _, _, H, W = images.shape
        
        segformer_features = self.segmap(images)       
        image_embeddings = self.model.image_encoder(images)
        

        segformer_features = self.batch_norm(segformer_features)
        image_embeddings = self.batch_norm(image_embeddings)
        
        fused_embeddings = image_embeddings + segformer_features
        
        pred_masks = []
        ious = []
        for embedding, mask, coord, label, bbox in zip(fused_embeddings, mask, point_coords, point_labels, bboxes):
            bbox = bbox.unsqueeze(0)
            coord = coord.unsqueeze(0)
            label = label.unsqueeze(0)
            point = (coord, label)
            
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=point,
                boxes=bbox,
                masks=mask,
            )
            low_res_masks, iou_predictions = self.model.mask_decoder(
                image_embeddings=embedding.unsqueeze(0),
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            masks = F.interpolate(
                low_res_masks,
                (H, W),
                mode="bilinear",
                align_corners=False,
            )
            pred_masks.append(masks.squeeze(1))
            ious.append(iou_predictions)
        return pred_masks, ious
    
    def get_predictor(self):
        return SamPredictor(self.model)
