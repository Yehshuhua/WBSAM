from PIL import Image
import numpy as np

class ComputeMetrics:

    @staticmethod
    def intersect_and_union(pred_label,
                            label,
                            num_classes,
                            ignore_index,
                            label_map=dict(),
                            reduce_zero_label=False):

        if isinstance(pred_label, str):
            pred_label = np.load(pred_label)

        if isinstance(label, str):
            label = np.array(Image.open(label))
        # modify if custom classes
        if label_map is not None:
            for old_id, new_id in label_map.items():
                label[label == old_id] = new_id
        if reduce_zero_label:
            # avoid using underflow conversion
            label[label == 0] = 255
            label = label - 1
            label[label == 254] = 255

        mask = (label != ignore_index)
        pred_label = pred_label[mask]
        label = label[mask]

        intersect = pred_label[pred_label == label]
        area_intersect, _ = np.histogram(
            intersect, bins=np.arange(num_classes + 1))
        area_pred_label, _ = np.histogram(
            pred_label, bins=np.arange(num_classes + 1))
        area_label, _ = np.histogram(label, bins=np.arange(num_classes + 1))
        area_union = area_pred_label + area_label - area_intersect

        return area_intersect, area_union, area_pred_label, area_label

    @staticmethod
    def total_intersect_and_union(results,
                                gt_seg_maps,
                                num_classes,
                                ignore_index,
                                label_map=dict(),
                                reduce_zero_label=False):
 
        num_imgs = len(results)
        assert len(gt_seg_maps) == num_imgs
        total_area_intersect = np.zeros((num_classes, ), dtype=float)
        total_area_union = np.zeros((num_classes, ), dtype=float)
        total_area_pred_label = np.zeros((num_classes, ), dtype=float)
        total_area_label = np.zeros((num_classes, ), dtype=float)
        for i in range(num_imgs):
            area_intersect, area_union, area_pred_label, area_label = \
                ComputeMetrics.intersect_and_union(results[i], gt_seg_maps[i], num_classes,
                                    ignore_index, label_map, reduce_zero_label)
            total_area_intersect += area_intersect
            total_area_union += area_union
            total_area_pred_label += area_pred_label
            total_area_label += area_label
        return total_area_intersect, total_area_union, \
            total_area_pred_label, total_area_label

    @staticmethod
    def mean_iou(results,
                gt_seg_maps,
                num_classes,
                ignore_index,
                nan_to_num=None,
                label_map=dict(),
                reduce_zero_label=False):

        all_acc, acc, iou,f1,recall,precision = ComputeMetrics.eval_metrics(
            results=results,
            gt_seg_maps=gt_seg_maps,
            num_classes=num_classes,
            ignore_index=ignore_index,
            metrics=['mIoU'],
            nan_to_num=nan_to_num,
            label_map=label_map,
            reduce_zero_label=reduce_zero_label)
        return all_acc, acc, iou,f1,recall,precision

    @staticmethod
    def eval_metrics(results,
                    gt_seg_maps,
                    num_classes,
                    ignore_index,
                    metrics=['mIoU'],
                    nan_to_num=None,
                    label_map=dict(),
                    reduce_zero_label=False):

        eps = 1e-6
        total_area_intersect, total_area_union, total_area_pred_label, \
            total_area_label = ComputeMetrics.total_intersect_and_union(results, gt_seg_maps,
                                                        num_classes, ignore_index,
                                                        label_map,
                                                        reduce_zero_label)
        all_acc = total_area_intersect.sum() / (total_area_label.sum() + eps)
        acc = total_area_intersect / (total_area_label + eps)
        ret_metrics = [all_acc, acc]

        for metric in metrics:
            if metric == 'mIoU':
                iou = total_area_intersect / (total_area_union + eps)
                ret_metrics.append(iou)
            elif metric == 'mDice':
                dice = 2 * total_area_intersect / (
                    total_area_pred_label + total_area_label + eps)
                ret_metrics.append(dice)
        
        tp = total_area_intersect 
        fp = total_area_pred_label - total_area_intersect 
        fn = total_area_label - total_area_intersect 
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1_score = 2 * precision * recall / (precision + recall + eps)

        ret_metrics.append(f1_score)
        ret_metrics.append(recall)
        ret_metrics.append(precision)

        if nan_to_num is not None:
            ret_metrics = [
                np.nan_to_num(metric, nan=nan_to_num) for metric in ret_metrics
            ]
        return ret_metrics