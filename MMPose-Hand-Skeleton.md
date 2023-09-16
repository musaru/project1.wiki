![Uploading i
![MMPose Hand Gesture](https://github.com/musaru/project1/assets/2803163/c8d6c11d-b981-4094-b169-691f6477f1a4)
mage.png…]()

[[[ 713.63333526 1002.19305381]
  [ 724.35940894 1002.19305381]
  [ 748.91647238  966.9099167 ]
  [ 776.29618677  956.74837321]
  [ 800.00645491  947.71589011]
  [ 722.10128817  927.11053804]
  [ 765.287848    925.13468236]
  [ 787.86905575  935.57849094]
  [ 809.03893802  941.22379288]
  [ 743.55343553  920.33617571]
  [ 757.10216019  907.06971616]
  [ 793.79662278  890.41607544]
  [ 811.29705879  875.17376021]
  [ 752.86818373  918.36032003]

Example Code:
# Copyright (c) OpenMMLab. All rights reserved.
import torch
print(torch.cuda.is_available())

import os
os.getcwd()
print(os.getcwd())
#os.chdir('PD-House-Data/mmpose/mmpose')
os.chdir('/home/musa/Parkinson_Project/PD-House-Data/mmpose/')
os.getcwd()

import mimetypes
import os
import time
from argparse import ArgumentParser

import cv2
import json_tricks as json
import mmcv
import mmengine
import numpy as np

from mmpose.apis import inference_topdown
from mmpose.apis import init_model as init_pose_estimator
from mmpose.evaluation.functional import nms
from mmpose.registry import VISUALIZERS
from mmpose.structures import merge_data_samples, split_instances
from mmpose.utils import adapt_mmdet_pipeline

import csv
import numpy as np
import glob
import os
import json

import csv
import numpy as np
import glob
import os
import json
from scipy.spatial import distance

def calculate_angle(a,b,c):
    a = np.array(a) # First
    b = np.array(b) # Mid
    c = np.array(c) # End
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle >180.0:
        angle = 360-angle
        
    return angle

try:
    from mmdet.apis import inference_detector, init_detector
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False


def process_one_image(args,
                      img,
                      detector,
                      pose_estimator,
                      visualizer=None,
                      show_interval=0):
    """Visualize predicted keypoints (and heatmaps) of one image."""

    # predict bbox
    det_result = inference_detector(detector, img)
    pred_instance = det_result.pred_instances.cpu().numpy()
    bboxes = np.concatenate(
        (pred_instance.bboxes, pred_instance.scores[:, None]), axis=1)
    bboxes = bboxes[np.logical_and(pred_instance.labels == args.det_cat_id,
                                   pred_instance.scores > args.bbox_thr)]
    bboxes = bboxes[nms(bboxes, args.nms_thr), :4]

    # predict keypoints
    pose_results = inference_topdown(pose_estimator, img, bboxes)
    data_samples = merge_data_samples(pose_results)

    # show the results
    if isinstance(img, str):
        img = mmcv.imread(img, channel_order='rgb')
    elif isinstance(img, np.ndarray):
        img = mmcv.bgr2rgb(img)

    if visualizer is not None:
        visualizer.add_datasample(
            'result',
            img,
            data_sample=data_samples,
            draw_gt=False,
            draw_heatmap=args.draw_heatmap,
            draw_bbox=args.draw_bbox,
            show_kpt_idx=args.show_kpt_idx,
            skeleton_style=args.skeleton_style,
            show=args.show,
            wait_time=show_interval,
            kpt_thr=args.kpt_thr)

    # if there is no instance detected, return None
    return data_samples.get('pred_instances', None)

Task_no=1; Task_name="Finger Tapping right"
#Task_no=2; Task_name="Finger Tapping left"
path='/home/musa/Parkinson_Project/PD-House-Data/Rotated_Victor/Cropping_Vedio/Croped/*/*_'+Task_name+'_*.*' 

print(path)
files = glob.glob(path)
print(files)
stride_x=1500
stride_y=0
for f in sorted(files):
    Task=Task_no
    Task_name=Task_name
    SubjectNumber=(f.replace('\\', '/')).split('/')[-2]
    name_string=(f.replace('\\', '/')).split('/')[-1].split('_')[0:2]
    print(name_string)
    task=str(Task)+'_'+Task_name
    subject=SubjectNumber
    print(subject)
    print('Subject:', subject,'Task:',task)
    outdirectory="/home/musa/Parkinson_Project/PD-House-Data/Processed_crop_data/MMPose_function"
    Task='Task_'+str(task)
    
    f_output_path=os.path.join(outdirectory,Task,subject)
    isExist = os.path.exists(f_output_path)
    if not isExist:
       os.makedirs(f_output_path)
    out_path=f_output_path
    parser = ArgumentParser()
    parser.add_argument('--det-config',default='demo/mmdetection_cfg/rtmdet_nano_320-8xb32_hand.py', help='Config file for detection')
    parser.add_argument('--det-checkpoint', default='demo/mmdetection_check/rtmdet_nano_8xb32-300e_hand-267f9c8f.pth',help='Checkpoint file for detection')
    parser.add_argument('--pose-config',default='configs/hand_2d_keypoint/rtmpose/hand5/rtmpose-m_8xb256-210e_hand5-256x256.py', help='Config file for pose')
    parser.add_argument('--pose-checkpoint',default='checkpoint/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.pth', help='Checkpoint file for pose')
    parser.add_argument(
        '--input', type=str, default=f, help='Image/Video file')
    parser.add_argument(
        '--show',
        action='store_true',
        default=False,
        #default=True,
        help='whether to show img')
    parser.add_argument(
        '--show1',
        action='store_true',
        #default=False,
        default=True,
        help='whether to show img')
    
    parser.add_argument(
        '--output-root',
        type=str,
        default=out_path,
        help='root of the output img file. '
        'Default not saving the visualization images.')
    parser.add_argument(
        '--save-predictions',
        action='store_true',
        #default=False,
        default=True,
        help='whether to save predicted results')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--det-cat-id',
        type=int,
        default=0,
        help='Category id for bounding box detection model')
    parser.add_argument(
        '--bbox-thr',
        type=float,
        default=0.3,
        help='Bounding box score threshold')
    parser.add_argument(
        '--nms-thr',
        type=float,
        default=0.3,
        help='IoU threshold for bounding box NMS')
    parser.add_argument(
        '--kpt-thr',
        type=float,
        default=0.3,
        help='Visualizing keypoint thresholds')
    parser.add_argument(
        '--draw-heatmap',
        action='store_true',
        default=False,
        help='Draw heatmap predicted by the model')
    parser.add_argument(
        '--show-kpt-idx',
        action='store_true',
        default=False,
        help='Whether to show the index of keypoints')
    parser.add_argument(
        '--skeleton-style',
        default='mmpose',
        type=str,
        choices=['mmpose', 'openpose'],
        help='Skeleton style selection')
    parser.add_argument(
        '--radius',
        type=int,
        default=3,
        help='Keypoint radius for visualization')
    parser.add_argument(
        '--thickness',
        type=int,
        default=1,
        help='Link thickness for visualization')
    parser.add_argument(
        '--show-interval', type=int, default=0, help='Sleep seconds per frame')
    parser.add_argument(
        '--alpha', type=float, default=0.8, help='The transparency of bboxes')
    parser.add_argument(
        '--draw-bbox', action='store_true', help='Draw bboxes of instances')

    assert has_mmdet, 'Please install mmdet to run the demo.'

    args = parser.parse_args()

    assert args.show or (args.output_root != '')
    assert args.input != ''
    assert args.det_config is not None
    assert args.det_checkpoint is not None

    output_file = None
    if args.output_root:
        mmengine.mkdir_or_exist(args.output_root)
        output_file = os.path.join(args.output_root,
                                   os.path.basename(args.input))
        if args.input == 'webcam':
            output_file += '.mp4'

    if args.save_predictions:
        assert args.output_root != ''
        args.pred_save_path = f'{args.output_root}/results_' \
            f'{os.path.splitext(os.path.basename(args.input))[0]}.json'

    # build detector
    detector = init_detector(
        args.det_config, args.det_checkpoint, device=args.device)
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)

    # build pose estimator
    pose_estimator = init_pose_estimator(
        args.pose_config,
        args.pose_checkpoint,
        device=args.device,
        cfg_options=dict(
            model=dict(test_cfg=dict(output_heatmaps=args.draw_heatmap))))

    # build visualizer
    pose_estimator.cfg.visualizer.radius = args.radius
    pose_estimator.cfg.visualizer.alpha = args.alpha
    pose_estimator.cfg.visualizer.line_width = args.thickness
    visualizer = VISUALIZERS.build(pose_estimator.cfg.visualizer)
    # the dataset_meta is loaded from the checkpoint and
    # then pass to the model in init_pose_estimator
    visualizer.set_dataset_meta(
        pose_estimator.dataset_meta, skeleton_style=args.skeleton_style)

    if args.input == 'webcam':
        input_type = 'webcam'
    else:
        input_type = mimetypes.guess_type(args.input)[0].split('/')[0]

    if input_type == 'image':

        # inference
        pred_instances = process_one_image(args, args.input, detector,
                                           pose_estimator, visualizer)

        if args.save_predictions:
            pred_instances_list = split_instances(pred_instances)

        if output_file:
            img_vis = visualizer.get_image()
            if args.show:
                mmcv.imwrite(mmcv.rgb2bgr(img_vis), output_file)

    elif input_type in ['webcam', 'video']:

        if args.input == 'webcam':
            cap = cv2.VideoCapture(0)
        else:
            cap = cv2.VideoCapture(args.input)

        video_writer = None
        pred_instances_list = []
        frame_idx = 0
        frame_idx = 0
        csv_path=out_path+'/'+subject+'_'+Task+'.csv'
        print(csv_path)
        with open(csv_path, 'w', newline='') as file:
            writer=csv.writer(file)
            value=[]
            while cap.isOpened():
                success, frame = cap.read()
                frame_idx += 1
    
                if not success:
                    break
    
                # topdown pose estimation
                pred_instances = process_one_image(args, frame, detector,
                                                   pose_estimator, visualizer,
                                                   0.001)
                try:
                
                    bboxes=pred_instances['bboxes']
                    kepoints=pred_instances['keypoints']
                except:
                    continue
                
                print(bboxes.shape[0])
                print(kepoints)
                print(kepoints[0])
                thumb_tip=kepoints[0][4]
                
                print(thumb_tip)
                
                if  bboxes.shape[0]==1:  #if one hand detected 
                    thumb_tip=kepoints[0][4]
                    index_tip=kepoints[0][8]
                    
                    thumb_pip=kepoints[0][3]
                    
                    index_pip=kepoints[0][6]
                    index_mcp=kepoints[0][5]
                        
                if  bboxes.shape[0]==2:  #if two hand  detected 
                        height_box1=abs(bboxes[0][1]-bboxes[0][3])
                        height_box2=abs(bboxes[1][1]-bboxes[1][3])
                        
                        if  height_box1> height_box2:
                            thumb_tip=kepoints[1][4]
                            index_tip=kepoints[1][8]
                            
                            thumb_pip=kepoints[1][3]
                            
                            index_pip=kepoints[1][6]
                            index_mcp=kepoints[1][5] 
                        else:
                            thumb_tip=kepoints[0][4]
                            index_tip=kepoints[0][8]
                            
                            thumb_pip=kepoints[0][3]
                            
                            index_pip=kepoints[0][6]
                            index_mcp=kepoints[0][5]
                else: ##if multiple hand  detected 
                    thumb_tip=kepoints[0][4]
                    index_tip=kepoints[0][8]
                    
                    thumb_pip=kepoints[0][3]
                    
                    index_pip=kepoints[0][6]
                    index_mcp=kepoints[0][5]
                    
                    
                thumb_tip=tuple(thumb_tip)
                index_tip=tuple(index_tip)
                print(thumb_tip,index_tip)
                finger_tapping_d = distance.cityblock(thumb_tip, index_tip)
                index_finger_distance=distance.cityblock(index_tip, index_mcp)                
                mcp_angle=calculate_angle(index_pip,index_mcp,thumb_pip)                
                mcp_angle=round(mcp_angle,2)           
    
                thumb_tip=tuple(int(element) for element in thumb_tip)       
                index_tip=tuple(int(element) for element in index_tip) 
                thumb_pip=tuple(int(element) for element in thumb_pip) 
                index_pip=tuple(int(element) for element in index_pip) 
                index_mcp=tuple(int(element) for element in index_mcp) 
                    
                    
                if args.save_predictions:
                       pred_instances_list.append(
                            dict(
                                frame_id=frame_idx,
                                instances=split_instances(pred_instances)))
                    #except:
                    #      pass
                #print("pred_instances_list:",len(pred_instances_list))
                print(pred_instances)
    
                # output videos
                
    
                if output_file:
                    frame_vis = visualizer.get_image()
                    cv2.line(frame_vis, thumb_tip, index_tip, (0, 51, 204 ), 9)
                    cv2.line(frame_vis, index_pip,index_mcp, (0, 153, 0 ), 9)
                    cv2.line(frame_vis, index_mcp,thumb_pip, (0, 153, 0 ), 9)
                    
                    cv2.putText(frame_vis, 'Subject:{}-Task:{}'.format(subject,Task_no), (10,50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255),2,  cv2.LINE_AA)
                    
                    cv2.putText(frame_vis, 'Tapping-D={}'.format(finger_tapping_d), (10,120), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 51, 204),5,  cv2.LINE_AA)  #blue color            
                    
                    cv2.putText(frame_vis, 'MCP_Angle={}'.format(mcp_angle), (10,200), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 153, 0),5,  cv2.LINE_AA)  #blue color  
                    
                    
                    #cv2.putText(frame_vis, 'FrameId-{}'.format(frame_idx), (800,25),  cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0),1,  cv2.LINE_AA)
                    
                    value.append(finger_tapping_d)
                    value.append(mcp_angle)
                    value.append(index_finger_distance)
                    
    
                    if video_writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
                        video_writer = cv2.VideoWriter(
                            output_file,
                            fourcc,
                            25,  # saved fps
                            (frame_vis.shape[1], frame_vis.shape[0]))
    
                    video_writer.write(mmcv.rgb2bgr(frame_vis))
                    if args.show1:
                        cv2.imshow('frame_vis', mmcv.rgb2bgr(frame_vis))
    
                # press ESC to exit
                if cv2.waitKey(5) & 0xFF == 27:
                    break
                writer.writerow(value)
                #time.sleep(args.show_interval)
                value=[]
            #df    
            #close open cap   f        d
            #************************************************************************************************************************************************************************************************************************************************
            
        #close CSV 
        
            #time.sleep(args.show_interval)
        #;l; cap closing 
        
        if video_writer:
            video_writer.release()

        cap.release()

    else:
        args.save_predictions = False
        raise ValueError(
            f'file {os.path.basename(args.input)} has invalid format.')

    if args.save_predictions:
        with open(args.pred_save_path, 'w') as f:
            json.dump(
                dict(
                    meta_info=str(pose_estimator.dataset_meta),
                    instance_info=str(pred_instances_list)),
                f,
                indent='\t')
            
        
        print(f'predictions have been saved at {args.pred_save_path}')
    if args.show:
        cv2.destroyAllWindows()
    cv2.destroyAllWindows()
    cv2.destroyAllWindows()
    cv2.destroyAllWindows()

    #break

