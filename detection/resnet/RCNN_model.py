import os
import sys

# Make the project packages importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models import ResNet50_Weights
import os, json, cv2, numpy as np, matplotlib.pyplot as plt
import torch
from datetime import datetime
#from resnet.engine import train_one_epoch, evaluate
from detection.resnet.engine import train_one_epoch, evaluate
from torchvision.transforms import functional as F
from torch.utils.data import Dataset, DataLoader
# albumentations checks PyPI for updates on import (a warning and a network
# request); the check is not needed, so it is disabled.
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import albumentations as A # Library for augmentations
#import resnet.transforms, resnet.utils, resnet.engine, resnet.train
from detection.resnet import transforms, utils, engine, train
#from resnet.utils import collate_fn
from detection.resnet.utils import collate_fn
import torchvision
import argparse
import time
import gc

# ================================================= EDUCATIONAL VERSION  ================================================= 
### firstly set max_split_size_mb
# export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:128

# the following instructions https://medium.com/@alexppppp/how-to-train-a-custom-keypoint-detection-model-with-pytorch-d9af90e111da

# Функция, трансформирующая изображения во время обучения. Поворачивает на 90 градусов случайное количество раз и накладывает фильтры.
def train_transform():
    return A.Compose([
        A.Sequential([
            A.RandomRotate90(p=1), # Random rotation of an image by 90 degrees zero or more times
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, brightness_by_max=True, always_apply=False, p=1), # Random change of brightness & contrast
        ], p=1)
    ],
    keypoint_params=A.KeypointParams(format='xy'), # More about keypoint formats used in albumentations library read at https://albumentations.ai/docs/getting_started/keypoints_augmentation/
    bbox_params=A.BboxParams(format='pascal_voc', label_fields=['bboxes_labels']) # Bboxes should have labels, read more at https://albumentations.ai/docs/getting_started/bounding_boxes_augmentation/
    )

#@torch.no_grad()
#def evaluate_loss(model, data_loader, device):
#    val_loss = 0
#    with torch.no_grad():
#      for images, targets in data_loader:
#          images = list(image.to(device) for image in images)
#          targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
#          losses_dict, detections = eval_forward(model, images, targets)
#         
#          losses = sum(loss for loss in loss_dict.values())
#
#          val_loss += losses
#          
#    validation_loss = val_loss/ len(data_loader)    
#    return validation_loss


class ClassDataset(Dataset):
    def __init__(self, root, transform=None, demo=False):                
        self.root = root
        self.transform = transform
        self.demo = demo # Use demo=True if you need transformed and original images (for visualization purposes)
        self.imgs_files = sorted(os.listdir(os.path.join(root, "images")))
        self.bboxes_files = sorted(os.listdir(os.path.join(root, "bboxes")))
        self.keypoints_files = sorted(os.listdir(os.path.join(root, "keypoints")))
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root, "images", self.imgs_files[idx])
        bbox_path = os.path.join(self.root, "bboxes", self.bboxes_files[idx])
        keypoints_path = os.path.join(self.root, "keypoints", self.keypoints_files[idx])

        img_original = cv2.imread(img_path)
        img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)        
        
        bboxes_original = []
        keypoints_original = []
        
        with open(bbox_path) as f:
            for i in f:
                x_min, y_min, x_max, y_max = map(int, i[:-1].split(' '))
                bboxes_original.append([x_min, y_min, x_max, y_max])
                
        bboxes_labels_original = ['Ant' for _ in bboxes_original] 
        
        with open(keypoints_path) as f:
            for i in f:
                x_center_body, y_center_body, x_center_head, y_center_head = map(int, i[:-1].split(' '))
                visibility = 1
                keypoints_original.append([[x_center_body, y_center_body, visibility], [x_center_head, y_center_head, visibility]])

        if self.transform:   
            # Converting keypoints from [x,y,visibility]-format to [x, y]-format + Flattening nested list of keypoints            
            # For example, if we have the following list of keypoints for three objects (each object has two keypoints):
            # [[obj1_kp1, obj1_kp2], [obj2_kp1, obj2_kp2], [obj3_kp1, obj3_kp2]], where each keypoint is in [x, y]-format            
            # Then we need to convert it to the following list:
            # [obj1_kp1, obj1_kp2, obj2_kp1, obj2_kp2, obj3_kp1, obj3_kp2]
            keypoints_original_flattened = [el[0:2] for kp in keypoints_original for el in kp]
            
            # Apply augmentations
            transformed = self.transform(image=img_original, bboxes=bboxes_original, bboxes_labels=bboxes_labels_original, keypoints=keypoints_original_flattened)
            img = transformed['image']
            bboxes = transformed['bboxes']
            
            # Unflattening list transformed['keypoints']
            # For example, if we have the following list of keypoints for three objects (each object has two keypoints):
            # [obj1_kp1, obj1_kp2, obj2_kp1, obj2_kp2, obj3_kp1, obj3_kp2], where each keypoint is in [x, y]-format
            # Then we need to convert it to the following list:
            # [[obj1_kp1, obj1_kp2], [obj2_kp1, obj2_kp2], [obj3_kp1, obj3_kp2]]
            keypoints_transformed_unflattened = np.reshape(np.array(transformed['keypoints']), (-1,2,2)).tolist()

            # Converting transformed keypoints from [x, y]-format to [x,y,visibility]-format by appending original visibilities to transformed coordinates of keypoints
            keypoints = []
            for o_idx, obj in enumerate(keypoints_transformed_unflattened): # Iterating over objects
                obj_keypoints = []
                for k_idx, kp in enumerate(obj): # Iterating over keypoints in each object
                    # kp - coordinates of keypoint
                    # keypoints_original[o_idx][k_idx][2] - original visibility of keypoint
                    obj_keypoints.append(kp + [keypoints_original[o_idx][k_idx][2]])
                keypoints.append(obj_keypoints)
        
        else:
            img, bboxes, keypoints = img_original, bboxes_original, keypoints_original        
        
        # Convert everything into a torch tensor        
        bboxes = torch.as_tensor(bboxes, dtype=torch.float32)       
        target = {}
        target["boxes"] = bboxes
        target["labels"] = torch.as_tensor([1 for _ in bboxes], dtype=torch.int64) # all objects are glue tubes
        target["image_id"] = torch.tensor([idx])
        target["area"] = (bboxes[:, 3] - bboxes[:, 1]) * (bboxes[:, 2] - bboxes[:, 0])
        target["iscrowd"] = torch.zeros(len(bboxes), dtype=torch.int64)
        target["keypoints"] = torch.as_tensor(keypoints, dtype=torch.float32)        
        img = F.to_tensor(img)
        
        
        bboxes_original = torch.as_tensor(bboxes_original, dtype=torch.float32)
        target_original = {}
        target_original["boxes"] = bboxes_original
        target_original["labels"] = torch.as_tensor([1 for _ in bboxes_original], dtype=torch.int64) # all objects are glue tubes
        target_original["image_id"] = torch.tensor([idx])
        target_original["area"] = (bboxes_original[:, 3] - bboxes_original[:, 1]) * (bboxes_original[:, 2] - bboxes_original[:, 0])
        target_original["iscrowd"] = torch.zeros(len(bboxes_original), dtype=torch.int64)
        target_original["keypoints"] = torch.as_tensor(keypoints_original, dtype=torch.float32)        
        img_original = F.to_tensor(img_original)

        if self.demo:
            return img, target, img_original, target_original
        else:
            return img, target
    
    def __len__(self):
        return len(self.imgs_files)

# Модель, с предобученной магистралью, 2 классами и 2 ключевыми точками.
def get_model(num_keypoints, weights_path=None):
    
    anchor_generator = AnchorGenerator(sizes=(32, 64, 128, 256, 512), aspect_ratios=(0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0))
    #model = torchvision.models.detection.keypointrcnn_resnet50_fpn(pretrained=False,
    #                                                               pretrained_backbone=True,
    #                                                               num_keypoints=num_keypoints,
    #                                                               num_classes = 2,
    #                                                               rpn_anchor_generator=anchor_generator)
    
    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=None,
                                                                   weights_backbone='DEFAULT',
                                                                   num_keypoints=num_keypoints,
                                                                   num_classes = 2,
                                                                   rpn_anchor_generator=anchor_generator)
    if weights_path:
        if not sys.platform.startswith('linux'):
            weights_path = weights_path.replace('\\', '\\\\')
        if not torch.cuda.is_available():
            # weights_only=False is passed explicitly: torch >= 2.6 changes the default
            # and prints a FutureWarning; the checkpoint is a trusted state_dict.
            state_dict = torch.load(weights_path, map_location=torch.device('cpu'), weights_only=False)
        else:
            state_dict = torch.load(weights_path, weights_only=False)
        model.load_state_dict(state_dict)        
        
    return model

# Функция визуализирующая предсказанные аннотации, либо и предсказанные и оригинальные.
def visualize(image, bboxes, keypoints, image_original=None, bboxes_original=None, keypoints_original=None):
    fontsize = 12
    keypoints_classes_ids2names = {0: 'A', 1: 'H'}
    for bbox in bboxes:
        start_point = (bbox[0], bbox[1])
        end_point = (bbox[2], bbox[3])
        image = cv2.rectangle(image.copy(), start_point, end_point, (255,0,0), 2)
    
    for kps in keypoints:
        for idx, kp in enumerate(kps):
            image = cv2.circle(image.copy(), tuple(kp), 2, (255,0,0), 10)
            image = cv2.putText(image.copy(), " " + keypoints_classes_ids2names[idx], tuple(kp), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1, cv2.LINE_AA)
    if image_original is None and keypoints_original is None:
        plt.figure(figsize=(40,40))
        plt.imshow(image)
        plt.show(block=True)

    else:
        for bbox in bboxes_original:
            start_point = (bbox[0], bbox[1])
            end_point = (bbox[2], bbox[3])
            image_original = cv2.rectangle(image_original.copy(), start_point, end_point, (0,255,0), 2)
        
        for kps in keypoints_original:
            for idx, kp in enumerate(kps):
                image_original = cv2.circle(image_original, tuple(kp), 2, (0,255,0), 10)
                image_original = cv2.putText(image_original, " " + keypoints_classes_ids2names[idx], tuple(kp), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

        f, ax = plt.subplots(1, 2, figsize=(40, 20))

        ax[0].imshow(image_original)
        ax[0].set_title('Original image', fontsize=fontsize)

        ax[1].imshow(image)
        ax[1].set_title('Transformed image', fontsize=fontsize)
        plt.show(block=True)

# Функция обучения
def train_rcnn(num_epochs, root, device, train_batch_size, test_batch_size, optim, learning_rate, weight_decay, lr_step, aug):
    #device = torch.device('cpu')
    #device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    #KEYPOINTS_FOLDER_TEST = root + '/test_data'
    #KEYPOINTS_FOLDER_TRAIN = root + '/train_data'
    KEYPOINTS_FOLDER_TEST = root + '/Test_while_train_data'
    if aug:
        KEYPOINTS_FOLDER_TRAIN = root + '/Train_data_with_aug'
    else:
        KEYPOINTS_FOLDER_TRAIN = root + '/Train_data'
    SAVING_WEIGHTS_PATH = root + '/rcnn_models/'
    
    if not os.path.exists(SAVING_WEIGHTS_PATH):
        os.mkdir(SAVING_WEIGHTS_PATH)
    
    time_str = datetime.now().strftime("%Y%m%d-%H%M%S")
    dir = os.path.join(SAVING_WEIGHTS_PATH, time_str)
    if not os.path.exists(dir):
        os.mkdir(dir)
    
    SAVING_WEIGHTS_PATH += time_str
    
    dataset_train = ClassDataset(KEYPOINTS_FOLDER_TRAIN, transform=train_transform(), demo=False)
    dataset_test = ClassDataset(KEYPOINTS_FOLDER_TEST, transform=None, demo=False)

    data_loader_train = DataLoader(dataset_train, batch_size=4, shuffle=True, collate_fn=collate_fn) # on gpu 5
    gradient_accumulations = train_batch_size # real train batch gradient_accumulations
    data_loader_test = DataLoader(dataset_test, batch_size=test_batch_size, shuffle=False, collate_fn=collate_fn)
    
    model = get_model(num_keypoints = 2)
    model.to(device)
    
    params = [p for p in model.parameters() if p.requires_grad]
    if optim == 'sgd':
        optimizer = torch.optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
        
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=0.3)
    
    all_clas_loss = []
    all_bbox_loss = []
    all_kps_loss = []
    total_loss = []
    ep = []
    min_loss = float('inf')
    plt.ion()
    plt.show(block=False)
    batch_counter = 0
    for epoch in range(num_epochs * 8):
        _, dictionary = train_one_epoch(model, optimizer, data_loader_train, device, epoch, print_freq=1000)
        print(dictionary)
        batch_counter += 4
        
        loss_class = dictionary['loss_classifier'].item()
        loss_bbox = dictionary['loss_box_reg'].item()
        loss_keypoints = dictionary['loss_keypoint'].item()
        total = loss_class + loss_bbox + loss_keypoints
        all_clas_loss.append(loss_class)
        all_bbox_loss.append(loss_bbox)
        all_kps_loss.append(loss_keypoints)
        total_loss.append(total)

        ep.append(epoch)
        plt.cla()
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.plot(ep, all_clas_loss, label="Classification", linestyle = '--', color = 'green')
        plt.plot(ep, all_bbox_loss, label="Regression", linestyle = '-.', color = 'darkblue')
        plt.plot(ep, all_kps_loss, label="Keypoints", linestyle = '--', color = 'red')
        plt.plot(ep, total_loss, label="Total", linestyle = ':', color = 'black')
        plt.legend(loc="best")
        plt.gcf().canvas.draw_idle()
        plt.gcf().canvas.start_event_loop(0.3)
        
        if batch_counter % gradient_accumulations == 0:
            lr_scheduler.step()
            model.zero_grad()
            #validation_loss  = evaluate_loss(model, data_loader_test, device=device)
            #print(f"validation_loss: {validation_loss}")
            evaluate(model, data_loader_test, device)
            
        if total < min_loss:
            min_loss = total
            torch.save(model.state_dict(), SAVING_WEIGHTS_PATH + '/best_weights.pth')
        
        gc.collect()
        torch.cuda.empty_cache()
        
    plt.savefig(SAVING_WEIGHTS_PATH + '/loss.png')
    # Save model weights after training
    torch.save(model.state_dict(), SAVING_WEIGHTS_PATH + '/full_weights.pth')
    return model, SAVING_WEIGHTS_PATH


def write_info(filename, root, device, epoch, train_batch, test_batch, optim, lr, weight_decay, step, start, finish, aug):
    with open(filename, 'w') as file:
        file.write("Dataset: " + str(root) + "\n")
        file.write("Device: " + str(device) + "\n")
        file.write("Number of epoch: " + str(epoch) + "\n")
        file.write("Size of train batch: " + str(train_batch) + "\n")
        file.write("Size of test batch: " + str(test_batch) + "\n")
        file.write("Optimazer: " + str(optim) + "\n")
        file.write("Learning rate: " + str(lr) + "\n")
        file.write("Weight decay: " + str(weight_decay) + "\n")
        file.write("Step of lr (number epochs): " + str(step) + "\n")
        file.write("Augmentation: " + str(aug) + "\n")
        file.write("Started: " + start + " finished: " + finish + "\n")
        file.close()
    
if __name__ == '__main__':
    torch.cuda.empty_cache()
    
    parser = argparse.ArgumentParser()
    parser.add_argument('root_path', nargs='?', default='/home/ubuntu/ant_detection/new_dataset', help="Specify main directory", type=str)
    parser.add_argument('num_epoch', nargs='?', default=100, help="Specify number of epoch", type=int)
    parser.add_argument('train_batch_size', nargs='?', default=32, help="Specify batch size for train data", type=int)
    parser.add_argument('test_batch_size', nargs='?', default=4, help="Specify batch size for test data", type=int)
    parser.add_argument('device', nargs='?', default='gpu', help="Specify device type", type=str)
    args = parser.parse_args()
    parser.add_argument('optim', nargs='?', default='sgd', help="Specify optimazer type", type=str)
    parser.add_argument('learning_rate', nargs='?', default=0.0001, help="Specify learning rate", type=float)
    parser.add_argument('weight_decay', nargs='?', default=0.00005, help="Specify weight decay", type=float)
    parser.add_argument('lr_step', nargs='?', default=20, help="Specify learning rate step", type=int)
    args = parser.parse_args()
    parser.add_argument('augmentation', nargs='?', default=True, help="Specify learning rate step", type=bool)
    args = parser.parse_args()
    
    root_path = args.root_path
    num_epoch = args.num_epoch
    device = None
    #device = torch.device('cpu')
    if args.device == 'cpu':
        device = torch.device('cpu')
        print('*****************************DEVICE: CPU*****************************')
    else:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        if torch.cuda.is_available():
            print('*****************************DEVICE: GPU*****************************')
            print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
            print(f"CUDA version: {torch.version.cuda}")
            cuda_id = torch.cuda.current_device()
            print(f"ID of current CUDA device: {torch.cuda.current_device()}")
            print(f"Name of current CUDA device: {torch.cuda.get_device_name(cuda_id)}")
        
        else:
            print('*****************************DEVICE: CPU*****************************')
        
    #device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    # how to install and use cuda https://www.geeksforgeeks.org/how-to-set-up-and-run-cuda-operations-in-pytorch/
    # pytorch cuda installation https://pytorch.org/

    sec_start = time.time()
    struct_start = time.localtime(sec_start)
    start_time = time.strftime('%d.%m.%Y %H:%M', struct_start)

    model, weights_path = train_rcnn(num_epoch, root_path, device, args.train_batch_size, args.test_batch_size, args.optim, args.learning_rate, args.weight_decay, args.lr_step, args.augmentation)
    
    sec_finish = time.time()
    struct_finish = time.localtime(sec_finish)
    finish_time = time.strftime('%d.%m.%Y %H:%M', struct_finish)
    
    write_info(weights_path + '/info.txt', root_path, args.device,  args.num_epoch, args.train_batch_size, args.test_batch_size, args.optim, args.learning_rate, args.weight_decay,  args.lr_step, start_time, finish_time, args.augmentation)
    
    print(f'Started {start_time} Finished {finish_time}')
