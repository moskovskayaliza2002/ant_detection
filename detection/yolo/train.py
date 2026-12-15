import argparse
from ultralytics import YOLO
import yaml

def read_hyp_parameters(path):
    with open(path, 'r') as file:
        data = yaml.safe_load(file)
    return data

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--hyp_yaml', nargs='?', type=str, default='hyp.yaml', help='path for hyper parameters of training')
    args = parser.parse_args()
    
    hyp = read_hyp_parameters(args.hyp_yaml)
    model = YOLO(hyp['model'])
    model.train(data=hyp['data'],
                epochs=hyp['epochs'],
                patience=hyp['patience'],
                batch=hyp['batch'],
                imgsz=hyp['imgsz'],
                save=hyp['save'],
                save_period=hyp['save_period'],
                cache=hyp['cache'],
                device=hyp['device'],
                workers=hyp['workers'],
                project=hyp['project'],
                name=hyp['name'],
                exist_ok=hyp['exist_ok'],
                pretrained=hyp['pretrained'],
                optimizer=hyp['optimizer'],
                verbose=hyp['verbose'],
                seed=hyp['seed'],
                deterministic=hyp['deterministic'],
                single_cls=hyp['single_cls'],
                rect=hyp['rect'],
                cos_lr=hyp['cos_lr'],
                close_mosaic=hyp['close_mosaic'],
                resume=hyp['resume'],
                amp=hyp['amp'],
                fraction=hyp['fraction'],
                profile=hyp['profile'],
                freeze=hyp['freeze'],
                lr0=hyp['lr0'],
                lrf=hyp['lrf'],
                momentum=hyp['momentum'],
                weight_decay=hyp['weight_decay'],
                warmup_epochs=hyp['warmup_epochs'],
                warmup_momentum=hyp['warmup_momentum'],
                warmup_bias_lr=hyp['warmup_bias_lr'],
                box=hyp['box'],
                cls=hyp['cls'],
                dfl=hyp['dfl'],
                pose=hyp['pose'],
                kobj=hyp['kobj'],
                label_smoothing=hyp['label_smoothing'],
                nbs=hyp['nbs'],
                hsv_h=hyp['hsv_h'],
                hsv_s=hyp['hsv_s'],
                hsv_v=hyp['hsv_v'],
                degrees=hyp['degrees'],
                translate=hyp['translate'],
                scale=hyp['scale'],
                shear=hyp['shear'],
                perspective=hyp['perspective'],
                flipud=hyp['flipud'],
                fliplr=hyp['fliplr'],
                mosaic=hyp['mosaic'],
                mixup=hyp['mixup'],
                copy_paste=hyp['copy_paste'],
                overlap_mask=hyp['overlap_mask'],
                mask_ratio=hyp['mask_ratio'],
                dropout=hyp['dropout'],
                val=hyp['val'])
    
    #model = YOLO('yolov8n-pose.pt')
    #results = model.train(data='data/custom_data.yaml',imgsz=640,epochs=2,batch=4)
    
    
