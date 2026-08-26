import os
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"   
import sys
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-mode', type=str, help='rgb or flow')
parser.add_argument('-load_model', type=str)
parser.add_argument('-root', type=str)
parser.add_argument('-gpu', type=str)
parser.add_argument('-save_dir', type=str)
parser.add_argument('-split', type=str)

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu

import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F # type: ignore
import torch.optim as optim # type: ignore
from torch.optim import lr_scheduler # type: ignore
import torchvision # type: ignore
from torchvision import datasets, transforms # type: ignore
import videotransforms


import numpy as np # type: ignore

from pytorch_i3d import InceptionI3d

from charades_dataset_full import Charades as Dataset


def run(max_steps=64e3, mode='', root='', split='', batch_size=1, load_model='', save_dir=''):
    print(f"Starting feature extraction (mode={mode}, split={split})")
    print(f"  data root: {root}")
    print(f"  save dir:  {save_dir}")
    print(f"  model:     {load_model}")
    print(f"  gpu:       {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")

    # setup dataset
    test_transforms = transforms.Compose([videotransforms.CenterCrop(224)])

    dataset = Dataset(split, 'training', root, mode, test_transforms, num=-1, save_dir=save_dir)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)

    val_dataset = Dataset(split, 'testing', root, mode, test_transforms, num=-1, save_dir=save_dir)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)    

    dataloaders = {'train': dataloader, 'val': val_dataloader}
    datasets = {'train': dataset, 'val': val_dataset}

    print(f"Loaded datasets: train={len(dataset)}, val={len(val_dataset)}")
    
    # setup the model
    if mode == 'flow':
        i3d = InceptionI3d(400, in_channels=2)
    else:
        i3d = InceptionI3d(400, in_channels=3)
    i3d.replace_logits(157)
    print(f"Loading model weights from {load_model}...")
    i3d.load_state_dict(torch.load(load_model))
    i3d.cuda()
    print("Model loaded and moved to GPU.")

    for phase in ['train', 'val']:
        i3d.train(False)  # Set model to evaluate mode
        num_videos = len(datasets[phase])
        processed = 0
        skipped = 0
        print(f"\nProcessing {phase} split ({num_videos} videos)...")
                
        tot_loss = 0.0
        tot_loc_loss = 0.0
        tot_cls_loss = 0.0
                    
        # Iterate over data.
        for data in dataloaders[phase]:
            # get the inputs
            inputs, labels, name = data
            video_name = name[0]
            if os.path.exists(os.path.join(save_dir, video_name+'.npy')):
                skipped += 1
                print(f"  [{phase}] Skipping {video_name} (features already exist)")
                continue

            b,c,t,h,w = inputs.shape
            print(f"  [{phase}] Extracting features for {video_name} ({t} frames)...")
            if t > 1600:
                features = []
                chunk_starts = list(range(1, t-56, 1600))
                for chunk_idx, start in enumerate(chunk_starts, start=1):
                    end = min(t-1, start+1600+56)
                    start = max(1, start-48)
                    print(f"    chunk {chunk_idx}/{len(chunk_starts)} (frames {start}:{end})")
                    with torch.no_grad():
                        ip = torch.from_numpy(inputs.numpy()[:,:,start:end]).cuda()
                        features.append(i3d.extract_features(ip).squeeze(0).permute(1,2,3,0).cpu().numpy())
                np.save(os.path.join(save_dir, video_name), np.concatenate(features, axis=0))
            else:
                with torch.no_grad():
                    inputs = inputs.cuda()
                    features = i3d.extract_features(inputs)
                np.save(os.path.join(save_dir, video_name), features.squeeze(0).permute(1,2,3,0).cpu().numpy())
            processed += 1
            print(f"  [{phase}] Saved features for {video_name}")

        print(f"Finished {phase} split: {processed} extracted, {skipped} skipped.")

    print("\nFeature extraction complete.")


if __name__ == '__main__':
    # need to add argparse
    run(mode=args.mode, root=args.root, split=args.split, load_model=args.load_model, save_dir=args.save_dir)
