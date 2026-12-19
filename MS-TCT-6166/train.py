import time
import argparse
import json
import math
import pickle
import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F # type: ignore
import torch.optim as optim # type: ignore
import numpy as np # type: ignore
import random
from utils import *
from apmeter import APMeter
import os

parser = argparse.ArgumentParser()
parser.add_argument('-mode', type=str, help='rgb or flow (or joint for eval)')
parser.add_argument('-train', type=str2bool, default='True', help='train or eval')
parser.add_argument('-comp_info', type=str)
parser.add_argument('-gpu', type=str, default='4')
parser.add_argument('-dataset', type=str, default='charades')
parser.add_argument('-rgb_root', type=str, default='no_root')
parser.add_argument('-flow_root', type=str, default='no_root')
parser.add_argument('-type', type=str, default='original')
parser.add_argument('-lr', type=str, default='0.1')
parser.add_argument('-epoch', type=str, default='50')
parser.add_argument('-model', type=str, default='')
parser.add_argument('-load_model', type=str, default='False')
parser.add_argument('-batch_size', type=str, default='False')
parser.add_argument('-num_clips', type=str, default='False')
parser.add_argument('-skip', type=str, default='False')
parser.add_argument('-num_layer', type=str, default='False')
parser.add_argument('-unisize', type=str, default='False')
parser.add_argument('-alpha_l', type=float, default='1.0')
parser.add_argument('-beta_l', type=float, default='1.0')
parser.add_argument('-output_dir', type=str, default='.', help='Directory for save_logit, save_model, and training_summary.json')
# Training recipe. Original MS-TCT recipe:
#   -optimizer adam -weight_decay 0 -scheduler plateau -warmup_epochs 0 -ema_decay 0 -grad_clip 0
parser.add_argument('-optimizer', type=str, default='adamw', choices=['adamw', 'adam'])
parser.add_argument('-weight_decay', type=float, default=0.05, help='not applied to biases and norm layers')
parser.add_argument('-scheduler', type=str, default='cosine', choices=['cosine', 'plateau'],
                    help='cosine: per-step warmup + cosine decay; plateau: halve LR when val loss stalls')
parser.add_argument('-warmup_epochs', type=int, default=5, help='linear LR warmup (cosine scheduler only)')
parser.add_argument('-ema_decay', type=float, default=0.999,
                    help='EMA of weights used for evaluation and saving; 0 disables')
parser.add_argument('-grad_clip', type=float, default=1.0, help='max gradient norm; 0 disables')
parser.add_argument('-num_workers', type=int, default=8, help='train dataloader workers')
args = parser.parse_args()

output_dir = os.path.abspath(args.output_dir)
logit_dir = os.path.join(output_dir, 'save_logit')
model_dir = os.path.join(output_dir, 'save_model')

# set random seed
SEED = 0
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print('Random_SEED:', SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)


batch_size = int(args.batch_size)


if args.dataset == 'charades':
    from charades_dataloader import Charades as Dataset
    from charades_dataloader import mt_collate_fn

    if str(args.unisize) == "True":
        print("uni-size padd all T to",args.num_clips)
        from charades_dataloader import collate_fn_unisize
        collate_fn_f = collate_fn_unisize(args.num_clips)
        collate_fn = collate_fn_f.charades_collate_fn_unisize
    else:
        from charades_dataloader import mt_collate_fn as collate_fn

    train_split = './data/charades.json'
    test_split = train_split
    rgb_root =  args.rgb_root if args.rgb_root != 'no_root' else '/rgb_feat_rgb' 
    flow_root = args.flow_root if args.flow_root != 'no_root' else '/flow_feat_path/' # optional
    # rgb_of=[rgb_root,flow_root]
    classes = 157


def load_data(train_split, val_split, root):
    # Load Data
    print('load data', root)

    pin_memory = device.type == 'cuda'
    if len(train_split) > 0:
        dataset = Dataset(train_split, 'training', root, batch_size, classes, int(args.num_clips), int(args.skip))
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                                 num_workers=args.num_workers, pin_memory=pin_memory,
                                                 collate_fn=collate_fn, persistent_workers=args.num_workers > 0)
        dataloader.root = root
    else:

        dataset = None
        dataloader = None

    # Test videos are evaluated whole, one at a time (no padding, no truncation).
    val_dataset = Dataset(val_split, 'testing', root, batch_size, classes, int(args.num_clips), int(args.skip))
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2,
                                                 pin_memory=pin_memory, collate_fn=mt_collate_fn)
    val_dataloader.root = root
    dataloaders = {'train': dataloader, 'val': val_dataloader}
    datasets = {'train': dataset, 'val': val_dataset}
    
    return dataloaders, datasets


def run(model, dataloaders, optimizer, sched, ema, num_epochs=50):
    since = time.time()
    best_val_map = 0.
    best_epoch = -1
    best_pkl_path = None
    best_model_path = None
    for epoch in range(num_epochs):
        since1 = time.time()
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)
        _, _ = train_step(model, optimizer, sched, ema, dataloaders['train'], epoch)
        # evaluate (and save) the weight average when EMA is enabled
        eval_net = ema.module if ema is not None else model
        prob_val, val_loss, val_map = val_step(eval_net, dataloaders['val'], epoch)
        if args.scheduler == 'plateau':
            sched.step(val_loss)
        # Time
        print("epoch", epoch, "Total_Time",time.time()-since, "Epoch_time",time.time()-since1,
              "lr", optimizer.param_groups[0]['lr'])

        if best_val_map < val_map:
            best_val_map = float(val_map)
            best_epoch = epoch
            print("epoch", epoch, "Best Val Map Update", best_val_map)
            epoch_pkl_path = os.path.join(logit_dir, str(epoch) + '.pkl')
            epoch_model_path = os.path.join(model_dir, str(epoch) + '.pt')
            best_pkl_path = os.path.join(logit_dir, 'best.pkl')
            best_model_path = os.path.join(model_dir, 'best.pt')
            pickle.dump(prob_val, open(epoch_pkl_path, 'wb'), pickle.HIGHEST_PROTOCOL)
            pickle.dump(prob_val, open(best_pkl_path, 'wb'), pickle.HIGHEST_PROTOCOL)
            print("logit_saved at:", epoch_pkl_path)
            print("best_logit_saved at:", best_pkl_path)
            torch.save(eval_net.state_dict(), epoch_model_path)
            torch.save(eval_net.state_dict(), best_model_path)
            print("model_saved at:", epoch_model_path)
            print("best_model_saved at:", best_model_path)

    summary = {
        'best_val_map': float(best_val_map),
        'best_epoch': best_epoch,
        'best_pkl_path': best_pkl_path,
        'best_model_path': best_model_path,
        'num_epochs': num_epochs,
        'hyperparameters': {
            'lr': float(args.lr),
            'batch_size': int(args.batch_size),
            'num_clips': int(args.num_clips),
            'skip': int(args.skip),
            'alpha_l': args.alpha_l,
            'beta_l': args.beta_l,
            'unisize': str(args.unisize),
            'optimizer': args.optimizer,
            'weight_decay': args.weight_decay,
            'scheduler': args.scheduler,
            'warmup_epochs': args.warmup_epochs,
            'ema_decay': args.ema_decay,
            'grad_clip': args.grad_clip,
        },
    }
    summary_path = os.path.join(output_dir, 'training_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print('training_summary_saved at:', summary_path)
    return summary


def run_network(model, data, epoch=0):
    inputs, mask, labels, other, hm = data
    inputs = inputs.to(device, non_blocking=True).squeeze(3).squeeze(3)
    mask = mask.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    hm = hm.to(device, non_blocking=True)

    outputs_final, out_hm = model(inputs, mask)

    # Logit
    probs_f = torch.sigmoid(outputs_final) * mask.unsqueeze(2)

    # Loss: averaged over real frames only, padded frames are ignored
    loss_h = focal_loss(out_hm, hm, mask)
    loss_f = F.binary_cross_entropy_with_logits(outputs_final, labels, reduction='none')
    loss_f = torch.sum(loss_f * mask.unsqueeze(2)) / torch.sum(mask)
    loss = args.alpha_l * loss_f + args.beta_l * loss_h

    return outputs_final, loss, probs_f


def train_step(model, optimizer, sched, ema, dataloader, epoch):
    model.train(True)
    tot_loss = 0.0
    num_iter = 0.
    apm = APMeter()
    for data in dataloader:
        optimizer.zero_grad(set_to_none=True)
        num_iter += 1

        outputs, loss, probs = run_network(model, data, epoch)
        apm.add(probs.detach().cpu().numpy()[0], data[2].numpy()[0])
        tot_loss += loss.item()

        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if args.scheduler == 'cosine':
            sched.step()
        if ema is not None:
            ema.update(model)

    train_map = 100 * apm.value().mean()
    print('epoch',epoch,'train-map:', train_map)
    apm.reset()

    epoch_loss = tot_loss / num_iter

    return train_map, epoch_loss


@torch.no_grad()
def val_step(model, dataloader, epoch):
    model.train(False)
    apm = APMeter()
    sampled_apm= APMeter()
    tot_loss = 0.0
    num_iter = 0.
    full_probs = {}

    # Iterate over data.
    for data in dataloader:
        num_iter += 1
        other = data[3]

        outputs, loss, probs = run_network(model, data, epoch)
        probs_np = probs.cpu().numpy()[0]
        if sum(data[1].numpy()[0])>25:
            p1,l1=sampled_25(probs_np,data[2].numpy()[0],data[1].numpy()[0])
            sampled_apm.add(p1,l1)

        apm.add(probs_np, data[2].numpy()[0])

        tot_loss += loss.item()

        # keep the class axis even for single-step videos
        probs_1 = mask_probs(probs_np,data[1].numpy()[0])

        full_probs[other[0][0]] = probs_1.T

    epoch_loss = tot_loss / num_iter
    val_map = torch.sum(100 * apm.value()) / torch.nonzero(100 * apm.value()).size()[0]
    sample_val_map = torch.sum(100 * sampled_apm.value()) / torch.nonzero(100 * sampled_apm.value()).size()[0]

    print('epoch',epoch,'Full-val-map:', val_map)
    print('epoch',epoch,'sampled-val-map:', sample_val_map)
    print(100 * sampled_apm.value())
    apm.reset()
    sampled_apm.reset()
    return full_probs, epoch_loss, val_map


if __name__ == '__main__':
    if args.mode == 'flow':
        print('flow mode', flow_root)
        dataloaders, datasets = load_data(train_split, test_split, flow_root)
    elif args.mode == 'rgb':
        print('RGB mode', rgb_root)
        dataloaders, datasets = load_data(train_split, test_split, rgb_root)

    if not os.path.exists(logit_dir):
        os.makedirs(logit_dir)

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    if args.train:

        if args.model == "MS_TCT":
            print("MS_TCT")
            from MSTCT.MSTCT_Model import MSTCT
            num_clips = int(args.num_clips)
            # C
            num_classes = classes
            # D = 256, gamma = 1.5 
            inter_channels=[256,384,576,864]
            # B
            num_block = 3
            # H
            head = 8
            # theta
            mlp_ratio = 8
            # D_0
            in_feat_dim = 1024
            # D_v
            final_embedding_dim = 512
            
            rgb_model = MSTCT(inter_channels, num_block, head, mlp_ratio, in_feat_dim, final_embedding_dim, num_classes)
            if args.load_model not in ('', 'False'):
                rgb_model.load_state_dict(torch.load(args.load_model, map_location='cpu'))
                print("loaded",args.load_model)

        rgb_model.to(device)

        lr = float(args.lr)
        num_epochs = int(args.epoch)

        # no weight decay on biases and LayerNorm parameters
        decay, no_decay = [], []
        for p in rgb_model.parameters():
            if p.requires_grad:
                (no_decay if p.ndim <= 1 else decay).append(p)
        param_groups = [{'params': decay, 'weight_decay': args.weight_decay},
                        {'params': no_decay, 'weight_decay': 0.0}]
        if args.optimizer == 'adamw':
            optimizer = optim.AdamW(param_groups, lr=lr)
        else:
            optimizer = optim.Adam(param_groups, lr=lr)

        if args.scheduler == 'plateau':
            lr_sched = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)
        else:
            steps_per_epoch = len(dataloaders['train'])
            total_steps = max(1, steps_per_epoch * num_epochs)
            warmup_steps = min(steps_per_epoch * args.warmup_epochs, total_steps)

            def lr_lambda(step):
                if step < warmup_steps:
                    return (step + 1) / warmup_steps
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

            lr_sched = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        ema = ModelEMA(rgb_model, args.ema_decay) if args.ema_decay > 0 else None

        run(rgb_model, dataloaders, optimizer, lr_sched, ema, num_epochs=num_epochs)
