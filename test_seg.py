import argparse
import logging
import os
import sys
import math
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
from torch import optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from unet import UNet, msUNet
from unet import UNet2Plus
from unet import UNet3Plus, UNet3Plus_DeepSup, UNet3Plus_DeepSup_CGM, msUNet3Plus
from utils.dataset import BasicDataset
from utils.eval import eval_net, seg_cls_eval_net

dir_img = "D:/data/Fibrosis_folders/mini_seg_cls/imgs/test/"
dir_mask = "D:/data/Fibrosis_folders/mini_seg_cls/masks/test/"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

val = BasicDataset("v3", dir_img, dir_mask, 0.5)
n_val = len(val)
val_loader = DataLoader(val, batch_size=2, shuffle=False, pin_memory=True)

# model_path = "./msUNet+++_ckpts/msNet_CP_epoch2_loss_0.7566529512405396.pth"
# net = msUNet3Plus(n_channels=1, n_classes=1)
# net.to(device=device)
# net.load_state_dict(torch.load(model_path, map_location=device))
# print("msUNet+++: ", seg_cls_eval_net(net, val_loader, device, n_val))
#
# model_path = "./ckpts_Only_UNet/CP_epoch1243_loss_0.13320672512054443.pth"
# net = UNet(n_channels=1, n_classes=1)
# net.to(device=device)
# net.load_state_dict(torch.load(model_path, map_location=device))
# print("UNet: ", eval_net(net, val_loader, device, n_val))

model_path = "./msUNet_ckpts/msNet_Lambda_0.3_CP_epoch6951_loss_0.28069284558296204.pth"
net = msUNet(n_channels=1, n_classes=1)
net.to(device=device)
net.load_state_dict(torch.load(model_path, map_location=device))
print("msUNet: ",seg_cls_eval_net(net, val_loader, device, n_val))

model_path = "./msUNet_ckpts/msNet_Lambda_0.1_CP_epoch229_loss_0.2858530580997467.pth"
net = msUNet(n_channels=1, n_classes=1)
net.to(device=device)
net.load_state_dict(torch.load(model_path, map_location=device))
print("msUNet: ",seg_cls_eval_net(net, val_loader, device, n_val))