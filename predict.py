import argparse
import logging
import os
import numpy as np
import torch
import torch.nn.functional as F
import torchsummary as summary
from torch.utils.data import DataLoader, random_split
from PIL import Image
from torchvision import transforms
from unet import UNet,msUNet
from unet import UNet2Plus
from unet import UNet3Plus, UNet3Plus_DeepSup, UNet3Plus_DeepSup_CGM
from utils.data_vis import plot_img_and_mask
from utils.dataset import BasicDataset
from utils.eval import eval_net, seg_cls_eval_net


def predict_img(unet_type, net, full_img, device, scale_factor=1, out_threshold=0.5):
    net.eval()
    img = torch.from_numpy(BasicDataset.preprocess(unet_type, full_img, scale_factor))
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        pred, output = net(img)
        if net.n_classes > 1:
            probs = F.softmax(output, dim=1)
        else:
            probs = torch.sigmoid(output)

        probs = probs.squeeze(0)
        tf = transforms.Compose([transforms.ToPILImage(), transforms.Resize(full_img.size[1]),
                                 transforms.ToTensor()])
        probs = tf(probs.cpu())
        full_mask = probs.squeeze().cpu().numpy()
    return pred, full_mask > out_threshold


def get_args():
    parser = argparse.ArgumentParser(description='Predict masks from input images',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--gpu_id', '-g', metavar='G', type=int, default=0, help='Number of gpu')
    parser.add_argument('--unet_type', '-u', metavar='U', default='v0', help='UNet type is v1/v2/v3 (unet unet++ unet3+)')
    parser.add_argument('--model', '-m', default='./msUNet_ckpts/msNet_Lambda_0.9_CP_epoch84_loss_0.863663375377655.pth', metavar='FILE', help='Specify the file in which the model is stored')
    
    parser.add_argument('--input', '-i', metavar='INPUT', default="D:/data/Fibrosis_folders/seg_cls/imgs", help='filenames of input images')
    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+', help='Filenames of ouput images')
    
    parser.add_argument('--viz', '-v', action='store_true', help='Visualize the images as they are processed', default=True)
    parser.add_argument('--no-save', '-n', action='store_true', help='Do not save the output masks', default=True)
    
    parser.add_argument('--mask-threshold', '-t', type=float, help='Minimum probability value to consider a mask pixel white', default=0.5)
    parser.add_argument('--scale', '-s', type=float, help='Scale factor for the input images', default=0.5)
    return parser.parse_args()


def get_output_filenames(args):
    in_files = args.input
    out_files = []

    if not args.output:
        for f in in_files:
            pathsplit = os.path.splitext(f)
            out_files.append('{}_OUT{}'.format(pathsplit[0], pathsplit[1]))
    elif len(in_files) != len(args.output):
        logging.error('Input files and output files are not of the same length')
        raise SystemExit()
    else:
        out_files = args.output
    return out_files


def mask_to_image(mask):
    return Image.fromarray((mask * 255).astype(np.uint8))


if __name__ == '__main__':
    args = get_args()
    args.input = "D:/data/Fibrosis_folders/seg_cls/imgs"
    gpu_id = args.gpu_id 
    unet_type = args.unet_type    
    in_files = []
    out_files = []
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    if unet_type == 'v2':
        net = UNet2Plus(n_channels=3, n_classes=1)
    elif unet_type == 'v3':
        net = UNet3Plus(n_channels=3, n_classes=1)
        #net = UNet3Plus_DeepSup(n_channels=3, n_classes=1)
        #net = UNet3Plus_DeepSup_CGM(n_channels=3, n_classes=1)
    else:
        net = msUNet(n_channels=1, n_classes=1)

    logging.info('Loading model {}'.format(args.model))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logging.info(f'Using device {device}')
    net.to(device=device)
    net.load_state_dict(torch.load(args.model, map_location=device))
    logging.info('Model loaded !')
    test_dir = "D:/data/Fibrosis_folders/mini_figure/imgs/test"

    dir_img = "D:/data/Fibrosis_folders/mini_figure/imgs/test/"
    dir_mask = "D:/data/Fibrosis_folders/mini_figure/masks/test/"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    val = BasicDataset("v3", dir_img, dir_mask, 0.5)
    n_val = len(val)
    val_loader = DataLoader(val, batch_size=2, shuffle=False, pin_memory=True)
    for i in os.listdir(test_dir):
            for j in os.listdir(f'{test_dir}/{i}'):
                in_files.append([i,f'{test_dir}/{i}/{j}'])
                out_files.append(f'{j}')
    labels = []
    preds = []
    n_correct = 0
    for i, [label, fn] in enumerate(in_files):
        logging.info('\nPredicting image {} ...'.format(fn))
        img = Image.open(fn)
        pred, mask = predict_img(unet_type=unet_type, net=net, full_img=img, scale_factor=args.scale,
                           out_threshold=args.mask_threshold, device=device)
        labels.append(label)
        preds.append(pred)
        _, predicted = torch.max(pred, 1)
        if int(predicted.item()) == int(label):
            n_correct += 1
        if not args.no_save:
            out_fn = out_files[i]
            result = mask_to_image(mask)
            result.save(out_files[i])
            logging.info('Mask saved to {}'.format(out_files[i]))

        if args.viz:
            logging.info('Visualizing results for image {}, close to continue ...'.format(fn))
            plot_img_and_mask(img, mask, int(label), int(predicted.item()))

    # model_path = "./msUNet_ckpts/msNet_Lambda_0.1_CP_epoch229_loss_0.2858530580997467.pth"
    # net = msUNet(n_channels=1, n_classes=1)
    # net.to(device=device)
    # net.load_state_dict(torch.load(model_path, map_location=device))
    # print("L_0.1_msUNet: ", seg_cls_eval_net(net, val_loader, device, n_val))
    #
    # model_path = "./msUNet_ckpts/msNet_Lambda_0.3_CP_epoch449_loss_0.4359007775783539.pth"
    # net = msUNet(n_channels=1, n_classes=1)
    # net.to(device=device)
    # net.load_state_dict(torch.load(model_path, map_location=device))
    # print("L_0.3_msUNet: ", seg_cls_eval_net(net, val_loader, device, n_val))
    #
    # model_path = "./msUNet_ckpts/msNet_Lambda_0.5_CP_epoch261_loss_0.5176288485527039.pth"
    # net = msUNet(n_channels=1, n_classes=1)
    # net.to(device=device)
    # net.load_state_dict(torch.load(model_path, map_location=device))
    # print("L_0.5_msUNet: ", seg_cls_eval_net(net, val_loader, device, n_val))
    #
    # model_path = "./msUNet_ckpts/msNet_Lambda_0.7_CP_epoch361_loss_0.7962033152580261.pth"
    # net = msUNet(n_channels=1, n_classes=1)
    # net.to(device=device)
    # net.load_state_dict(torch.load(model_path, map_location=device))
    # print("L_0.7_msUNet: ", seg_cls_eval_net(net, val_loader, device, n_val))
    #
    # model_path = "./msUNet_ckpts/msNet_Lambda_0.9_CP_epoch84_loss_0.863663375377655.pth"
    # net = msUNet(n_channels=1, n_classes=1)
    # net.to(device=device)
    # net.load_state_dict(torch.load(model_path, map_location=device))
    # print("L_0.9_msUNet: ", seg_cls_eval_net(net, val_loader, device, n_val))