# coding:utf8

import csv
import os
import random

import numpy as np
import torch
import torch.nn.init as init
import torch.nn as nn
from scipy import stats

# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import transforms
import torch.nn.functional as F


# Process input of VGG16 to make it close to 256
def downsample(img1, img2, maxSize=256):
    _, channels, H, W = img1.shape
    f = int(max(1, np.round(max(H, W) / maxSize)))

    aveKernel = (torch.ones(channels, 1, f, f) / f ** 2).to(img1.device)
    img1 = F.conv2d(img1, aveKernel, stride=f, padding=0, groups=channels)
    img2 = F.conv2d(img2, aveKernel, stride=f, padding=0, groups=channels)
    # For an extremely Large image, the larger window will use to increase the receptive field.
    if f >= 5:
        win = 16
    else:
        win = 4
    return img1, img2, win, f


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def save_pred_label(csv_path, *list):
    infos = zip(*list)
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        for info in infos:
            writer.writerow(info)


def adjust_learning_rate(optimizer, epoch, step, rate, min_lr):
    lr = optimizer.param_groups[0]['lr']

    if lr <= min_lr:
        return

    if epoch % step == step - 1:
        cur_lr = lr * rate
        new_lr = cur_lr if cur_lr > min_lr else min_lr
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr


def weigth_init(m):
    if isinstance(m, (nn.Conv2d, nn.Conv3d)):
        init.kaiming_normal_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, nn.Linear):
        init.kaiming_normal_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.fill_(0)


def MOS_label(MOS, MOS_range):
    MOS_min, MOS_max = MOS_range
    label = (MOS - MOS_min) / (MOS_max - MOS_min)
    return label


def label_MOS(label, MOS_range):
    MOS_min, MOS_max = MOS_range
    MOS = label * (MOS_max - MOS_min) + MOS_min
    return MOS


def regression(x, y, lower_better=False, mode=2):
    from scipy.optimize import leastsq

    if isinstance(x, list):
        x = np.array(x, dtype=float)
    else:
        x = np.asarray(x, dtype=float)

    if lower_better:
        x = -x

    # 完整 min-max 归一化到 [0,1]，保证 logistic 初始参数在数据范围内
    x_min, x_max = x.min(), x.max()
    x_range = x_max - x_min
    if x_range < 1e-8:
        return x.copy()   # 预测值真常数，无法拟合，直接返回
    x = (x - x_min) / x_range   # x ∈ [0, 1]

    # 回归模型（用 np.exp + clip 替代 np.e** 防止 float64 溢出警告）
    def f1(p, _x):
        a1, a2, a3, a4 = p
        z = np.clip(-(_x - a3) / np.abs(a4), -500, 500)
        return (a1 - a2) / (1 + np.exp(z)) + a2

    def f2(p, _x):
        a1, a2, a3, a4, a5 = p
        z = np.clip(a2 * (_x - a3), -500, 500)
        return a1 * (1 / 2 - 1 / (1 + np.exp(z))) + a4 * _x + a5

    # 误差公式
    def error1(p, _x, _y):
        return f1(p, _x) - _y

    def error2(p, _x, _y):
        return f2(p, _x) - _y

    if mode == 1:
        f = f1
        error = error1
        p = np.array([1.0, 0.0, 0.5, 0.1])       # 4参数：初始参数适配 [0,1] 输入
    else:  # mode == 2（默认，VQEG/ITU-T P.1401 五参数标准）
        f = f2
        error = error2
        # LIVE 风格数据自适应初始化：a3 = mean(归一化预测值)
        p = np.array([1.0, 1.0, float(np.mean(x)), 0.1, 0.1])

    # 收敛检查：ier∈{1,2,3,4} 表示成功
    result = leastsq(error, p, args=(x, y), full_output=True)
    para, ier = result[0], result[4]
    if ier not in (1, 2, 3, 4):
        return x.copy()   # 未收敛（maxfev 耗尽），回退归一化值

    new_x = f(para, x)
    return new_x


def get_PLCC(y_pred, y_val, using_regression=True, lower_better=False):
    y_pred_copy = list(y_pred) if isinstance(y_pred, list) else y_pred.copy()
    if using_regression:
        y_pred = regression(y_pred, y_val, lower_better=lower_better)
        # regression 输出常数或含 NaN 时回退原始值
        y_arr = np.asarray(y_pred, dtype=float)
        if not np.all(np.isfinite(y_arr)) or float(np.std(y_arr)) < 1e-8:
            y_pred = y_pred_copy
    plcc = stats.pearsonr(y_pred, y_val)[0]
    return plcc


def get_SROCC(y_pred, y_val, lower_better=False):
    if lower_better:
        if isinstance(y_pred, list):
            y_pred = [-k for k in y_pred]
        else:
            y_pred = -y_pred
    return stats.spearmanr(y_pred, y_val)[0]


def get_KROCC(y_pred, y_val):
    return stats.stats.kendalltau(y_pred, y_val)[0]


def get_RMSE(y_pred, y_val, MOS_range=None):
    """计算 RMSE，返回 (norm, denorm) 元组。
    norm:   归一化 [0,1] 尺度上的 RMSE。
    denorm: 原始 MOS 量纲的 RMSE（MOS_range 为 None 时返回 None）。
    """
    result_norm = np.sqrt(np.mean((y_pred - y_val) ** 2))
    if MOS_range is not None:
        scale = MOS_range[1] - MOS_range[0]
        result_denorm = result_norm * scale
        return result_norm, result_denorm
    return result_norm, None


def get_MSE(y_pred, y_val, MOS_range=None):
    """计算 MSE，返回 (norm, denorm) 元组。
    norm:   归一化 [0,1] 尺度上的 MSE。
    denorm: 原始 MOS 量纲的 MSE（MOS_range 为 None 时返回 None）。
    """
    result_norm = np.mean((y_pred - y_val) ** 2)
    if MOS_range is not None:
        scale = (MOS_range[1] - MOS_range[0]) ** 2
        result_denorm = result_norm * scale
        return result_norm, result_denorm
    return result_norm, None


def mos_scatter(pred, mos, show_fig=False):
    fig = plt.figure()
    plt.scatter(mos, pred, s=5, c='g', alpha=0.5)
    plt.xlabel('MOS')
    plt.ylabel('PRED')
    plt.plot([0, 1], [0, 1], linewidth=0.5)
    if show_fig:
        plt.show()
    return fig


def fig2data(fig):
    fig.canvas.draw()
    data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep='')
    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    return data


def get_encoding(file, filelen):
    import chardet
    with open(file, 'rb') as f:
        tmp = chardet.detect(f.read(filelen))
    return tmp['encoding']


def read_label(csv_path, id1, id2, tail):
    dict = {}
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        head_row = next(reader)
        for row in reader:
            name = row[id1]
            if not name.endswith(tail):
                name = name + tail
            dict[name] = float(row[id2])
    return dict


def read_split(csv_path):
    info_dict = {}
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        head_row = next(reader)
        for row in reader:  # name, class
            info_dict[row[0]] = row[1]
    return info_dict


def write_split(csv_path, infos, wtype):
    with open(csv_path, wtype, encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if wtype == 'w':
            writer.writerow(['file_name', 'class'])
        for info in infos:
            writer.writerow(info)


def save_param(dir_path, param):
    with open('{}/param.txt'.format(dir_path), 'w+', encoding='utf-8') as f:
        f.writelines(['{}\n'.format(k) for k in param])


def cal_metrics(csv_path, d, has_head_row=True):
    KoNViD_1k_MOS = [1.22, 4.64]
    CVD2014_MOS = [-6.50, 93.38]
    LiveQ_MOS = [16.5621, 73.6428]
    LiveV_MOS = [6.2237, 94.2865]
    UGC_MOS = [1.242, 4.698]

    if d == 1:
        mos = KoNViD_1k_MOS
    elif d == 2:
        mos = CVD2014_MOS
    elif d == 4:
        mos = LiveV_MOS
    elif d == 5:
        mos = UGC_MOS

    l1 = []
    l2 = []
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        if has_head_row:
            head_row = next(reader)
        for row in reader:
            l1.append(float(row[0]))
            l2.append(float(row[1]))

    l1 = np.array(l1)
    l2 = np.array(l2)

    plcc = get_PLCC(l1, l2, using_regression=True, lower_better=True)
    srocc = get_SROCC(l1, l2)
    krocc = get_KROCC(l1, l2)
    # rmse = get_RMSE(l1, l2, mos)

    print(plcc, srocc, krocc)


if __name__ == '__main__':
    dir = '../'
    files = os.listdir(dir)
    for f in files:
        if f.endswith('.csv'):
            print(f, end=': ')
            cal_metrics(os.path.join(dir, f), 1, has_head_row=False)

# if __name__ == '__main__':
#     # save_crop_video('E:\workplace\VQAdataset\Live-VQC\Video\R001.mp4', 'E:\workplace\VQAdataset\Live-VQC\\train', '.mp4')
#
#     cal('../model-save/1_2022_03_26_12_41_27/checkpoint/train_4.csv', 1)
#     cal('../model-save/1_2022_04_01_22_30_38/checkpoint/val_25.csv', 1)  #
#     # cal('../model-save/2_2022_04_05_12_50_26/checkpoint/val_18.csv', 2)
#     # cal('../model-save/2_2022_04_05_21_35_44/checkpoint/val_14.csv', 2)
#     cal('../model-save/2_2022_04_07_16_19_36/checkpoint/val_24.csv', 2)
#     cal('../model-save/2_2022_04_07_16_19_36/checkpoint/val_25.csv', 2)
#     cal('../model-save/2_2022_04_07_16_19_36/checkpoint/val_26.csv', 2)  #
#     cal('../model-save/4_2022_04_07_16_21_08/checkpoint/val_13.csv', 4)
#     cal('../model-save/4_2022_04_07_16_21_08/checkpoint/val_17.csv', 4)
#     cal('../model-save/4_2022_04_07_16_21_08/checkpoint/val_24.csv', 4)  #
#     cal('../model-save/4_2022_04_07_16_21_08/checkpoint/val_29.csv', 4)
#     cal('../model-save/4_2022_04_07_16_21_08/checkpoint/val_24.csv', 4)  #
