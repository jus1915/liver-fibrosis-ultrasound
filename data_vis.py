import matplotlib.pyplot as plt


def plot_img_and_mask(img, mask, label, pred):
    classes = mask.shape[2] if len(mask.shape) > 2 else 1
    fig, ax = plt.subplots(1, classes + 1)
    ax[0].set_title('Input image')
    ax[0].imshow(img)
    if classes > 1:
        for i in range(classes):
            ax[i+1].set_title(f'Output mask (class {i + 1})')
            ax[i+1].imshow(mask[:, :, i])
    else:
        ax[1].set_title(f'Output mask')
        ax[1].imshow(mask)
    plt.title(f'label : {label} predict : {pred}')
    plt.xticks([])
    plt.yticks([])
    # plt.savefig(f'label_F{label} predict_F{pred}.png')
    plt.show()
