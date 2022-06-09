import os
import shutil
import pandas as pd
import numpy as np

csv_dir = 'D:/seg&cls/윤창한 교수님 file.xlsx'
label = pd.read_excel(csv_dir, engine='openpyxl')

# print(label.groupby('Fibrosis').get_group(0)['일련번호'].values)
# print(label.groupby('Fibrosis').get_group(1)['일련번호'])
# print(label.groupby('Fibrosis').get_group(2)['일련번호'])
# print(label.groupby('Fibrosis').get_group(3)['일련번호'])
# print(label.groupby('Fibrosis').get_group(4)['일련번호'])

# 클래스별 파일 이름
label_list = []
for i in range(5):
    label_list.append(label.groupby('Fibrosis').get_group(i)['일련번호'].values)
# print(label_list)

# for i in range(5):
#     for j in label_list[i]:
#         print(i,j)

def deep_search(dirname,root_dir):
    try:
        filenames = os.listdir(dirname)
        for filename in filenames:
            full_filename = os.path.join(dirname, filename)
            if os.path.isdir(full_filename):
                deep_search(full_filename,root_dir)
            else:
                pre = os.path.splitext(filename)[0]
                ext = os.path.splitext(filename)[-1]
                if ext == '.tif':
                    if '_mask' in pre:
                        shutil.copy(full_filename,f'{root_dir}/masks')
                    else:
                        shutil.copy(full_filename,f'{root_dir}/imgs')
    except PermissionError:
        pass
imgs_dir='D:/data/Fibrosis_folders/Liver/Liver_원본'
dest_dir='D:/data/Fibrosis_folders/seg&cls'
# for i in os.listdir(imgs_dir):
#     for j in range(5):
#         if int(i) in label_list[j]:
#             deep_search(f'{imgs_dir}/{i}',f'{dest_dir}/f{j}')

class_list = ['0','1','2','3','4']
classes_dir = class_list
test_ratio = 0.2
def split(root_dir):
    # for cls in classes_dir:
        # os.makedirs(root_dir + 'imgs/' +'train/' + cls)
        # os.makedirs(root_dir + 'imgs/' +'test/' + cls)
        # os.makedirs(root_dir + 'masks/' +'train/' + cls)
        # os.makedirs(root_dir + 'masks/' +'test/' + cls)

    for cls in classes_dir:
        src = root_dir + 'imgs/' + cls
        mask_src = root_dir + 'masks/' + cls
        allFileNames = os.listdir(src)

        tiffiles = [file for file in allFileNames if file.endswith(".tif")]
        np.random.shuffle(tiffiles)
        train_FileNames, test_FileNames = np.split(np.array(tiffiles),
                                                                  [40])


        train_FileNames = [src+'/'+ name for name in train_FileNames.tolist()]
        test_FileNames = [src+'/' + name for name in test_FileNames.tolist()]
        print(train_FileNames)
        print(test_FileNames)
        mask_train_FileNames = [mask_src + f"/{name.split('/')[-1].split('.')[0]}_mask.tif" for name in train_FileNames]
        mask_test_FileNames = [mask_src + f"/{name.split('/')[-1].split('.')[0]}_mask.tif" for name in test_FileNames]
        print(mask_train_FileNames)
        print(mask_test_FileNames)
        print("*****************************")
        print('Total images: ', len(tiffiles))
        print('Training: ', len(train_FileNames))
        print('Validing: ', len(test_FileNames))
        print("*****************************")

        # for name in mask_train_FileNames:
        #     shutil.copy(name, root_dir + 'masks/' +'train/' + cls)
        #
        # for name in mask_test_FileNames:
        #     shutil.copy(name, root_dir + 'masks/' +'test/' + cls)
        #
        # for name in train_FileNames:
        #     shutil.copy(name, root_dir + 'imgs/' +'train/' + cls)
        #
        # for name in test_FileNames:
        #     shutil.copy(name, root_dir + 'imgs/' +'test/' + cls)
        # print(cls,"Copying Done!")
split("D:/data/Fibrosis_folders/seg_cls/")