# 数据集
只用下载`VID dataset 86GB`这个，其中的test没有Annotations

datasets目录下的`train_VID_list.txt`等txt文件可通过`get_VID_list.py`,  `get_VID_seq_list.py`得到

- `train_VID_list.txt`: 保存train数据集3862个snippets中所有img(前提：object个数>0)的路径
- `val_VID_list.txt`: 保存val数据集每个snippets（555个）的前20个frame的路径，见 paper Section 4.1 最后一段，但不知为啥一共是11080个（11080/20=554）
- `train_VID_seqs_list.txt`: 把`train_VID_list.txt`的10行合成1行
- `val_VID_seqs_list.txt`: 同理
# 环境
- python==3.6 (3.5会报错)
- pytorch==1.0
- torchvision==0.2.0
# 代码运行
## single frame的训练
`CUDA_VISIBLE_DEVICES=3 python train_mvod_basenet.py --batch_size 32 --lr 0.00003 --datasets datasets/ILSVRC2017_VID/ILSVRC --pretrained models/mobilenetv1_new.pth`
- 生成的模型及tensorboard会放在`models/basenet/batch32_lr3e-05`下
- --datasets目录要包括Annotations, ImageSets, Data
- width_mult = 1时，原代码提供的模型mAP为0.43，我训练的不加pretrained模型mAP为0.36，加pretrained模型mAP为0.41，精度远低于paper
## 加入LSTM的multi frame训练
我没有测试，issue里说效果不好
## 评估mAP
`python evaluate.py --net basenet`

# 文件结构
- `evaluate.py`: 把预测结果按class保存在`eval_results`下，以`det_test_airplane.txt`为例，格式如下，从左往右依次为 img路径，score概率，x1, y1, x2, y2 
  > ILSVRC2015_val_00000000/000006 0.010405004 442.01465 26.026163 619.0668 200.16707
  
  然后计算每个预测结果和对应Annotations的IOU, 如果IOU>阈值，则为TP, 否则为FP, 接着得到precision, recall, 计算AP
- `datasets/vid_dataset.py`: evaluate的时候用，读取数据集，读取Annotations
- `datasets/vid_dataset_new.py`: train的时候用
  - class ImagenetDataset: single frame用，`self.db`保存着训练数据的image_path, boxes, lables, 会把内容保存在目录`cache/train_VID_gt_db.pkl`下，如文件存在会直接从文件读取， 格式如下：
    ![](https://github.com/bbidong/mobile-vod-bottleneck-lstm/blob/master/zxd/fig/ImagenetDataset_db.PNG)
- `dataloaders/data_preprocessing.py`: train,val和test阶段的处理transform，包括数据增强，resize, mean, std等
- `network/predictor.py`: 给定img，进行数据处理（按照config/mobilenetv1_ssd_config.py的参数resize,mean,std）, 模型前传，nmt筛选，输出预测结果
