#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@file          :characterRecognition.py
@Description   :文字识别模型
@Date          :2023/07/25 15:40:53
@Autor         :HC
@Version       :v1.0
"""
import os
import cv2
import numpy as np
import math
from paddle.inference import Config, create_predictor
from shapely.geometry import Polygon
from PIL import Image, ImageDraw, ImageFont
import copy
import pyclipper

class OcrDetection:
    """
    OCR文字识别类
    读取配置文件并进行模型推理和绘制
    modelPath: 文字识别模型文件夹路径
    textPath: ocr匹配字符路径
    fontPath: 字体包路径
    """
    def __init__(self, modelPath, textPath, fontPath):
        # 模型目录 - 文字检测模型在 characterDetection 目录，识别模型在 characterRecognition 目录
        base_dir = os.path.dirname(modelPath)
        self.det_model_dir = os.path.join(base_dir, "characterDetection")
        self.det_model_file = os.path.join(self.det_model_dir, "inference.pdmodel")
        self.det_params_file = os.path.join(self.det_model_dir, "inference.pdiparams")

        self.rec_model_dir = modelPath
        self.rec_model_file = os.path.join(self.rec_model_dir, "inference.pdmodel")
        self.rec_params_file = os.path.join(self.rec_model_dir, "inference.pdiparams")

        if textPath == None:
            self.textPath = "../../res/utils/ppocrKeysV1.txt"   # ocr匹配字符路径
        else:
            self.textPath = textPath

        if fontPath == None:
            self.font = ImageFont.truetype("../../res/utils/QingNingYouYuan.ttf", 20)     # 字体包
        else:
            self.font = fontPath

        # 使用 Paddle Inference 加载文字检测模型
        self.det_predictor = self._create_predictor(self.det_model_file, self.det_params_file)
        self.det_input_names = self.det_predictor.get_input_names()
        self.det_output_names = self.det_predictor.get_output_names()

        # 初始化文字识别模型
        self.ocrRec = OcrRecognition(self.rec_model_dir, self.textPath)

    def _create_predictor(self, model_file, params_file):
        """创建Paddle Inference预测器"""
        config = Config(model_file, params_file)
        # 启用GPU推理 (Jetson)
        config.enable_use_gpu(1024, 0)
        # 启用内存优化
        config.enable_memory_optim()
        predictor = create_predictor(config)
        return predictor

    def preprocess(self, data):
        """
        图像预处理函数
        """
        img = data['image']
        srcH, srcW, srcC = img.shape
        if sum([srcH, srcW]) < 64:
            h, w, c = img.shape
            img = np.zeros((max(32, h), max(32, w), c), np.uint8)
            img[:h, :w, :] = img

        """
        将图像大小调整为网络所需的32的倍数
        参数:
        Img (array):形状为[h, w, c]的数组
        返回(元组):
        (ratio_h, ratio_w)
        """
        h, w, c = img.shape
        img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
        ratio_h = 640 / float(h)
        ratio_w = 640 / float(w)

        data['image'] = img
        data['shape'] = np.array([srcH, srcW, ratio_h, ratio_w])

        image = data['image']
        scale = 0.003921569
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        shape = (1, 1, 3)
        mean = np.array(mean).reshape(shape).astype('float32')
        std = np.array(std).reshape(shape).astype('float32')
        image = (image.astype('float32') * scale - mean) / std
        image = image.transpose((2, 0, 1))
        data['image'] = image

        keepkeys = ['image', 'shape']
        dataList = []
        for key in keepkeys:
            dataList.append(data[key])

        return dataList
    
    def postprocess(self, outs_dict, shapeList):
        """
        图像后处理函数
        """
        pred = outs_dict['maps']
        pred = pred[:, 0, :, :]
        thresh = 0.3
        segmentation = pred > thresh
        boxesBatch = []
        for batch_index in range(pred.shape[0]):
            srcH, srcW, ratio_h, ratio_w = shapeList[0]
            mask = segmentation[0]

            bitmap = mask
            height, width = bitmap.shape

            outs = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST,
                                    cv2.CHAIN_APPROX_SIMPLE)

            contours, _ = outs[0], outs[1]
            maxCandidates = 1000
            numContours = min(len(contours), maxCandidates)

            boxes = []
            scores = []
            for index in range(numContours):
                boundingBox = cv2.minAreaRect(contours[index])
                points = sorted(
                    list(cv2.boxPoints(boundingBox)), key=lambda x: x[0])

                index1, index2, index3, index4 = 0, 1, 2, 3
                if points[1][1] > points[0][1]:
                    index1 = 0
                    index4 = 1
                else:
                    index1 = 1
                    index4 = 0
                if points[3][1] > points[2][1]:
                    index2 = 2
                    index3 = 3
                else:
                    index2 = 3
                    index3 = 2

                box = [
                    points[index1], points[index2], points[index3], points[index4]
                ]
                points, sside = box, min(boundingBox[1])

                min_size = 3
                if sside < min_size:
                    continue
                points = np.array(points)

                # 使用bbox的平均分数作为平均分数
                h, w = pred[0].shape[:2]
                box = points.reshape(-1, 2).copy()
                xmin = np.clip(
                    np.floor(box[:, 0].min()).astype(np.int), 0, w - 1)
                xmax = np.clip(
                    np.ceil(box[:, 0].max()).astype(np.int), 0, w - 1)
                ymin = np.clip(
                    np.floor(box[:, 1].min()).astype(np.int), 0, h - 1)
                ymax = np.clip(
                    np.ceil(box[:, 1].max()).astype(np.int), 0, h - 1)

                mask = np.zeros(
                    (ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
                box[:, 0] = box[:, 0] - xmin
                box[:, 1] = box[:, 1] - ymin
                cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
                score = cv2.mean(
                    pred[0][ymin:ymax + 1, xmin:xmax + 1], mask)[0]

                boxThresh = 0.6
                if boxThresh > score:
                    continue

                unclip_ratio = 1.5
                poly = Polygon(points)
                distance = poly.area * unclip_ratio / poly.length
                offset = pyclipper.PyclipperOffset()
                offset.AddPath(points, pyclipper.JT_ROUND,
                               pyclipper.ET_CLOSEDPOLYGON)

                boundingBox = cv2.minAreaRect(
                    np.array(offset.Execute(distance)).reshape(-1, 1, 2))
                points = sorted(
                    list(cv2.boxPoints(boundingBox)), key=lambda x: x[0])

                index1, index2, index3, index4 = 0, 1, 2, 3
                if points[1][1] > points[0][1]:
                    index1 = 0
                    index4 = 1
                else:
                    index1 = 1
                    index4 = 0
                if points[3][1] > points[2][1]:
                    index2 = 2
                    index3 = 3
                else:
                    index2 = 3
                    index3 = 2

                box = [points[index1], points[index2],
                       points[index3], points[index4]]
                sside = min(boundingBox[1])

                min_size = 3
                if sside < min_size + 2:
                    continue
                box = np.array(box)

                box[:, 0] = np.clip(
                    np.round(box[:, 0] / width * srcW), 0, srcW)
                box[:, 1] = np.clip(
                    np.round(box[:, 1] / height * srcH), 0, srcH)
                boxes.append(box.astype(np.int16))
                scores.append(score)
            boxes, scores = np.array(boxes, dtype=np.int16), scores

            boxesBatch.append({'points': boxes})
        return boxesBatch

    def render(self, img):
        """
        文字检测模型预测函数
        对图像进行预测并输出预测结果
        """
        # 文字检测
        oriIm = img.copy()
        data = {'image': img}
        data = self.preprocess(data)
        img, shapeList = data
        if img is None:
            return None, 0
        img = np.expand_dims(img, axis=0)
        shapeList = np.expand_dims(shapeList, axis=0)

        # 使用 Paddle Inference 进行推理
        input_tensor = self.det_predictor.get_input_handle(self.det_input_names[0])
        input_tensor.copy_from_cpu(img)
        self.det_predictor.run()
        output_tensor = self.det_predictor.get_output_handle(self.det_output_names[0])
        preds = output_tensor.copy_to_cpu()

        preds_dict = {'maps': preds}
        postResult = self.postprocess(preds_dict, shapeList)
        dtBoxes = postResult[0]['points']

        imgHeight, imgWidth = oriIm.shape[0:2]
        dtBoxesNew = []
        for box in dtBoxes:
            rect = np.zeros((4, 2), dtype="float32")
            s = box.sum(axis=1)
            rect[0] = box[np.argmin(s)]
            rect[2] = box[np.argmax(s)]
            tmp = np.delete(box, (np.argmin(s), np.argmax(s)), axis=0)
            diff = np.diff(np.array(tmp), axis=1)
            rect[1] = tmp[np.argmin(diff)]
            rect[3] = tmp[np.argmax(diff)]
            box = rect

            for pno in range(box.shape[0]):
                box[pno, 0] = int(min(max(box[pno, 0], 0), imgWidth - 1))
                box[pno, 1] = int(min(max(box[pno, 1], 0), imgHeight - 1))

            rectWidth = int(np.linalg.norm(box[0] - box[1]))
            rectHeight = int(np.linalg.norm(box[0] - box[3]))
            if rectWidth <= 3 or rectHeight <= 3:
                continue
            dtBoxesNew.append(box)

        dtBoxes = np.array(dtBoxesNew)

        numBoxes = dtBoxes.shape[0]
        dtBoxes = list(sorted(dtBoxes, key=lambda x: (x[0][1], x[0][0])))

        for i in range(numBoxes - 1):
            for j in range(i, 0, -1):
                if abs(dtBoxes[j + 1][0][1] - dtBoxes[j][0][1]) < 10 and \
                        (dtBoxes[j + 1][0][0] < dtBoxes[j][0][0]):
                    tmp = dtBoxes[j]
                    dtBoxes[j] = dtBoxes[j + 1]
                    dtBoxes[j + 1] = tmp
                else:
                    break

        imgCropList = []
        for bno in range(len(dtBoxes)):
            tmpBox = copy.deepcopy(dtBoxes[bno])
            assert len(tmpBox) == 4, "shape of points must be 4*2"
            imgCropWidth = int(
                max(
                    np.linalg.norm(tmpBox[0] - tmpBox[1]),
                    np.linalg.norm(tmpBox[2] - tmpBox[3])))
            imgCropHeight = int(
                max(
                    np.linalg.norm(tmpBox[0] - tmpBox[3]),
                    np.linalg.norm(tmpBox[1] - tmpBox[2])))
            ptsStd = np.float32([[0, 0], [imgCropWidth, 0],
                                [imgCropWidth, imgCropHeight],
                                [0, imgCropHeight]])
            M = cv2.getPerspectiveTransform(tmpBox, ptsStd)
            dstImg = cv2.warpPerspective(
                oriIm,
                M, (imgCropWidth, imgCropHeight),
                borderMode=cv2.BORDER_REPLICATE,
                flags=cv2.INTER_CUBIC)
            dstImgHeight, dstImgWidth = dstImg.shape[0:2]
            if dstImgHeight * 1.0 / dstImgWidth >= 1.5:
                dstImg = np.rot90(dstImg)
            imgCrop = dstImg
            imgCropList.append(imgCrop)
        return imgCropList, dtBoxes

    def drawBox(self, img, boxes, recRes, score):
        """
        绘制识别出的文字
        images: 图像
        boxes: 方框
        recRes: 文字信息
        score: 置信度
        """
        txts = [recRes[i][0] for i in range(len(recRes))]
        scores = [recRes[i][1] for i in range(len(recRes))]
        for idx, (box, txt) in enumerate(zip(boxes, txts)):
            img = Image.fromarray(img)  # 将数组转换成图像
            draw = ImageDraw.Draw(img)  # 创建绘图对象
            if scores is not None and scores[idx] < score:
                continue
            draw.text((int(box[0][0]), int(box[0][1])-31), txt,
                          font=self.font, fill=(0, 255, 0))  # 显示文字
            img = np.array(img)  # 将图片转换为数组格式
            
            # 绘制words外框
            cv2.line(img, (int(box[0][0]), int(box[0][1])),
                     (int(box[1][0]), int(box[1][1])), (0, 0, 254), 1)
            cv2.line(img, (int(box[1][0]), int(box[1][1])),
                     (int(box[2][0]), int(box[2][1])), (0, 0, 254), 1)
            cv2.line(img, (int(box[2][0]), int(box[2][1])),
                     (int(box[3][0]), int(box[3][1])), (0, 0, 254), 1)
            cv2.line(img, (int(box[0][0]), int(box[0][1])),
                     (int(box[3][0]), int(box[3][1])), (0, 0, 254), 1)
        
        return img

class OcrRecognition(object):
    """
    文本识别类: 识别检测出的文字
    """
    def __init__(self, model_dir, textPath):
        # 使用 Paddle Inference 加载文字识别模型
        self.model_file = os.path.join(model_dir, "inference.pdmodel")
        self.params_file = os.path.join(model_dir, "inference.pdiparams")

        config = Config(self.model_file, self.params_file)
        config.enable_use_gpu(1024, 0)
        config.enable_memory_optim()
        self.predictor = create_predictor(config)

        self.input_names = self.predictor.get_input_names()
        self.output_names = self.predictor.get_output_names()
        self.textPath = textPath

    def render(self, imgCropList, dtBoxes, threshold=0.5):
        """
        文字识别模型预测函数
        对图像进行预测并输出预测结果
        """
        imgNum = len(imgCropList)
        if imgNum == 0:
            return [], []

        # 预处理所有图片
        normImgBatch = []
        recImageShape = [3, 48, 320]
        imgC, imgH, imgW = recImageShape

        for img in imgCropList:
            assert imgC == img.shape[2], f"通道数不匹配: {img.shape[2]} vs {imgC}"

            h, w = img.shape[:2]
            ratio = w / float(h)
            if math.ceil(imgH * ratio) > imgW:
                resizedW = imgW
            else:
                resizedW = int(math.ceil(imgH * ratio))

            resizedImage = cv2.resize(img, (resizedW, imgH))
            resizedImage = resizedImage.astype('float32')
            resizedImage = resizedImage.transpose((2, 0, 1)) / 255
            resizedImage -= 0.5
            resizedImage /= 0.5
            rnormImg = np.zeros((imgC, imgH, imgW), dtype=np.float32)
            rnormImg[:, :, 0:resizedW] = resizedImage
            normImgBatch.append(rnormImg)

        normImgBatch = np.array(normImgBatch, dtype=np.float32)

        # 使用 Paddle Inference 进行推理
        input_tensor = self.predictor.get_input_handle(self.input_names[0])
        input_tensor.copy_from_cpu(normImgBatch)
        self.predictor.run()
        output_tensor = self.predictor.get_output_handle(self.output_names[0])
        outputs = output_tensor.copy_to_cpu()

        if len(outputs) != 1:
            preds = outputs
        else:
            preds = outputs[0]

        # 后处理
        recResult = self.postprocess(preds)

        # 过滤低置信度结果
        filterBoxes, filterRec = [], []
        for box, recRes in zip(dtBoxes, recResult):
            text, score = recRes
            if score >= threshold:
                filterBoxes.append(box)
                filterRec.append(recRes)

        return filterBoxes, filterRec

    def postprocess(self, preds):
        """
        图像后处理函数
        控制预测结果的数据类型
        """
        if isinstance(preds, tuple) or isinstance(preds, list):
            preds = preds[-1]

        # 处理不同输出维度
        # 模型输出可能是: (batch, seq_len, num_classes) 或 (batch, num_classes)
        if preds.ndim == 2:
            # 二维输出: [batch, num_classes] - 直接取argmax
            batch_size = preds.shape[0]
            predsIdx = preds.argmax(axis=1)
            preds_prob = preds.max(axis=1)
        elif preds.ndim == 3:
            # 三维输出: [batch, seq_len, num_classes] - CTC解码
            batch_size = preds.shape[0]
            # 在num_classes维度上取argmax
            predsIdx = preds.argmax(axis=2)  # [batch, seq_len]
            preds_prob = preds.max(axis=2)   # [batch, seq_len]
        else:
            raise ValueError(f"不支持的输出维度: {preds.ndim}")

        # 读取字符集
        characterStr = []
        with open(self.textPath, "rb") as fin:
            lines = fin.readlines()
            for line in lines:
                line = line.decode('utf-8').strip("\n").strip("\r\n")
                characterStr.append(line)
        characterStr.append(" ")
        character = list(characterStr)
        character.insert(0, 'blank')

        resultList = []
        for batchIdx in range(batch_size):
            if preds.ndim == 2:
                # 二维输出: 直接取最大概率的类别
                text_idx = int(predsIdx[batchIdx])
                text = character[text_idx] if text_idx < len(character) else ''
                conf = float(preds_prob[batchIdx])
                resultList.append((text, conf))
            else:
                # 三维输出: 进行CTC解码
                pred_seq = predsIdx[batchIdx]  # [seq_len]
                prob_seq = preds_prob[batchIdx]  # [seq_len]

                # CTC解码步骤:
                # 1. 移除连续重复的字符
                # 2. 移除blank(类别0)

                charList = []
                confList = []
                prev_char = -1
                for i in range(len(pred_seq)):
                    curr_char = int(pred_seq[i])
                    # 跳过blank(类别0)
                    if curr_char == 0:
                        prev_char = curr_char
                        continue
                    # 跳过连续重复的字符
                    if curr_char != prev_char:
                        if curr_char < len(character):
                            charList.append(character[curr_char])
                            confList.append(float(prob_seq[i]))
                    prev_char = curr_char

                text = ''.join(charList)
                conf = float(np.mean(confList)) if len(confList) > 0 else 0
                resultList.append((text, conf))

        return resultList



"""
UT: 文字识别模型测试
"""
if __name__ == "__main__":

    # 加载模型文件, 需要根据情况修改路径
    ocr = OcrDetection("../../res/models/characterRecognition", None, None)

    # 设置摄像头
    capture = cv2.VideoCapture("/dev/rgbCamera")   # 可以设置摄像头
    capture.set(cv2.CAP_PROP_FPS, 30)           # 设置视频的读取速率以及分辨率
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:

        ret, frame = capture.read()      # 读取视频

        # 检查是否成功读取视频帧
        if not ret or frame is None:
            print("警告: 无法读取摄像头，请检查设备连接")
            cv2.waitKey(1000)  # 等待1秒后重试
            continue

        frame = cv2.flip(frame, 0)  # 画面垂直翻转
        frame = cv2.flip(frame, 1)  # 画面水平翻转
        type = cv2.waitKey(1) & 0xFF # 等待一秒获取键盘按键值
        if type == 27 or type == 35: # 按ESC退出程序
            break
        elif type == 32:             # 按空格键拍照
            imgCropList, dtBoxes = ocr.render(frame)
            filterBoxes, filterRec = ocr.ocrRec.render(imgCropList, dtBoxes)    # 开启文字识别模型
            frame = ocr.drawBox(frame, filterBoxes, filterRec, score=0.3)       # 绘制识别结果
            frame = cv2.resize(frame,(640, 360))                               # 缩放图片
            cv2.imshow("Video", frame)
            cv2.waitKey(0)
        else:
            cv2.putText(
            frame,
            "Please press [space] to Inference 0f picture!",
            (20, 450),
            cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 255, 0),2,)
            frame = cv2.resize(frame,(640, 360))     # 缩放图片
            cv2.imshow("Video", frame)
    capture.release()
cv2.destroyAllWindows()
