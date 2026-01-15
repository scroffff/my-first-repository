import cv2
import numpy as np
np.seterr(divide='ignore', invalid='ignore')


def Steger(img):
    """
    :param img: image
    :return: image/newimage
    :超参数选择:高斯核/阈值(默认200)
    """
    gray_origin = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # cv2.namedWindow("gray_origin",cv2.WINDOW_GUI_NORMAL)
    # cv2.imshow("gray_origin",gray_origin)
    # cv2.waitKey(5)
    gray = cv2.GaussianBlur(gray_origin,(21,21),0)
    Ix = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    Iy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    Ixx = cv2.Scharr(Ix, cv2.CV_32F, 1, 0)
    Ixy = cv2.Scharr(Ix, cv2.CV_32F, 0, 1)
    Iyy = cv2.Scharr(Iy, cv2.CV_32F, 0, 1)
    Iyx = cv2.Scharr(Iy, cv2.CV_32F, 1, 0)
    # Hessian矩阵
    row = img.shape[0]
    col = img.shape[1]
    CenterPoint = []
    newimage = np.zeros((row, col), np.uint8)
    for i in range(col):
        for j in range(row):
            if gray_origin[j,i] > 250:
                hessian = np.zeros((2,2),np.float32)
                hessian[0,0] = Ixx[j,i]
                hessian[0,1] = Ixy[j,i]
                hessian[1,0] = Iyx[j,i]
                hessian[1,1] = Iyy[j,i]
                ret,eigenVal,eigenVec= cv2.eigen(hessian)
                nx, ny, fmaxD = 0.0, 0.0,0.0
                if ret:
                    #print(eigenVal.shape,eigenVec.shape)
                    if np.abs(eigenVal[0,0]>=eigenVal[1,0]):
                        nx = eigenVec[0,0]
                        ny = eigenVec[0,1]
                        famxD = eigenVal[0,0]
                    else:
                        nx = eigenVec[1, 0]
                        ny = eigenVec[1, 1]
                        famxD = eigenVal[1, 0]
                    t = -(nx * Ix[j, i] + ny * Iy[j, i]) / (
                                nx * nx * Ixx[j, i] + 2 * nx * ny * Ixy[j, i] + ny * ny * Iyy[j, i])
                    if np.abs(t*nx)<=0.5 and np.abs(t*ny)<=0.5:
                        CenterPoint.append([i,j])
                        # print([i,j])
    # cv2.namedWindow("Steger_origin",0)
    # cv2.imshow("Steger_origin",img)
    # cv2.waitKey(5)
    for point in CenterPoint:
        # cv2.circle(img,(point[0],point[1]),1,(0,0,225))
        img[point[1], point[0], :] = (0,0,255)
        newimage[point[1], point[0]] = 255
    # cv2.namedWindow("res", 0)
    # cv2.imshow("res",img)
    return img, newimage


def StegerPlus(img):
    # gray_origin = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    (B, gray_origin, R) = cv2.split(img)
    gray = cv2.GaussianBlur(gray_origin, (17, 17), 3, 3)#参数1 高斯核
    Ix = cv2.Scharr(gray, cv2.CV_32F, 1, 0,)
    Iy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    Ixx = cv2.Scharr(Ix, cv2.CV_32F, 1, 0)
    Ixy = cv2.Scharr(Ix, cv2.CV_32F, 0, 1)
    Iyy = cv2.Scharr(Iy, cv2.CV_32F, 0, 1)
    Iyx = cv2.Scharr(Iy, cv2.CV_32F, 1, 0)
    # Hessian矩阵
    row = gray_origin.shape[0]
    col = gray_origin.shape[1]
    CenterPoint = []
    newimage = np.zeros((row, col), np.uint8)
    for i in range(row):
        for j in range(col):
            if gray_origin[i, j] > 235:  #冰面上85 参数2光强阈值
                hessian = np.zeros((2, 2), np.float32)
                hessian[0, 0] = Ixx[i, j]
                hessian[0, 1] = Ixy[i, j]
                hessian[1, 0] = Iyx[i, j]
                hessian[1, 1] = Iyy[i, j]
                ret, eigenVal, eigenVec = cv2.eigen(hessian) # 返回特征值/特征向量
                # print(cv2.eigen(hessian))
                lambda1 = 0.
                lambda2 = 0.
                # (nx, ny)--> 法线方向
                nx, ny, fmaxD = 0.0, 0.0, 0.0
                if ret:
                    # Hessian矩阵最大特征值 对应的特征向量 对应于光条的法线方向
                    if np.abs(eigenVal[0, 0]) >= np.abs(eigenVal[1, 0]):
                        lambda1 = eigenVal[1,0]
                        lambda2 = eigenVal[0,0]
                        nx = eigenVec[0, 0]
                        ny = eigenVec[0, 1]
                        # 最大的特征值
                        famxD = eigenVal[0, 0]
                    else:
                        lambda1 = eigenVal[0, 0]
                        lambda2 = eigenVal[1, 0]
                        nx = eigenVec[1, 0]
                        ny = eigenVec[1, 1]
                        famxD = eigenVal[1, 0]
                    # if lambda1 < 25 and lambda2 < 25: #参数3可启用
                    t = -(nx * Ix[i, j] + ny * Iy[i, j]) / (
                              nx * nx * Ixx[i, j] + 2 * nx * ny * Ixy[i, j] + ny * ny * Iyy[i, j])
                        # Hessian矩阵最大特征值对应的特征向量对应于光条的法线方向
                    if np.abs(t * nx) <= 0.02 and np.abs(t * ny) <= 0.02:#参数4
                        CenterPoint.append([i, j])
                        # break

    # cv2.namedWindow("Steger_origin", 0)
    # cv2.imshow("Steger_origin", gray_origin)
    for point in CenterPoint:
        newimage[point[0], point[1]] = 255
        # cv2.circle(img, (point[0], point[1]), 1, 255)
        img[point[0], point[1], :] = (0,0,255)#(0, 0, 255)
    # cv2.namedWindow("res", 0)
    # cv2.imshow("res", img)
    return img, newimage


def test(filename):
    img = cv2.imread(filename)
    start = cv2.getTickCount()
    Steger(img)
    print("spend",(cv2.getTickCount()-start) / cv2.getTickFrequency())
    cv2.waitKey(0)

def test02(filename):
    print(filename)
    laser_bin = cv2.imread(filename)
    start = cv2.getTickCount()
    StegerPlus(laser_bin)
    print("spend", (cv2.getTickCount() - start) / cv2.getTickFrequency())
    cv2.waitKey(0)

# (1236, 1624)
# Average one image time:  2.2572644654570557
# fn = "./1.png"
# test02(fn)

def Cvpointgray(img):
    # gray_origin = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    (B,gray_origin,R) = cv2.split(img)
    # cv2.imshow('1',gray_origin)
    # cv2.waitKey(0)
    gray = cv2.GaussianBlur(gray_origin, (5, 5), 1, 1)
    CenterPoint = []
    # for i in range(351, 580):# img.shape[0]):
    #     x0 = 0
    #     y0 = 0
    #     for j in range(529,1020):#range(0, img.shape[1]):
    #         if gray[i, j] > 120:
    #             x0 = x0 + gray[i, j]
    #             y0 = y0 + gray[i, j] * j
    #     if x0 == 0:
    #         continue
    #     y = y0 / x0
    #     y = round(y)
    #     CenterPoint.append([i,y])
    for i in range(img.shape[0]):
        x0 = 0
        y0 = 0
        for j in range(0, img.shape[1]):
            if gray[i, j] > 60:
                x0 = x0 + gray[i, j]
                y0 = y0 + gray[i, j] * j
        if x0 == 0:
            continue
        y = y0 / x0
        y = round(y)
        CenterPoint.append([i,y])

    row = gray_origin.shape[0]
    col = gray_origin.shape[1]
    newimage = np.zeros((row, col), np.uint8)
    for point in CenterPoint:
        newimage[point[0], point[1]] = 255
        # cv2.circle(img, (point[0], point[1]), 1, 255)
        img[point[0], point[1], :] = (0,0,255)#(0, 0, 255)
    return img, newimage


if __name__ == '__main__':

    import time
    import os
    import tqdm

    image_path = "d:/workspace/images/in"
    save_path = "d:/workspace/images/out"
    if not os.path.isdir(save_path): os.makedirs(save_path)

    sum_time = 0
    for img in tqdm.tqdm(os.listdir(image_path)):
        image = cv2.imread(os.path.join(image_path, img))
        start_time = time.time()
        image_c, line = StegerPlus(image)
        end_time = time.time()
        sum_time += end_time - start_time
        cv2.imwrite(os.path.join(save_path, img), image_c)
        cv2.imwrite(os.path.join(save_path, img.split('.')[0] + ".png"), line)
    average_time = sum_time / len(os.listdir(image_path))
    print("Average one image time: ", average_time)



