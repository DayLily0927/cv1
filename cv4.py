import matplotlib
matplotlib.use('TKAgg')
import numpy as np
import cv2
import matplotlib.pyplot as plt

def zero(image):
    h,w,channel=image.shape
    padded_image=np.zeros((h+50,w+50,channel),dtype=np.uint8)
    padded_image[25:25+h,25:25+w]=image
    return padded_image

def copy(image):
    h,w,channel=image.shape
    padded_img=np.zeros((h+50,w+50,channel),dtype=np.uint8)
    padded_img[25:25+h,25:25+w]=image
    for i in range(h):
        padded_img[i+25,:25,:]=image[i,0,:]
        padded_img[i+25,25+w:,:]=image[i,-1,:]
    for i in range(25):
        padded_img[:25,:,:]=padded_img[25,:,:]
        padded_img[25+h:,:,:]=padded_img[24+h,:,:]
    return padded_img


img=cv2.imread('test.jpg')
fig,axes=plt.subplots(1,3,figsize=(12,6))
axes[0].imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
img1=zero(img)
axes[1].imshow(cv2.cvtColor(img1,cv2.COLOR_BGR2RGB))
img2=copy(img)
axes[2].imshow(cv2.cvtColor(img2,cv2.COLOR_BGR2RGB))
plt.tight_layout()
plt.show()