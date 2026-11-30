import matplotlib
matplotlib.use('TKAgg')
import numpy as np
import cv2
import matplotlib.pyplot as plt

def gs(size,sigma):
    r=size//2
    x,y=np.mgrid[-r:r+1,-r:r+1]
    kernel=(1.0/(2.0*np.pi*sigma**2))*np.exp(-(x**2+y**2)/(2.0*sigma**2))
    kernel=kernel/np.sum(kernel)
    return kernel

def convolution(image,kernel):
    h,w,channel=image.shape
    d=kernel.shape[0]
    r=d//2
    padded_img=np.zeros((h+r*2,w+r*2,channel),dtype=np.float32)
    padded_img[r:r+h,r:r+w]=image
    image1=np.zeros_like(image,dtype=np.float32)
    for i in range(channel):
        for j in range(h):
            for k in range(w):
                target=padded_img[j:j+d,k:k+d,i]
                image1[j,k,i]=np.sum(kernel*target)
    return np.clip(image1,0,255).astype(np.uint8)

params=[(5,1.0),(9,0.5),(15,1.2)]
img=cv2.imread('test.jpg')
fig,axes=plt.subplots(1,4,figsize=(15,8))
axes[0].imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
axes[0].set_title(f"Initial Photo")
for i,(size,sigma) in enumerate(params):
    kernel=gs(size,sigma)
    img1=convolution(img,kernel)
    axes[i+1].imshow(cv2.cvtColor(img1,cv2.COLOR_BGR2RGB))
    axes[i+1].set_title(f"size={size},sigma={sigma}")
plt.tight_layout()
plt.show()