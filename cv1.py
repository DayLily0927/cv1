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

c=[(5,1.0),(9,0.5),(15,1.2)]
fig,axes=plt.subplots(3,2,figsize=(15,15))
for i,(size,sigma) in enumerate(c):
    mk=gs(size,sigma)
    ck=cv2.getGaussianKernel(size,sigma)
    ck=np.outer(ck,ck)
    axes[i,0].imshow(mk,cmap='viridis')
    axes[i,0].set_title(f"mine (size={size},sigma={sigma})")
    axes[i,1].imshow(ck,cmap='viridis')
    axes[i,1].set_title(f"opencv (size={size},sigma={sigma})")
plt.tight_layout()
plt.show()
        